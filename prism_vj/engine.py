"""Master async 60 FPS PRISM VJ v3 Engine orchestrating Tier-1 DSP, Tier-2 Music Context AI,
Tier-3 AI Director, ELM Multi-Layer Compositor, DDP/sACN/Art-Net OutputRouter, LedFx, OSC,
Ableton Link/Carabiner, USB MIDI, DMX-In, and WebSocket preview.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .audio import DEMO_GROOVES, AudioAnalyzer, AudioFrame, list_audio_input_devices
from .audio_ai import GENRE_ARCHETYPES, INSTRUMENT_CHANNELS, VIBE_PROFILES, MusicContextAnalyzer
from .bundle import export_show_bundle, import_show_bundle
from .conductor import AutoVJConductor
from .config import (
    HARDWARE_PROFILES,
    AudioAIConfig,
    AudioConfig,
    ControllerConfig,
    EngineMode,
    FixtureConfig,
    LayerConfig,
    OscOutConfig,
    ShowControlConfig,
    default_layers,
    load_config,
    save_config,
)
from .ddp import DDPSender
from .effects import PROGRAM_MAP, PROGRAMS, PerformanceState, VisualRenderer
from .ledfx import LEDFX_VJ_SCENE_PACK, LedFxClient
from .media import CANVAS_SHADERS
from .osc_out import UniversalOscOutBridge
from .osc_server import PrismOSCServer
from .palettes import PALETTE_LIST
from .protocols import OutputRouter
from .show_control import DmxControlInput, LinkClockClient, MidiControllerBridge
from .wled import WLEDClient
from .xlights import (
    FseqPlayer,
    export_xlights_networks_xml,
    export_xlights_rgbeffects_xml,
    parse_xlights_networks,
    parse_xlights_rgbeffects,
)

logger = logging.getLogger(__name__)


def _downsample_rgb_b64(pixels: np.ndarray, max_samples: int = 64) -> str:
    """Downsample `(N, 3)` uint8 RGB array to <= `max_samples` pixels and encode as compact base64."""
    n = pixels.shape[0]
    if n <= max_samples:
        sampled = pixels
    else:
        idx = np.linspace(0, n - 1, max_samples, dtype=np.int32)
        sampled = pixels[idx]
    return base64.b64encode(np.ascontiguousarray(sampled, dtype=np.uint8).tobytes()).decode("ascii")


class PrismEngine:
    """Core real-time ELM + AI VJ runtime optimized for Radxa Zero 3W (4 GB RK3566) & Raspberry Pi 5."""

    def __init__(
        self,
        config_path: Path | str | None = None,
        *,
        enable_osc: bool = True,
        enable_show_control: bool = True,
    ) -> None:
        self.config, self.config_path = load_config(config_path)
        self.state = PerformanceState()
        self.audio = AudioAnalyzer(self.config.audio)
        self.audio_ai = MusicContextAnalyzer(self.audio, self.config.audio_ai)
        self.conductor = AutoVJConductor()
        self.renderer = VisualRenderer(self.config.fixtures, self.state, layers=self.config.layers)
        self.xlights_player = FseqPlayer()

        self.ddp = DDPSender()
        self.output = OutputRouter(ddp=self.ddp)
        self.wled = WLEDClient()
        self.ledfx = LedFxClient(base_url=self.config.ledfx.base_url)
        self.osc = PrismOSCServer(self, host=self.config.osc.host, port=self.config.osc.port)
        self.osc_out = UniversalOscOutBridge(self.config.osc_out)

        self.link = LinkClockClient(
            self,
            host=self.config.show_control.link_carabiner_host,
            port=self.config.show_control.link_carabiner_port,
        )
        self.midi = MidiControllerBridge(self, preferred_port=self.config.show_control.midi_port)
        self.dmx_in = DmxControlInput(self, self.config.show_control)

        self._enable_osc = enable_osc
        self._enable_show_control = enable_show_control

        self._loop_task: asyncio.Task[None] | None = None
        self._ledfx_poll_task: asyncio.Task[None] | None = None
        self._running = False
        self._ws_queues: set[asyncio.Queue[dict[str, Any]]] = set()

        self._last_audio = AudioFrame(timestamp=time.monotonic())
        self._last_frames: dict[str, np.ndarray] = {}
        self._actual_fps: float = 0.0
        self._ledfx_snapshot: dict[str, Any] = {
            "connected": False,
            "base_url": self.config.ledfx.base_url,
            "version": None,
            "devices": {},
            "virtuals": {},
            "scenes": {},
            "error": None,
        }
        self._last_ledfx_mod_at: float = 0.0
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._manual_layer_overrides: set[str] = set()

    def _spawn(self, coro: Any) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.audio.start()
        if self.config.audio_ai.enabled:
            self.audio_ai.start()
        if self._enable_osc and self.config.osc.enabled:
            await self.osc.start()
        if self._enable_show_control:
            if self.config.show_control.link_enabled:
                self.link.start()
            if self.config.show_control.midi_enabled:
                self.midi.start()
            if self.config.show_control.dmx_in_enabled:
                await self.dmx_in.start()

        self._loop_task = asyncio.create_task(self._render_loop(), name="prism-render-loop")
        if self.config.ledfx.enabled:
            self._ledfx_poll_task = asyncio.create_task(self._ledfx_poller(), name="prism-ledfx-poller")
        logger.info(
            "PRISM VJ v3 started (%s mode, %d controllers, %d fixtures, %d layers, AI=%s, target %d FPS)",
            self.config.engine_mode,
            len(self.config.controllers),
            len(self.config.fixtures),
            len(self.renderer.layers),
            self.audio_ai.backend_name,
            self.config.target_fps,
        )

    async def stop(self) -> None:
        self._running = False
        for task in (self._loop_task, self._ledfx_poll_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        for task in list(self._bg_tasks):
            task.cancel()
        self._bg_tasks.clear()

        self.output.send_blackout_all(self.config.controllers, self.config.fixtures)
        self.osc.stop()
        self.osc_out.close()
        await self.link.stop()
        self.midi.stop()
        self.dmx_in.stop()
        self.audio_ai.stop()
        self.audio.stop()
        self.output.close()

    def subscribe_ws(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=3)
        self._ws_queues.add(q)
        return q

    def unsubscribe_ws(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._ws_queues.discard(q)

    def _broadcast_ws(self, payload: dict[str, Any]) -> None:
        for q in list(self._ws_queues):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    async def _ledfx_poller(self) -> None:
        """Periodically refresh LedFx connection & scene state without blocking the 60 FPS loop."""
        while self._running:
            if self.config.ledfx.enabled:
                self._ledfx_snapshot = await self.ledfx.get_snapshot()
            await asyncio.sleep(4.0)

    async def _render_loop(self) -> None:
        target_dt = 1.0 / max(15, min(90, self.config.target_fps))
        last_time = time.monotonic()
        last_ws_push = 0.0
        fps_frames = 0
        fps_window = last_time

        while self._running:
            now = time.monotonic()
            dt = max(1e-4, min(0.08, now - last_time))
            last_time = now

            audio = self.audio.sample(now)
            self._last_audio = audio
            self.audio_ai.observe_frame(audio)
            music_ctx = self.audio_ai.context

            cue = self.conductor.evaluate(
                audio,
                enabled=self.state.auto_vj,
                aggression=self.state.auto_aggression,
                current_program=self.state.program,
                now=now,
                context=music_ctx if self.config.audio_ai.enabled else None,
                vibe_steering=self.config.audio_ai.vibe_steering,
                key_hue_shift=self.config.audio_ai.key_hue_shift,
            )
            if cue.new_program:
                self.renderer.set_program(cue.new_program, snap=cue.snap_transition)
                self._sync_ledfx_program(cue.new_program)
            if cue.new_palette:
                self.renderer.set_palette(cue.new_palette, instant=cue.snap_transition)
            if cue.trigger_drop_hit:
                self.renderer.trigger_drop_hit()
                self._sync_ledfx_oneshot("#fff4df", ramp=5, hold=110, fade=480)
                self.osc_out.emit_drop()
            if cue.layer_opacities and self.state.auto_vj and self.config.audio_ai.vibe_steering:
                for lid, op in cue.layer_opacities.items():
                    if lid not in self._manual_layer_overrides:
                        self.renderer.set_layer_opacity_fast(lid, op)
            if cue.suggested_hue_shift is not None:
                self.state.hue_shift = 0.92 * self.state.hue_shift + 0.08 * cue.suggested_hue_shift

            frames = self.renderer.render(audio, dt)
            if self.xlights_player.playing:
                self.xlights_player.step(dt)
            if self.xlights_player.is_output_active():
                frames = self.xlights_player.apply_to_frames(
                    frames,
                    self.config.controllers,
                    self.config.fixtures,
                    brightness=self.state.brightness,
                    blackout=self.state.blackout,
                )
            self._last_frames = frames

            # Transmit real DDP / sACN / Art-Net packets over IP when Native/Hybrid owns output
            if self.config.engine_mode in ("native", "hybrid"):
                self.output.send_rig_frame(self.config.controllers, self.config.fixtures, frames, now=now)

            # Stream real-time AI Music Context & DSP features over Universal OSC-Out Bridge
            if self.config.osc_out.enabled:
                self.osc_out.emit_frame(
                    audio,
                    music_ctx,
                    energy_state=self.conductor.energy_state,
                    brightness=self.state.brightness,
                    speed=self.state.speed,
                    reactivity=self.state.reactivity,
                    program=self.state.program,
                    palette=self.state.palette,
                    layer_opacities=[l.opacity for l in self.renderer.layers],
                    now=now,
                )

            fps_frames += 1
            if (now - fps_window) >= 1.0:
                self._actual_fps = round(fps_frames / (now - fps_window), 1)
                fps_frames = 0
                fps_window = now

            if self._ws_queues and (now - last_ws_push) >= (1.0 / 30.0):
                last_ws_push = now
                self._broadcast_ws(self.build_stream_frame())

            elapsed = time.monotonic() - now
            sleep_for = target_dt - elapsed
            if sleep_for > 0.001:
                await asyncio.sleep(sleep_for)
            else:
                await asyncio.sleep(0)

    def build_stream_frame(self) -> dict[str, Any]:
        """Construct one compact WebSocket frame for the live ELM Stage & AI Vibe HUD."""
        encoded_fixtures: dict[str, str] = {}
        for fx in self.config.fixtures:
            if not fx.enabled:
                continue
            pix = self._last_frames.get(fx.id)
            if pix is not None:
                encoded_fixtures[fx.id] = _downsample_rgb_b64(pix, max_samples=64)

        return {
            "type": "frame",
            "fps": self._actual_fps,
            "engine_mode": self.config.engine_mode,
            "audio": self._last_audio.to_telemetry(),
            "music_context": self.audio_ai.context_dict,
            "conductor": self.conductor.status(),
            "state": asdict(self.state),
            "layers": [{"id": l.id, "opacity": round(l.opacity, 3), "enabled": l.enabled} for l in self.renderer.layers],
            "locator": self.renderer.locator.status(),
            "xlights": self.xlights_player.status(),
            "pixels": encoded_fixtures,
        }

    def list_zones(self) -> list[str]:
        seen: list[str] = ["all"]
        for fx in self.config.fixtures:
            for z in fx.effective_zones():
                if z not in seen:
                    seen.append(z)
        return seen

    def get_fixture_stats(
        self,
        fx: FixtureConfig,
        ctrl_map: dict[str, ControllerConfig] | None = None,
    ) -> dict[str, object]:
        """Resolve stream stats for a fixture (delegating to its patched controller when attached)."""
        cmap = ctrl_map if ctrl_map is not None else {c.id: c for c in self.config.controllers}
        if fx.controller_id and fx.controller_id in cmap:
            c = cmap[fx.controller_id]
            return self.output.get_stats(c.id, c.protocol)
        return self.output.get_stats(fx.id, fx.protocol)

    def get_full_state(self) -> dict[str, Any]:
        """Complete state snapshot for initial UI hydration and REST queries."""
        ctrl_map = {c.id: c for c in self.config.controllers}
        controllers_out = []
        for ctrl in self.config.controllers:
            item = ctrl.model_dump(mode="json")
            item["port"] = ctrl.effective_port()
            item["stats"] = self.output.get_stats(ctrl.id, ctrl.protocol)
            controllers_out.append(item)

        fixtures_out = []
        for fx in self.config.fixtures:
            item = fx.model_dump(mode="json")
            item["stats"] = self.get_fixture_stats(fx, ctrl_map)
            item["effective_zones"] = list(fx.effective_zones())
            fixtures_out.append(item)

        return {
            "name": self.config.name,
            "version": "3.0.0",
            "fps": self._actual_fps,
            "target_fps": self.config.target_fps,
            "engine_mode": self.config.engine_mode,
            "state": asdict(self.state),
            "audio_config": self.config.audio.model_dump(mode="json"),
            "audio_ai_config": self.config.audio_ai.model_dump(mode="json"),
            "audio_live_error": self.audio.live_error,
            "audio_devices": list_audio_input_devices(),
            "audio": self._last_audio.to_telemetry(),
            "music_context": self.audio_ai.context_dict,
            "conductor": self.conductor.status(),
            "controllers": controllers_out,
            "fixtures": fixtures_out,
            "geometries": self.renderer.get_geometries_preview(max_samples=64),
            "zones": self.list_zones(),
            "layers": [l.model_dump(mode="json") for l in self.renderer.layers],
            "programs": [p.to_dict() for p in PROGRAMS],
            "canvas_shaders": [s.to_dict() for s in CANVAS_SHADERS],
            "media_clips": self.renderer.media.list_clips(),
            "palettes": [p.to_dict() for p in PALETTE_LIST],
            "hardware_profiles": HARDWARE_PROFILES,
            "demo_grooves": DEMO_GROOVES,
            "genre_archetypes": list(GENRE_ARCHETYPES),
            "instrument_channels": list(INSTRUMENT_CHANNELS),
            "vibe_profiles": list(VIBE_PROFILES),
            "locator": self.renderer.locator.status(),
            "graycode": self.renderer.gray_mapper.session.status() if self.renderer.gray_mapper.session else None,
            "stage_backdrop": self.config.stage_backdrop,
            "ledfx": self._ledfx_snapshot,
            "ledfx_scene_pack": [
                {"id": s["id"], "name": s["name"], "effect_type": s["effect_type"], "tags": s["tags"]}
                for s in LEDFX_VJ_SCENE_PACK
            ],
            "osc": {
                "enabled": self.config.osc.enabled,
                "port": self.config.osc.port,
                "running": self.osc.running,
                "last_message": self.osc.last_message,
            },
            "osc_out": self.osc_out.status(),
            "xlights": self.xlights_player.status(),
            "xlights_sequences": self.xlights_player.list_sequences(),
            "show_control": {
                "config": self.config.show_control.model_dump(mode="json"),
                "link": self.link.status(),
                "midi": self.midi.status(),
                "dmx_in": self.dmx_in.status(),
            },
            "hotspot": self.config.hotspot.model_dump(mode="json"),
        }

    # --- Live Control Actions ---

    def update_control(self, **kwargs: Any) -> dict[str, Any]:
        """Update live VJ performance parameters and mirror relevant edits to LedFx."""
        if "program" in kwargs and kwargs["program"] is not None:
            self.renderer.set_program(str(kwargs["program"]))
            self._sync_ledfx_program(str(kwargs["program"]))
        if "palette" in kwargs and kwargs["palette"] is not None:
            self.renderer.set_palette(str(kwargs["palette"]))
        if "engine_mode" in kwargs and kwargs["engine_mode"] in ("native", "ledfx", "hybrid"):
            self._set_engine_mode_sync(kwargs["engine_mode"])

        float_ranges = {
            "brightness": (0.0, 1.0),
            "speed": (0.0, 1.0),
            "reactivity": (0.0, 1.0),
            "trail": (0.0, 0.88),
            "gamma": (1.0, 2.8),
            "auto_aggression": (0.0, 1.0),
            "hue_shift": (-180.0, 180.0),
        }
        ledfx_patch: dict[str, Any] = {}
        for key, (lo, hi) in float_ranges.items():
            if key in kwargs and kwargs[key] is not None:
                val = max(lo, min(hi, float(kwargs[key])))
                setattr(self.state, key, val)
                if key == "brightness":
                    ledfx_patch["brightness"] = round(val, 3)
                elif key == "speed":
                    ledfx_patch["speed"] = round(0.5 + val * 6.0, 2)
                elif key == "trail":
                    ledfx_patch["blur"] = round(val * 5.0, 2)

        for bkey in ("symmetry", "auto_vj", "blackout", "freeze", "strobe", "blinder"):
            if bkey in kwargs and kwargs[bkey] is not None:
                prev = getattr(self.state, bkey)
                val_b = bool(kwargs[bkey])
                setattr(self.state, bkey, val_b)
                if bkey == "auto_vj" and val_b and not prev:
                    # Re-arming Auto-VJ releases manual layer opacity locks
                    self._manual_layer_overrides.clear()
                if bkey == "blinder" and val_b and not prev:
                    self._sync_ledfx_oneshot("#ffd89b", ramp=15, hold=350, fade=400)
                if bkey == "blackout" and val_b and not prev and self.config.engine_mode in ("ledfx", "hybrid"):
                    self._spawn(self.ledfx.force_blackout())

        if ledfx_patch and self.config.engine_mode in ("ledfx", "hybrid") and self.ledfx.connected:
            now = time.monotonic()
            if (now - self._last_ledfx_mod_at) >= 0.14:
                self._last_ledfx_mod_at = now
                self._spawn(self.ledfx.update_all_virtual_configs(ledfx_patch))

        return asdict(self.state)

    def _set_engine_mode_sync(self, mode: EngineMode) -> None:
        if mode == self.config.engine_mode:
            return
        self.config.engine_mode = mode
        if self.config.ledfx.enabled and self.ledfx.connected:
            if mode == "native":
                self._spawn(self.ledfx.set_all_virtuals_active(False))
            elif mode == "ledfx":
                self._spawn(self.ledfx.set_all_virtuals_active(True))
        self.persist_config()

    def _sync_ledfx_program(self, program_id: str) -> None:
        if self.config.engine_mode not in ("ledfx", "hybrid") or not self.ledfx.connected:
            return
        spec = PROGRAM_MAP.get(program_id)
        if spec and spec.ledfx_scene_hint:
            scenes = self._ledfx_snapshot.get("scenes") or {}
            if spec.ledfx_scene_hint in scenes:
                self._spawn(self.ledfx.activate_scene(spec.ledfx_scene_hint))

    def _sync_ledfx_oneshot(self, color: str, *, ramp: int, hold: int, fade: int) -> None:
        if self.config.engine_mode not in ("ledfx", "hybrid") or not self.ledfx.connected:
            return
        self._spawn(self.ledfx.fire_oneshot(color=color, ramp=ramp, hold=hold, fade=fade, brightness=1.0))

    def trigger_drop(self, *, advance_program: bool = True) -> dict[str, Any]:
        """Fire a synchronized Drop Hit shockwave + LedFx oneshot + OSC drop event."""
        self.renderer.trigger_drop_hit()
        self._sync_ledfx_oneshot("#fff4df", ramp=5, hold=160, fade=620)
        self.osc_out.emit_drop()
        if advance_program:
            ids = [p.id for p in PROGRAMS]
            idx = (ids.index(self.state.program) + 1) % len(ids) if self.state.program in ids else 0
            next_id = ids[idx]
            self.renderer.set_program(next_id, snap=True)
            self._sync_ledfx_program(next_id)
        return {"program": self.state.program, "triggered": True}

    def tap_bpm(self) -> float:
        return self.audio.tap_bpm()

    def update_osc_out_config(self, patch: dict[str, Any]) -> OscOutConfig:
        merged = self.config.osc_out.model_dump()
        merged.update(patch)
        new_cfg = OscOutConfig.model_validate(merged)
        self.config.osc_out = new_cfg
        self.osc_out.reconfigure(new_cfg)
        self.persist_config()
        return new_cfg

    def export_show(
        self,
        *,
        convert_sim_to_live: bool = False,
        include_backdrop: bool = True,
        include_media: bool = True,
        include_fseq: bool = True,
    ) -> dict[str, Any]:
        return export_show_bundle(
            self,
            convert_sim_to_live=convert_sim_to_live,
            include_backdrop=include_backdrop,
            include_media=include_media,
            include_fseq=include_fseq,
        )

    def import_show(self, bundle: dict[str, Any], *, convert_sim_to_live: bool = False) -> dict[str, Any]:
        return import_show_bundle(self, bundle, convert_sim_to_live=convert_sim_to_live)

    def import_xlights_layout(
        self,
        rgbeffects_xml: str,
        *,
        networks_xml: str | None = None,
        replace_existing: bool = True,
        simulated: bool = False,
    ) -> dict[str, Any]:
        """Import xLights ``xlights_rgbeffects.xml`` + optional ``xlights_networks.xml`` into PRISM."""
        net_map = parse_xlights_networks(networks_xml, simulated=simulated) if networks_xml and networks_xml.strip() else None
        fixtures = parse_xlights_rgbeffects(rgbeffects_xml, network_map=net_map, simulated=simulated)
        if not fixtures and (net_map is None or not net_map.controllers):
            raise ValueError("No xLights models or controllers found in the uploaded XML")

        if replace_existing:
            if net_map is not None:
                self.config.controllers = net_map.controllers
            if fixtures:
                self.config.fixtures = fixtures
        else:
            if net_map is not None:
                existing_cids = {c.id for c in self.config.controllers}
                for c in net_map.controllers:
                    if c.id in existing_cids:
                        self.config.controllers = [c if x.id == c.id else x for x in self.config.controllers]
                    else:
                        self.config.controllers.append(c)
            existing_fids = {f.id for f in self.config.fixtures}
            for fx in fixtures:
                if fx.id in existing_fids:
                    self.config.fixtures = [fx if x.id == fx.id else x for x in self.config.fixtures]
                else:
                    self.config.fixtures.append(fx)

        self.renderer.set_fixtures(self.config.fixtures)
        self.persist_config()
        return {
            "controllers": len(net_map.controllers) if net_map else 0,
            "fixtures": len(fixtures),
            "total_controllers": len(self.config.controllers),
            "total_fixtures": len(self.config.fixtures),
            "replaced": replace_existing,
            "simulated": simulated,
        }

    def export_xlights_layout(self) -> dict[str, str]:
        """Export current PRISM controllers & mapped fixtures as xLights XML files."""
        return {
            "networks_xml": export_xlights_networks_xml(self.config.controllers, self.config.fixtures),
            "rgbeffects_xml": export_xlights_rgbeffects_xml(self.config.controllers, self.config.fixtures),
        }

    def update_audio_config(self, patch: dict[str, Any]) -> AudioConfig:
        merged = self.config.audio.model_dump()
        merged.update(patch)
        new_cfg = AudioConfig.model_validate(merged)
        self.config.audio = new_cfg
        self.audio.reconfigure(new_cfg)
        self.persist_config()
        return new_cfg

    def update_audio_ai_config(self, patch: dict[str, Any]) -> AudioAIConfig:
        merged = self.config.audio_ai.model_dump()
        merged.update(patch)
        new_cfg = AudioAIConfig.model_validate(merged)
        backend_changed = new_cfg.backend != self.config.audio_ai.backend or new_cfg.models_dir != self.config.audio_ai.models_dir
        self.config.audio_ai = new_cfg
        if backend_changed:
            self.audio_ai.stop()
            self.audio_ai = MusicContextAnalyzer(self.audio, new_cfg)
            if self._running and new_cfg.enabled:
                self.audio_ai.start()
        else:
            self.audio_ai.config = new_cfg
            if new_cfg.enabled and self._running:
                self.audio_ai.start()
            elif not new_cfg.enabled:
                self.audio_ai.stop()
        self.persist_config()
        return new_cfg

    async def update_show_control_config(self, patch: dict[str, Any]) -> ShowControlConfig:
        merged = self.config.show_control.model_dump()
        merged.update(patch)
        new_cfg = ShowControlConfig.model_validate(merged)
        self.config.show_control = new_cfg

        await self.link.stop()
        self.link = LinkClockClient(self, host=new_cfg.link_carabiner_host, port=new_cfg.link_carabiner_port)
        if self._running and self._enable_show_control and new_cfg.link_enabled:
            self.link.start()

        self.midi.stop()
        self.midi = MidiControllerBridge(self, preferred_port=new_cfg.midi_port)
        if self._running and self._enable_show_control and new_cfg.midi_enabled:
            self.midi.start()

        self.dmx_in.stop()
        self.dmx_in = DmxControlInput(self, new_cfg)
        if self._running and self._enable_show_control and new_cfg.dmx_in_enabled:
            await self.dmx_in.start()

        self.persist_config()
        return new_cfg

    # --- ELM Multi-Layer Compositor CRUD ---

    def add_or_update_layer(self, layer: LayerConfig) -> LayerConfig:
        replaced = False
        for i, existing in enumerate(self.config.layers):
            if existing.id == layer.id:
                self.config.layers[i] = layer
                replaced = True
                break
        if not replaced:
            self.config.layers.append(layer)
        self._manual_layer_overrides.add(layer.id)
        self.renderer.set_layers(self.config.layers)
        self.persist_config()
        return layer

    def update_layer(self, layer_id: str, patch: dict[str, Any], *, manual: bool = True) -> LayerConfig | None:
        updated = self.renderer.update_layer(layer_id, patch)
        if updated is None:
            return None
        if manual and "opacity" in patch:
            self._manual_layer_overrides.add(layer_id)
        for i, existing in enumerate(self.config.layers):
            if existing.id == layer_id:
                self.config.layers[i] = updated
                break
        self.persist_config()
        return updated

    def delete_layer(self, layer_id: str) -> bool:
        if len(self.config.layers) <= 1:
            return False
        before = len(self.config.layers)
        self.config.layers = [l for l in self.config.layers if l.id != layer_id]
        if len(self.config.layers) == before:
            return False
        if not self.config.layers:
            self.config.layers = default_layers()
        self.renderer.set_layers(self.config.layers)
        self.persist_config()
        return True

    # --- Physical Controller CRUD (QuinLED / eDMX) ---

    def add_or_update_controller(self, ctrl: ControllerConfig) -> ControllerConfig:
        replaced = False
        for i, existing in enumerate(self.config.controllers):
            if existing.id == ctrl.id:
                self.config.controllers[i] = ctrl
                replaced = True
                break
        if not replaced:
            self.config.controllers.append(ctrl)
        self.persist_config()
        return ctrl

    def delete_controller(self, controller_id: str) -> bool:
        before = len(self.config.controllers)
        self.config.controllers = [c for c in self.config.controllers if c.id != controller_id]
        if len(self.config.controllers) == before:
            return False
        for fx in self.config.fixtures:
            if fx.controller_id == controller_id:
                fx.controller_id = None
        self.persist_config()
        return True

    # --- Fixture CRUD & Stage Transform Persistence ---

    def add_or_update_fixture(self, fixture: FixtureConfig) -> FixtureConfig:
        replaced = False
        for i, existing in enumerate(self.config.fixtures):
            if existing.id == fixture.id:
                self.config.fixtures[i] = fixture
                replaced = True
                break
        if not replaced:
            self.config.fixtures.append(fixture)
        self.renderer.set_fixtures(self.config.fixtures)
        self.persist_config()
        return fixture

    def transform_fixture(self, fixture_id: str, patch: dict[str, Any], *, persist: bool = True) -> FixtureConfig | None:
        """Fast spatial transform patch for live ELM Stage Canvas drag/rotate/scale/repatch."""
        for i, fx in enumerate(self.config.fixtures):
            if fx.id == fixture_id:
                merged = fx.model_dump()
                allowed = {
                    "x", "y", "z", "angle", "pitch", "length", "shape", "role", "zones",
                    "reverse", "points", "matrix_width", "matrix_height", "serpentine",
                    "controller_id", "start_pixel", "led_count", "enabled", "simulated",
                    "protocol", "pixel_format", "start_universe", "color_balance",
                }
                for k, v in patch.items():
                    if k in allowed:
                        merged[k] = v
                updated = FixtureConfig.model_validate(merged)
                self.config.fixtures[i] = updated
                self.renderer.set_fixtures(self.config.fixtures)
                if persist:
                    self.persist_config()
                return updated
        return None

    def delete_fixture(self, fixture_id: str) -> bool:
        before = len(self.config.fixtures)
        self.config.fixtures = [f for f in self.config.fixtures if f.id != fixture_id]
        if len(self.config.fixtures) == before:
            return False
        self.renderer.set_fixtures(self.config.fixtures)
        self.persist_config()
        return True

    def get_fixture(self, fixture_id: str) -> FixtureConfig | None:
        for fx in self.config.fixtures:
            if fx.id == fixture_id:
                return fx
        return None

    async def refresh_ledfx(self) -> dict[str, Any]:
        self._ledfx_snapshot = await self.ledfx.get_snapshot()
        return self._ledfx_snapshot

    def persist_config(self) -> None:
        try:
            save_config(self.config, self.config_path)
        except Exception as exc:
            logger.warning("Failed to save rig config to %s: %s", self.config_path, exc)
