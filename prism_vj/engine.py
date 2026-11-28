"""Master async 60 FPS PRISM VJ Engine orchestrating audio, visuals, DDP, LedFx, OSC, and WS preview."""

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
from .conductor import AutoVJConductor
from .config import (
    HARDWARE_PROFILES,
    AudioConfig,
    EngineMode,
    FixtureConfig,
    RigConfig,
    load_config,
    save_config,
)
from .ddp import DDPSender
from .effects import PROGRAM_MAP, PROGRAMS, PerformanceState, VisualRenderer
from .ledfx import LEDFX_VJ_SCENE_PACK, LedFxClient
from .osc_server import PrismOSCServer
from .palettes import PALETTE_LIST
from .wled import WLEDClient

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
    """Core real-time VJ runtime running on Radxa Zero 3W, Raspberry Pi 5, or dev workstation."""

    def __init__(self, config_path: Path | str | None = None, *, enable_osc: bool = True) -> None:
        self.config, self.config_path = load_config(config_path)
        self.state = PerformanceState()
        self.audio = AudioAnalyzer(self.config.audio)
        self.conductor = AutoVJConductor()
        self.renderer = VisualRenderer(self.config.fixtures, self.state)
        self.ddp = DDPSender()
        self.wled = WLEDClient()
        self.ledfx = LedFxClient(base_url=self.config.ledfx.base_url)
        self.osc = PrismOSCServer(self, host=self.config.osc.host, port=self.config.osc.port)
        self._enable_osc = enable_osc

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
        if self._enable_osc and self.config.osc.enabled:
            await self.osc.start()
        self._loop_task = asyncio.create_task(self._render_loop(), name="prism-render-loop")
        if self.config.ledfx.enabled:
            self._ledfx_poll_task = asyncio.create_task(self._ledfx_poller(), name="prism-ledfx-poller")
        logger.info(
            "PRISM VJ Engine started (%s mode, %d fixtures, target %d FPS)",
            self.config.engine_mode,
            len(self.config.fixtures),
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

        # Gracefully clear physical fixtures on shutdown
        for fx in self.config.fixtures:
            if fx.enabled and not fx.simulated:
                self.ddp.send_blackout(fx.id, fx.host, fx.led_count, port=fx.port, destination_id=fx.ddp_destination_id)
        self.osc.stop()
        self.audio.stop()
        self.ddp.close()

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

            cue = self.conductor.evaluate(
                audio,
                enabled=self.state.auto_vj,
                aggression=self.state.auto_aggression,
                current_program=self.state.program,
                now=now,
            )
            if cue.new_program:
                self.renderer.set_program(cue.new_program, snap=cue.snap_transition)
                self._sync_ledfx_program(cue.new_program)
            if cue.new_palette:
                self.renderer.set_palette(cue.new_palette, instant=cue.snap_transition)
            if cue.trigger_drop_hit:
                self.renderer.trigger_drop_hit()
                self._sync_ledfx_oneshot("#fff4df", ramp=5, hold=110, fade=480)

            frames = self.renderer.render(audio, dt)
            self._last_frames = frames

            # Transmit real DDP packets over IP when Native engine owns the WLED fixtures
            if self.config.engine_mode in ("native", "hybrid"):
                for fx in self.config.fixtures:
                    if not fx.enabled or fx.simulated:
                        continue
                    pix = frames.get(fx.id)
                    if pix is not None:
                        self.ddp.send_frame(
                            fx.id,
                            fx.host,
                            pix,
                            port=fx.port,
                            destination_id=fx.ddp_destination_id,
                            reverse=fx.reverse,
                        )

            fps_frames += 1
            if (now - fps_window) >= 1.0:
                self._actual_fps = round(fps_frames / (now - fps_window), 1)
                fps_frames = 0
                fps_window = now

            # Push lightweight ~30 FPS telemetry + fixture preview payload to connected phones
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
        """Construct one compact WebSocket frame for the phone's glowing stage visualizer."""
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
            "conductor": self.conductor.status(),
            "state": asdict(self.state),
            "pixels": encoded_fixtures,
        }

    def get_full_state(self) -> dict[str, Any]:
        """Complete state snapshot for initial UI hydration and REST queries."""
        fixtures_out = []
        for fx in self.config.fixtures:
            item = fx.model_dump(mode="json")
            item["stats"] = self.ddp.get_stats(fx.id)
            fixtures_out.append(item)

        return {
            "name": self.config.name,
            "version": "2.0.0",
            "fps": self._actual_fps,
            "target_fps": self.config.target_fps,
            "engine_mode": self.config.engine_mode,
            "state": asdict(self.state),
            "audio_config": self.config.audio.model_dump(mode="json"),
            "audio_live_error": self.audio.live_error,
            "audio_devices": list_audio_input_devices(),
            "audio": self._last_audio.to_telemetry(),
            "conductor": self.conductor.status(),
            "fixtures": fixtures_out,
            "programs": [p.to_dict() for p in PROGRAMS],
            "palettes": [p.to_dict() for p in PALETTE_LIST],
            "hardware_profiles": HARDWARE_PROFILES,
            "demo_grooves": DEMO_GROOVES,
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
            # Avoid dual UDP 4048 contention on WLED nodes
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
        """Fire a synchronized Drop Hit shockwave + LedFx oneshot and optionally cycle to next high-energy program."""
        self.renderer.trigger_drop_hit()
        self._sync_ledfx_oneshot("#fff4df", ramp=5, hold=160, fade=620)
        if advance_program:
            ids = [p.id for p in PROGRAMS]
            idx = (ids.index(self.state.program) + 1) % len(ids) if self.state.program in ids else 0
            next_id = ids[idx]
            self.renderer.set_program(next_id, snap=True)
            self._sync_ledfx_program(next_id)
        return {"program": self.state.program, "triggered": True}

    def tap_bpm(self) -> float:
        return self.audio.tap_bpm()

    def update_audio_config(self, patch: dict[str, Any]) -> AudioConfig:
        merged = self.config.audio.model_dump()
        merged.update(patch)
        new_cfg = AudioConfig.model_validate(merged)
        self.config.audio = new_cfg
        self.audio.reconfigure(new_cfg)
        self.persist_config()
        return new_cfg

    # --- Fixture CRUD & Persistence ---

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
