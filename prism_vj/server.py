"""FastAPI REST + WebSocket server and mobile/desktop ELM + AI VJ console host for PRISM VJ v3."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .bundle import push_show_bundle
from .config import HARDWARE_PROFILES, ControllerConfig, FixtureConfig, LayerConfig
from .engine import PrismEngine
from .wled import slugify_id

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent / "web"


class OscOutPatch(BaseModel):
    enabled: bool | None = None
    host: str | None = None
    port: int | None = Field(default=None, ge=1024, le=65535)
    profile: str | None = None
    rate_hz: float | None = Field(default=None, ge=1.0, le=60.0)
    send_instruments: bool | None = None
    send_audio_bands: bool | None = None
    send_events: bool | None = None


class ShowImportRequest(BaseModel):
    bundle: dict[str, Any]
    convert_sim_to_live: bool = False


class ShowPushRequest(BaseModel):
    target_url: str = Field(..., min_length=3)
    convert_sim_to_live: bool = True
    include_backdrop: bool = True
    include_media: bool = True
    include_fseq: bool = True


class XlightsLayoutImportRequest(BaseModel):
    rgbeffects_xml: str = Field(..., min_length=10)
    networks_xml: str | None = None
    replace_existing: bool = True
    simulated: bool = False


class FseqUploadRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=96)
    data_b64: str = Field(..., min_length=16)
    auto_play: bool = False


class FseqPlayerRequest(BaseModel):
    action: str | None = None  # play | pause | stop
    sequence_id: str | None = None
    loop: bool | None = None
    speed: float | None = Field(default=None, ge=0.25, le=2.5)
    opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    blend_mode: str | None = None
    position_sec: float | None = Field(default=None, ge=0.0)


class ControlPatch(BaseModel):
    program: str | None = None
    palette: str | None = None
    engine_mode: str | None = None
    brightness: float | None = Field(default=None, ge=0.0, le=1.0)
    speed: float | None = Field(default=None, ge=0.0, le=1.0)
    reactivity: float | None = Field(default=None, ge=0.0, le=1.0)
    trail: float | None = Field(default=None, ge=0.0, le=0.88)
    gamma: float | None = Field(default=None, ge=1.0, le=2.8)
    hue_shift: float | None = Field(default=None, ge=-180.0, le=180.0)
    symmetry: bool | None = None
    auto_vj: bool | None = None
    auto_aggression: float | None = Field(default=None, ge=0.0, le=1.0)
    blackout: bool | None = None
    freeze: bool | None = None
    strobe: bool | None = None
    blinder: bool | None = None


class DropRequest(BaseModel):
    advance_program: bool = True


class ProbeRequest(BaseModel):
    host: str = Field(..., min_length=1)


class DiscoverRequest(BaseModel):
    timeout: float = Field(default=2.0, ge=0.5, le=8.0)
    extra_hosts: list[str] = Field(default_factory=list)
    auto_add: bool = False


class AudioPatch(BaseModel):
    source: str | None = None
    device_index: int | None = None
    demo_preset: str | None = None
    gain: float | None = Field(default=None, ge=0.1, le=4.0)
    noise_floor: float | None = Field(default=None, ge=0.0, le=0.5)
    bpm_override: float | None = None
    per_band_agc: bool | None = None
    hpss_enabled: bool | None = None


class AudioAIPatch(BaseModel):
    enabled: bool | None = None
    backend: str | None = None
    models_dir: str | None = None
    hop_seconds: float | None = Field(default=None, ge=0.15, le=4.0)
    window_seconds: float | None = Field(default=None, ge=1.0, le=6.0)
    smoothing: float | None = Field(default=None, ge=0.05, le=0.95)
    vibe_steering: bool | None = None
    key_hue_shift: bool | None = None


class ShowControlPatch(BaseModel):
    link_enabled: bool | None = None
    link_carabiner_host: str | None = None
    link_carabiner_port: int | None = Field(default=None, ge=1024, le=65535)
    midi_enabled: bool | None = None
    midi_port: str | None = None
    dmx_in_enabled: bool | None = None
    dmx_in_protocol: str | None = None
    dmx_in_universe: int | None = Field(default=None, ge=0, le=63999)
    dmx_in_start_channel: int | None = Field(default=None, ge=1, le=500)


class LayerPatch(BaseModel):
    name: str | None = None
    source_type: str | None = None
    program: str | None = None
    canvas_shader: str | None = None
    media_id: str | None = None
    palette: str | None = None
    zones: list[str] | None = None
    blend_mode: str | None = None
    opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    enabled: bool | None = None
    audio_stem: str | None = None
    speed_mult: float | None = Field(default=None, ge=0.1, le=3.0)
    reactivity_mult: float | None = Field(default=None, ge=0.0, le=2.0)


class FixtureTransformPatch(BaseModel):
    x: float | None = Field(default=None, ge=-2.5, le=2.5)
    y: float | None = Field(default=None, ge=-2.5, le=2.5)
    z: float | None = Field(default=None, ge=-2.5, le=2.5)
    angle: float | None = Field(default=None, ge=-180.0, le=180.0)
    pitch: float | None = Field(default=None, ge=-180.0, le=180.0)
    length: float | None = Field(default=None, ge=0.05, le=4.0)
    shape: str | None = None
    role: str | None = None
    zones: list[str] | None = None
    reverse: bool | None = None
    points: list[list[float]] | None = None
    matrix_width: int | None = Field(default=None, ge=0, le=256)
    matrix_height: int | None = Field(default=None, ge=0, le=256)
    serpentine: bool | None = None
    controller_id: str | None = None
    start_pixel: int | None = Field(default=None, ge=0, le=16384)
    led_count: int | None = Field(default=None, ge=1, le=8192)
    protocol: str | None = None
    pixel_format: str | None = None
    start_universe: int | None = Field(default=None, ge=0, le=63999)
    color_balance: list[float] | None = None
    enabled: bool | None = None
    simulated: bool | None = None


class LocatorRequest(BaseModel):
    active: bool = True
    fixture_id: str | None = None
    mode: str = "chase"
    pixel_index: int = Field(default=0, ge=0, le=16384)


class GrayCodeStartRequest(BaseModel):
    fixture_id: str


class GrayCodeStepRequest(BaseModel):
    step_index: int = Field(..., ge=0, le=64)


class GrayCodeBlobsRequest(BaseModel):
    step_index: int = Field(..., ge=0, le=64)
    blobs: list[list[float]] = Field(default_factory=list)


class GrayCodeDecodeRequest(BaseModel):
    match_radius: float = Field(default=0.07, ge=0.01, le=0.4)
    apply_to_fixture: bool = True


class MediaUploadRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    data_b64: str = Field(..., min_length=8)


class BackdropRequest(BaseModel):
    data_url: str | None = None


class LedFxConfigPatch(BaseModel):
    enabled: bool | None = None
    base_url: str | None = None


class LedFxOneshotRequest(BaseModel):
    color: str = "#fff4df"
    ramp: int = 10
    hold: int = 140
    fade: int = 550
    brightness: float = 1.0
    virtual_id: str | None = None


class LedFxVirtualEffectRequest(BaseModel):
    effect_type: str
    config: dict[str, Any] = Field(default_factory=dict)
    fallback: bool | float | None = None


def create_app(
    config_path: Path | str | None = None,
    *,
    enable_osc: bool = True,
    enable_show_control: bool = True,
) -> FastAPI:
    """Create and configure the PRISM VJ v3 FastAPI application."""
    engine = PrismEngine(
        config_path=config_path,
        enable_osc=enable_osc,
        enable_show_control=enable_show_control,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(title="PRISM VJ — Open-Source ELM & AI Lighting Console", version="3.0.0", lifespan=lifespan)
    app.state.engine = engine

    # --- Core State & Performance Deck ---

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "3.0.0",
            "fps": engine._actual_fps,
            "audio_ai_backend": engine.audio_ai.backend_name,
        }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return engine.get_full_state()

    @app.patch("/api/control")
    async def patch_control(patch: ControlPatch) -> dict[str, Any]:
        updates = patch.model_dump(exclude_none=True)
        state = engine.update_control(**updates)
        return {"status": "ok", "state": state, "engine_mode": engine.config.engine_mode}

    @app.post("/api/fx/drop")
    async def post_drop(req: DropRequest) -> dict[str, Any]:
        return engine.trigger_drop(advance_program=req.advance_program)

    @app.post("/api/bpm/tap")
    async def post_tap_bpm() -> dict[str, Any]:
        bpm = engine.tap_bpm()
        return {"bpm": bpm}

    # --- ELM Multi-Layer Compositor & 2D Media ---

    @app.get("/api/layers")
    async def list_layers() -> dict[str, Any]:
        return {
            "layers": [l.model_dump(mode="json") for l in engine.renderer.layers],
            "zones": engine.list_zones(),
        }

    @app.post("/api/layers")
    async def create_layer(layer: LayerConfig) -> dict[str, Any]:
        saved = engine.add_or_update_layer(layer)
        return {"status": "ok", "layer": saved.model_dump(mode="json")}

    @app.patch("/api/layers/{layer_id}")
    async def patch_layer(layer_id: str, patch: LayerPatch) -> dict[str, Any]:
        raw = patch.model_dump(exclude_unset=True)
        updated = engine.update_layer(layer_id, raw, manual=True)
        if updated is None:
            raise HTTPException(status_code=404, detail="Layer not found")
        return {"status": "ok", "layer": updated.model_dump(mode="json")}

    @app.delete("/api/layers/{layer_id}")
    async def remove_layer(layer_id: str) -> dict[str, Any]:
        if not engine.delete_layer(layer_id):
            raise HTTPException(status_code=400, detail="Cannot remove layer (not found or last remaining layer)")
        return {"status": "ok", "deleted": layer_id}

    @app.get("/api/media")
    async def list_media() -> dict[str, Any]:
        return {"media_clips": engine.renderer.media.list_clips()}

    @app.post("/api/media")
    async def upload_media(req: MediaUploadRequest) -> dict[str, Any]:
        clip_id = slugify_id(req.name, fallback="media-clip")
        try:
            clip = engine.renderer.media.load_base64_media(clip_id, req.name, req.data_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok", "clip": clip.to_dict()}

    @app.delete("/api/media/{clip_id}")
    async def delete_media(clip_id: str) -> dict[str, Any]:
        if not engine.renderer.media.delete_clip(clip_id):
            raise HTTPException(status_code=404, detail="Media clip not found")
        return {"status": "ok", "deleted": clip_id}

    # --- Physical Controllers (QuinLED / eDMX Multi-Output) ---

    @app.get("/api/controllers")
    async def list_controllers() -> dict[str, Any]:
        return {
            "controllers": [
                {
                    **c.model_dump(mode="json"),
                    "port": c.effective_port(),
                    "stats": engine.output.get_stats(c.id, c.protocol),
                }
                for c in engine.config.controllers
            ]
        }

    @app.post("/api/controllers")
    async def create_controller(ctrl: ControllerConfig) -> dict[str, Any]:
        saved = engine.add_or_update_controller(ctrl)
        return {"status": "ok", "controller": saved.model_dump(mode="json")}

    @app.put("/api/controllers/{controller_id}")
    async def update_controller(controller_id: str, ctrl: ControllerConfig) -> dict[str, Any]:
        ctrl.id = controller_id
        saved = engine.add_or_update_controller(ctrl)
        return {"status": "ok", "controller": saved.model_dump(mode="json")}

    @app.delete("/api/controllers/{controller_id}")
    async def remove_controller(controller_id: str) -> dict[str, Any]:
        if not engine.delete_controller(controller_id):
            raise HTTPException(status_code=404, detail="Controller not found")
        return {"status": "ok", "deleted": controller_id}

    # --- ELM Fixtures, Stage Transforms, Locator & Camera Gray-Code Mapping ---

    @app.get("/api/fixtures")
    async def list_fixtures() -> dict[str, Any]:
        ctrl_map = {c.id: c for c in engine.config.controllers}
        out = []
        for fx in engine.config.fixtures:
            stats = (
                engine.output.get_stats(fx.controller_id, ctrl_map[fx.controller_id].protocol)
                if fx.controller_id and fx.controller_id in ctrl_map
                else engine.output.get_stats(fx.id, fx.protocol)
            )
            out.append({**fx.model_dump(mode="json"), "stats": stats, "effective_zones": list(fx.effective_zones())})
        return {"fixtures": out, "geometries": engine.renderer.get_geometries_preview(max_samples=64)}

    @app.post("/api/fixtures")
    async def create_fixture(fixture: FixtureConfig) -> dict[str, Any]:
        saved = engine.add_or_update_fixture(fixture)
        return {
            "status": "ok",
            "fixture": saved.model_dump(mode="json"),
            "geometries": engine.renderer.get_geometries_preview(max_samples=64),
        }

    @app.put("/api/fixtures/{fixture_id}")
    async def update_fixture(fixture_id: str, fixture: FixtureConfig) -> dict[str, Any]:
        fixture.id = fixture_id
        saved = engine.add_or_update_fixture(fixture)
        return {
            "status": "ok",
            "fixture": saved.model_dump(mode="json"),
            "geometries": engine.renderer.get_geometries_preview(max_samples=64),
        }

    @app.patch("/api/fixtures/{fixture_id}/transform")
    async def patch_fixture_transform(fixture_id: str, patch: FixtureTransformPatch) -> dict[str, Any]:
        raw = patch.model_dump(exclude_unset=True)
        updated = engine.transform_fixture(fixture_id, raw, persist=True)
        if updated is None:
            raise HTTPException(status_code=404, detail="Fixture not found")
        return {
            "status": "ok",
            "fixture": updated.model_dump(mode="json"),
            "geometries": engine.renderer.get_geometries_preview(max_samples=64),
        }

    @app.delete("/api/fixtures/{fixture_id}")
    async def remove_fixture(fixture_id: str) -> dict[str, Any]:
        if not engine.delete_fixture(fixture_id):
            raise HTTPException(status_code=404, detail="Fixture not found")
        return {"status": "ok", "deleted": fixture_id}

    @app.put("/api/stage/backdrop")
    async def set_stage_backdrop(req: BackdropRequest) -> dict[str, Any]:
        if req.data_url and len(req.data_url) > 2_500_000:
            raise HTTPException(status_code=413, detail="Stage backdrop image too large (keep under ~1.8 MB)")
        engine.config.stage_backdrop = req.data_url
        engine.persist_config()
        return {"status": "ok", "has_backdrop": bool(req.data_url)}

    @app.post("/api/locator")
    async def set_locator(req: LocatorRequest) -> dict[str, Any]:
        status = engine.renderer.locator.configure(
            active=req.active,
            fixture_id=req.fixture_id,
            mode=req.mode,
            pixel_index=req.pixel_index,
        )
        return {"status": "ok", "locator": status}

    @app.post("/api/mapping/graycode/start")
    async def graycode_start(req: GrayCodeStartRequest) -> dict[str, Any]:
        fx = engine.get_fixture(req.fixture_id)
        if not fx:
            raise HTTPException(status_code=404, detail="Fixture not found")
        sess = engine.renderer.gray_mapper.start(fx.id, fx.led_count)
        return {"status": "ok", "session": sess.status()}

    @app.post("/api/mapping/graycode/step")
    async def graycode_step(req: GrayCodeStepRequest) -> dict[str, Any]:
        sess = engine.renderer.gray_mapper.set_step(req.step_index)
        if not sess:
            raise HTTPException(status_code=400, detail="No active Gray-code session")
        return {"status": "ok", "session": sess.status()}

    @app.post("/api/mapping/graycode/blobs")
    async def graycode_blobs(req: GrayCodeBlobsRequest) -> dict[str, Any]:
        try:
            status = engine.renderer.gray_mapper.record_blobs(req.step_index, req.blobs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok", "session": status}

    @app.post("/api/mapping/graycode/decode")
    async def graycode_decode(req: GrayCodeDecodeRequest) -> dict[str, Any]:
        try:
            points = engine.renderer.gray_mapper.decode(match_radius=req.match_radius)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        sess = engine.renderer.gray_mapper.session
        assert sess is not None
        if req.apply_to_fixture:
            engine.transform_fixture(sess.fixture_id, {"shape": "custom", "points": points}, persist=True)
        return {
            "status": "ok",
            "fixture_id": sess.fixture_id,
            "decoded_count": len(points),
            "points": points[:16],
            "session": sess.status(),
        }

    @app.post("/api/mapping/graycode/stop")
    async def graycode_stop() -> dict[str, Any]:
        engine.renderer.gray_mapper.stop()
        return {"status": "ok"}

    # --- WLED Discovery & Diagnostics ---

    @app.post("/api/fixtures/probe")
    async def probe_wled(req: ProbeRequest) -> dict[str, Any]:
        node = await engine.wled.probe(req.host.strip())
        if node is None:
            raise HTTPException(status_code=404, detail=f"No WLED controller responded at {req.host}")
        return {"status": "ok", "device": node.to_dict()}

    @app.post("/api/fixtures/discover")
    async def discover_wled(req: DiscoverRequest) -> dict[str, Any]:
        found = await engine.wled.discover(timeout=req.timeout, extra_hosts=req.extra_hosts)
        added_ids: list[str] = []
        if req.auto_add:
            existing_hosts = {f.host for f in engine.config.fixtures if not f.simulated}
            for node in found:
                if node.host not in existing_hosts:
                    fx = engine.wled.to_fixture_config(node, len(engine.config.fixtures))
                    engine.add_or_update_fixture(fx)
                    added_ids.append(fx.id)
                    existing_hosts.add(node.host)
        return {
            "status": "ok",
            "discovered": [d.to_dict() for d in found],
            "added": added_ids,
        }

    @app.post("/api/fixtures/{fixture_id}/identify")
    async def identify_fixture(fixture_id: str) -> dict[str, Any]:
        fx = engine.get_fixture(fixture_id)
        if not fx:
            raise HTTPException(status_code=404, detail="Fixture not found")
        if fx.simulated:
            engine.renderer.trigger_shockwave(strength=1.1, speed=2.0)
            return {"status": "ok", "simulated": True}
        ok = await engine.wled.identify(fx.host)
        return {"status": "ok" if ok else "unreachable", "simulated": False}

    @app.post("/api/fixtures/{fixture_id}/optimize")
    async def optimize_fixture(fixture_id: str) -> dict[str, Any]:
        fx = engine.get_fixture(fixture_id)
        if not fx:
            raise HTTPException(status_code=404, detail="Fixture not found")
        if fx.simulated:
            return {"status": "ok", "simulated": True}
        profile = HARDWARE_PROFILES.get(fx.hardware, {})
        max_ma = int(profile.get("max_ma", 3000)) if isinstance(profile.get("max_ma"), int) else None
        ok_cfg = await engine.wled.optimize_streaming_config(fx.host, max_ma=max_ma)
        ok_ddp = await engine.wled.prepare_for_ddp(fx.host)
        return {"status": "ok" if (ok_cfg or ok_ddp) else "unreachable", "max_ma": max_ma}

    # --- Tier-1 Audio DSP & Tier-2 Music Context AI ---

    @app.put("/api/audio")
    async def update_audio(patch: AudioPatch) -> dict[str, Any]:
        raw = patch.model_dump(exclude_unset=True)
        cfg = engine.update_audio_config(raw)
        return {"status": "ok", "audio_config": cfg.model_dump(mode="json"), "live_error": engine.audio.live_error}

    @app.get("/api/audio-ai")
    async def get_audio_ai() -> dict[str, Any]:
        return {
            "config": engine.config.audio_ai.model_dump(mode="json"),
            "backend": engine.audio_ai.backend_name,
            "context": engine.audio_ai.context.to_dict(),
        }

    @app.put("/api/audio-ai")
    async def update_audio_ai(patch: AudioAIPatch) -> dict[str, Any]:
        raw = patch.model_dump(exclude_unset=True)
        cfg = engine.update_audio_ai_config(raw)
        return {
            "status": "ok",
            "config": cfg.model_dump(mode="json"),
            "backend": engine.audio_ai.backend_name,
            "context": engine.audio_ai.context.to_dict(),
        }

    # --- Phase-3 Show Control (Link / MIDI / DMX-In) ---

    @app.get("/api/show-control")
    async def get_show_control() -> dict[str, Any]:
        return {
            "config": engine.config.show_control.model_dump(mode="json"),
            "link": engine.link.status(),
            "midi": engine.midi.status(),
            "dmx_in": engine.dmx_in.status(),
        }

    @app.put("/api/show-control")
    async def update_show_control(patch: ShowControlPatch) -> dict[str, Any]:
        raw = patch.model_dump(exclude_unset=True)
        cfg = await engine.update_show_control_config(raw)
        return {
            "status": "ok",
            "config": cfg.model_dump(mode="json"),
            "link": engine.link.status(),
            "midi": engine.midi.status(),
            "dmx_in": engine.dmx_in.status(),
        }

    # --- Universal AI OSC-Out Bridge ---

    @app.get("/api/osc-out")
    async def get_osc_out() -> dict[str, Any]:
        return engine.osc_out.status()

    @app.put("/api/osc-out")
    async def update_osc_out(patch: OscOutPatch) -> dict[str, Any]:
        raw = patch.model_dump(exclude_unset=True)
        engine.update_osc_out_config(raw)
        return {"status": "ok", "osc_out": engine.osc_out.status()}

    @app.post("/api/osc-out/test")
    async def test_osc_out() -> dict[str, Any]:
        was_enabled = engine.config.osc_out.enabled
        engine.osc_out.config.enabled = True
        try:
            pkts = engine.osc_out.emit_frame(
                engine._last_audio,
                engine.audio_ai.context,
                energy_state=engine.conductor.energy_state,
                brightness=engine.state.brightness,
                speed=engine.state.speed,
                reactivity=engine.state.reactivity,
                program=engine.state.program,
                palette=engine.state.palette,
                layer_opacities=[l.opacity for l in engine.renderer.layers],
                force=True,
            )
            pkts += engine.osc_out.emit_drop()
        finally:
            engine.osc_out.config.enabled = was_enabled
        return {"status": "ok", "packets_sent": pkts, "osc_out": engine.osc_out.status()}

    # --- Portable Mac <-> Radxa Show Bundle Export / Import / Direct Push ---

    @app.get("/api/show/export")
    async def api_export_show(
        convert_sim_to_live: bool = False,
        include_backdrop: bool = True,
        include_media: bool = True,
        include_fseq: bool = True,
    ) -> dict[str, Any]:
        return engine.export_show(
            convert_sim_to_live=convert_sim_to_live,
            include_backdrop=include_backdrop,
            include_media=include_media,
            include_fseq=include_fseq,
        )

    @app.post("/api/show/import")
    async def api_import_show(req: ShowImportRequest) -> dict[str, Any]:
        try:
            summary = engine.import_show(req.bundle, convert_sim_to_live=req.convert_sim_to_live)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok", "imported": summary}

    @app.post("/api/show/push")
    async def api_push_show(req: ShowPushRequest) -> dict[str, Any]:
        bundle = engine.export_show(
            convert_sim_to_live=req.convert_sim_to_live,
            include_backdrop=req.include_backdrop,
            include_media=req.include_media,
            include_fseq=req.include_fseq,
        )
        try:
            remote_res = await push_show_bundle(
                req.target_url,
                bundle,
                convert_sim_to_live=req.convert_sim_to_live,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Push to {req.target_url} failed: {exc}") from exc
        return {"status": "ok", "target_url": req.target_url, "remote": remote_res}

    # --- Open-Source xLights XML Layout Import/Export & Native FSEQ v1/v2 Player ---

    @app.post("/api/xlights/import-layout")
    async def api_xlights_import_layout(req: XlightsLayoutImportRequest) -> dict[str, Any]:
        try:
            summary = engine.import_xlights_layout(
                req.rgbeffects_xml,
                networks_xml=req.networks_xml,
                replace_existing=req.replace_existing,
                simulated=req.simulated,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"xLights import failed: {exc}") from exc
        return {
            "status": "ok",
            "imported": summary,
            "geometries": engine.renderer.get_geometries_preview(max_samples=64),
        }

    @app.get("/api/xlights/export-layout")
    async def api_xlights_export_layout() -> dict[str, Any]:
        return {"status": "ok", **engine.export_xlights_layout()}

    @app.get("/api/xlights/sequences")
    async def api_xlights_list_sequences() -> dict[str, Any]:
        return {
            "player": engine.xlights_player.status(),
            "sequences": engine.xlights_player.list_sequences(),
        }

    @app.post("/api/xlights/sequences")
    async def api_xlights_upload_sequence(req: FseqUploadRequest) -> dict[str, Any]:
        seq_id = slugify_id(req.name, fallback="fseq-show")
        try:
            seq = engine.xlights_player.load_base64(seq_id, req.name, req.data_b64, auto_select=True)
            if req.auto_play:
                engine.xlights_player.configure(action="play", sequence_id=seq.id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"FSEQ load failed: {exc}") from exc
        return {
            "status": "ok",
            "sequence": seq.to_dict(),
            "player": engine.xlights_player.status(),
        }

    @app.delete("/api/xlights/sequences/{seq_id}")
    async def api_xlights_delete_sequence(seq_id: str) -> dict[str, Any]:
        if not engine.xlights_player.delete_sequence(seq_id):
            raise HTTPException(status_code=404, detail="FSEQ sequence not found")
        return {
            "status": "ok",
            "deleted": seq_id,
            "player": engine.xlights_player.status(),
        }

    @app.post("/api/xlights/player")
    async def api_xlights_player(req: FseqPlayerRequest) -> dict[str, Any]:
        try:
            status = engine.xlights_player.configure(
                action=req.action,
                sequence_id=req.sequence_id,
                loop=req.loop,
                speed=req.speed,
                opacity=req.opacity,
                blend_mode=req.blend_mode,
                position_sec=req.position_sec,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok", "player": status}

    # --- LedFx Integration ---

    @app.get("/api/ledfx")
    async def get_ledfx() -> dict[str, Any]:
        return await engine.refresh_ledfx()

    @app.put("/api/ledfx/config")
    async def update_ledfx_config(patch: LedFxConfigPatch) -> dict[str, Any]:
        if patch.enabled is not None:
            engine.config.ledfx.enabled = patch.enabled
        if patch.base_url is not None:
            engine.config.ledfx.base_url = patch.base_url.rstrip("/")
            engine.ledfx.set_base_url(engine.config.ledfx.base_url)
        engine.persist_config()
        return await engine.refresh_ledfx()

    @app.post("/api/ledfx/discover")
    async def ledfx_find_devices() -> dict[str, Any]:
        ok = await engine.ledfx.trigger_find_devices()
        snap = await engine.refresh_ledfx()
        return {"status": "ok" if ok else "offline", "ledfx": snap}

    @app.post("/api/ledfx/sync")
    async def ledfx_sync_fixtures() -> dict[str, Any]:
        res = await engine.ledfx.sync_fixtures(engine.config.fixtures, refresh_rate=engine.config.target_fps)
        snap = await engine.refresh_ledfx()
        return {"status": "ok" if res.get("connected") else "offline", **res, "ledfx": snap}

    @app.post("/api/ledfx/scene-pack")
    async def ledfx_deploy_scene_pack() -> dict[str, Any]:
        res = await engine.ledfx.deploy_vj_scene_pack()
        snap = await engine.refresh_ledfx()
        return {"status": "ok" if res.get("connected") else "offline", **res, "ledfx": snap}

    @app.post("/api/ledfx/scenes/{scene_id}/activate")
    async def ledfx_activate_scene(scene_id: str) -> dict[str, Any]:
        ok = await engine.ledfx.activate_scene(scene_id)
        return {"status": "ok" if ok else "failed", "scene_id": scene_id}

    @app.post("/api/ledfx/oneshot")
    async def ledfx_oneshot(req: LedFxOneshotRequest) -> dict[str, Any]:
        ok = await engine.ledfx.fire_oneshot(
            color=req.color,
            ramp=req.ramp,
            hold=req.hold,
            fade=req.fade,
            brightness=req.brightness,
            virtual_id=req.virtual_id,
        )
        return {"status": "ok" if ok else "failed"}

    @app.post("/api/ledfx/virtuals/{virtual_id}/effect")
    async def ledfx_virtual_effect(virtual_id: str, req: LedFxVirtualEffectRequest) -> dict[str, Any]:
        ok = await engine.ledfx.set_virtual_effect(
            virtual_id,
            req.effect_type,
            req.config,
            fallback=req.fallback,
        )
        return {"status": "ok" if ok else "failed"}

    # --- Low-Latency Bidirectional WebSocket ---

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        queue = engine.subscribe_ws()

        await ws.send_json({"type": "hello", "snapshot": engine.get_full_state()})

        async def _sender() -> None:
            while True:
                msg = await queue.get()
                await ws.send_json(msg)

        async def _receiver() -> None:
            while True:
                data = await ws.receive_json()
                mtype = data.get("type")
                if mtype == "control":
                    engine.update_control(**{k: v for k, v in data.items() if k != "type"})
                elif mtype == "xy":
                    engine.update_control(speed=data.get("x"), reactivity=data.get("y"))
                elif mtype == "drop":
                    engine.trigger_drop(advance_program=bool(data.get("advance_program", True)))
                elif mtype == "tap_bpm":
                    engine.tap_bpm()
                elif mtype == "layer_patch":
                    lid = data.get("id")
                    patch = data.get("patch") or {}
                    if isinstance(lid, str) and isinstance(patch, dict):
                        engine.update_layer(lid, patch, manual=True)
                elif mtype == "fixture_transform":
                    fid = data.get("id")
                    patch = data.get("patch") or {}
                    persist = bool(data.get("persist", False))
                    if isinstance(fid, str) and isinstance(patch, dict):
                        engine.transform_fixture(fid, patch, persist=persist)
                elif mtype == "locator":
                    engine.renderer.locator.configure(
                        active=bool(data.get("active", False)),
                        fixture_id=data.get("fixture_id"),
                        mode=str(data.get("mode", "chase")),
                        pixel_index=int(data.get("pixel_index", 0)),
                    )
                elif mtype == "browser_audio":
                    spec = data.get("spectrum")
                    rms = float(data.get("rms", 0.0))
                    if isinstance(spec, list):
                        engine.audio.ingest_browser_audio(spec, rms)
                elif mtype == "xlights_player":
                    try:
                        engine.xlights_player.configure(
                            action=data.get("action"),
                            sequence_id=data.get("sequence_id"),
                            loop=data.get("loop"),
                            speed=data.get("speed"),
                            opacity=data.get("opacity"),
                            blend_mode=data.get("blend_mode"),
                            position_sec=data.get("position_sec"),
                        )
                    except ValueError:
                        pass

        sender_task = asyncio.create_task(_sender())
        receiver_task = asyncio.create_task(_receiver())
        try:
            done, pending = await asyncio.wait(
                {sender_task, receiver_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            for d in done:
                exc = d.exception()
                if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                    logger.debug("WS closed with: %s", exc)
        except WebSocketDisconnect:
            pass
        finally:
            engine.unsubscribe_ws(queue)

    # --- Mobile/Desktop PWA Static Frontend ---

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/manifest.json")
    async def manifest() -> FileResponse:
        return FileResponse(WEB_DIR / "manifest.json", media_type="application/manifest+json")

    return app
