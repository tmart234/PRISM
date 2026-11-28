"""FastAPI REST + WebSocket server and mobile-first PWA host for PRISM VJ."""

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

from .config import HARDWARE_PROFILES, FixtureConfig
from .engine import PrismEngine

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent / "web"


class ControlPatch(BaseModel):
    program: str | None = None
    palette: str | None = None
    engine_mode: str | None = None
    brightness: float | None = Field(default=None, ge=0.0, le=1.0)
    speed: float | None = Field(default=None, ge=0.0, le=1.0)
    reactivity: float | None = Field(default=None, ge=0.0, le=1.0)
    trail: float | None = Field(default=None, ge=0.0, le=0.88)
    gamma: float | None = Field(default=None, ge=1.0, le=2.8)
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
) -> FastAPI:
    """Create and configure the PRISM VJ FastAPI application."""
    engine = PrismEngine(config_path=config_path, enable_osc=enable_osc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(title="PRISM VJ", version="2.0.0", lifespan=lifespan)
    app.state.engine = engine

    # --- Core State & Performance Deck ---

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": "2.0.0", "fps": engine._actual_fps}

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

    # --- WLED Fixtures & Auto-Discovery ---

    @app.get("/api/fixtures")
    async def list_fixtures() -> dict[str, Any]:
        return {
            "fixtures": [
                {**fx.model_dump(mode="json"), "stats": engine.ddp.get_stats(fx.id)}
                for fx in engine.config.fixtures
            ]
        }

    @app.post("/api/fixtures")
    async def create_fixture(fixture: FixtureConfig) -> dict[str, Any]:
        saved = engine.add_or_update_fixture(fixture)
        return {"status": "ok", "fixture": saved.model_dump(mode="json")}

    @app.put("/api/fixtures/{fixture_id}")
    async def update_fixture(fixture_id: str, fixture: FixtureConfig) -> dict[str, Any]:
        fixture.id = fixture_id
        saved = engine.add_or_update_fixture(fixture)
        return {"status": "ok", "fixture": saved.model_dump(mode="json")}

    @app.delete("/api/fixtures/{fixture_id}")
    async def remove_fixture(fixture_id: str) -> dict[str, Any]:
        if not engine.delete_fixture(fixture_id):
            raise HTTPException(status_code=404, detail="Fixture not found")
        return {"status": "ok", "deleted": fixture_id}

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

    # --- Audio Input & Demo Grooves ---

    @app.put("/api/audio")
    async def update_audio(patch: AudioPatch) -> dict[str, Any]:
        # Allow explicit null for bpm_override when provided in payload
        raw = patch.model_dump(exclude_unset=True)
        cfg = engine.update_audio_config(raw)
        return {"status": "ok", "audio_config": cfg.model_dump(mode="json"), "live_error": engine.audio.live_error}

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

        # Send immediate hydration snapshot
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
                elif mtype == "browser_audio":
                    spec = data.get("spectrum")
                    rms = float(data.get("rms", 0.0))
                    if isinstance(spec, list):
                        engine.audio.ingest_browser_audio(spec, rms)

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

    # --- Mobile-First PWA Static Frontend ---

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/manifest.json")
    async def manifest() -> FileResponse:
        return FileResponse(WEB_DIR / "manifest.json", media_type="application/manifest+json")

    return app
