"""Portable Mac ↔ Radxa Zero 3W Show Bundle Export, Import, and Direct HTTP Push.

Allows designers to lay out 2D/3D LED props, QuinLED multi-output controllers, ELM layers,
stage photo backdrops, and uploaded animated GIF media on a Mac's big screen, then export
a single ``.prism.json`` show bundle or push it live in one click to a headless Radxa Zero 3W.
"""

from __future__ import annotations

import base64
from dataclasses import asdict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import httpx

from . import __version__
from .config import (
    AudioAIConfig,
    ControllerConfig,
    FixtureConfig,
    LayerConfig,
    OscOutConfig,
    ShowControlConfig,
    default_layers,
)

if TYPE_CHECKING:
    from .engine import PrismEngine

SHOW_BUNDLE_SCHEMA = "prism-show/v3"


def export_show_bundle(
    engine: PrismEngine,
    *,
    convert_sim_to_live: bool = False,
    include_backdrop: bool = True,
    include_media: bool = True,
    include_fseq: bool = True,
) -> dict[str, Any]:
    """Serialize the complete mapped show (controllers, fixtures, layers, state, backdrop, media & xLights FSEQ)."""
    controllers = []
    for c in engine.config.controllers:
        cd = c.model_dump(mode="json")
        if convert_sim_to_live:
            cd["simulated"] = False
        controllers.append(cd)

    fixtures = []
    for f in engine.config.fixtures:
        fd = f.model_dump(mode="json")
        if convert_sim_to_live:
            fd["simulated"] = False
        fixtures.append(fd)

    media_payloads: list[dict[str, Any]] = []
    if include_media:
        for clip in engine.renderer.media.iter_clips():
            if clip.raw_bytes:
                media_payloads.append(
                    {
                        "id": clip.id,
                        "name": clip.name,
                        "data_b64": base64.b64encode(clip.raw_bytes).decode("ascii"),
                    }
                )

    fseq_payloads: list[dict[str, Any]] = []
    if include_fseq:
        for seq in engine.xlights_player.iter_sequences():
            if seq.raw_bytes:
                fseq_payloads.append(
                    {
                        "id": seq.id,
                        "name": seq.name,
                        "data_b64": base64.b64encode(seq.raw_bytes).decode("ascii"),
                    }
                )

    return {
        "schema": SHOW_BUNDLE_SCHEMA,
        "prism_version": __version__,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "name": engine.config.name,
        "target_fps": engine.config.target_fps,
        "engine_mode": engine.config.engine_mode,
        "state": asdict(engine.state),
        "controllers": controllers,
        "fixtures": fixtures,
        "layers": [l.model_dump(mode="json") for l in engine.renderer.layers],
        "audio_ai": engine.config.audio_ai.model_dump(mode="json"),
        "osc_out": engine.config.osc_out.model_dump(mode="json"),
        "show_control": engine.config.show_control.model_dump(mode="json"),
        "stage_backdrop": engine.config.stage_backdrop if include_backdrop else None,
        "media_clips": media_payloads,
        "xlights_sequences": fseq_payloads,
    }


def import_show_bundle(
    engine: PrismEngine,
    bundle: dict[str, Any],
    *,
    convert_sim_to_live: bool = False,
) -> dict[str, Any]:
    """Validate and apply a portable `.prism.json` show bundle cleanly to a running PrismEngine."""
    if not isinstance(bundle, dict):
        raise ValueError("Show bundle must be a JSON object")

    schema = str(bundle.get("schema") or "")
    if schema and not schema.startswith("prism-show/"):
        raise ValueError(f"Unsupported show bundle schema: {schema}")

    controllers_raw = bundle.get("controllers") or []
    fixtures_raw = bundle.get("fixtures") or []
    layers_raw = bundle.get("layers") or []

    controllers = [ControllerConfig.model_validate(c) for c in controllers_raw]
    fixtures = [FixtureConfig.model_validate(f) for f in fixtures_raw]
    layers = [LayerConfig.model_validate(l) for l in layers_raw] if layers_raw else default_layers()

    if convert_sim_to_live:
        for c in controllers:
            c.simulated = False
        for f in fixtures:
            f.simulated = False

    if bundle.get("name"):
        engine.config.name = str(bundle["name"])
    if isinstance(bundle.get("target_fps"), int):
        engine.config.target_fps = max(15, min(90, int(bundle["target_fps"])))
    if bundle.get("engine_mode") in ("native", "ledfx", "hybrid"):
        engine.config.engine_mode = bundle["engine_mode"]

    engine.config.controllers = controllers
    if fixtures:
        engine.config.fixtures = fixtures
    engine.config.layers = layers
    if "stage_backdrop" in bundle:
        engine.config.stage_backdrop = bundle.get("stage_backdrop")

    if isinstance(bundle.get("audio_ai"), dict):
        engine.update_audio_ai_config(AudioAIConfig.model_validate(bundle["audio_ai"]).model_dump())
    if isinstance(bundle.get("osc_out"), dict):
        engine.update_osc_out_config(OscOutConfig.model_validate(bundle["osc_out"]).model_dump())
    if isinstance(bundle.get("show_control"), dict):
        # Store show_control settings cleanly (listeners reconnect on next cycle/restart)
        engine.config.show_control = ShowControlConfig.model_validate(bundle["show_control"])

    # Restore embedded GIF/PNG media clips before activating layers that reference them
    loaded_media = 0
    for item in bundle.get("media_clips") or []:
        if isinstance(item, dict) and item.get("id") and item.get("data_b64"):
            try:
                engine.renderer.media.load_base64_media(
                    str(item["id"]),
                    str(item.get("name") or item["id"]),
                    str(item["data_b64"]),
                )
                loaded_media += 1
            except Exception:
                continue

    # Restore embedded xLights .fseq sequences
    loaded_fseq = 0
    for item in bundle.get("xlights_sequences") or []:
        if isinstance(item, dict) and item.get("id") and item.get("data_b64"):
            try:
                engine.xlights_player.load_base64(
                    str(item["id"]),
                    str(item.get("name") or item["id"]),
                    str(item["data_b64"]),
                    auto_select=(loaded_fseq == 0),
                )
                loaded_fseq += 1
            except Exception:
                continue

    engine.renderer.set_fixtures(engine.config.fixtures)
    engine.renderer.set_layers(engine.config.layers)

    if isinstance(bundle.get("state"), dict):
        st = bundle["state"]
        allowed_ctrl = {
            "program", "palette", "brightness", "speed", "reactivity",
            "trail", "gamma", "hue_shift", "symmetry", "auto_vj", "auto_aggression",
        }
        engine.update_control(**{k: v for k, v in st.items() if k in allowed_ctrl})

    engine.persist_config()
    return {
        "name": engine.config.name,
        "controllers": len(engine.config.controllers),
        "fixtures": len(engine.config.fixtures),
        "layers": len(engine.renderer.layers),
        "media_clips": loaded_media,
        "xlights_sequences": loaded_fseq,
        "has_backdrop": bool(engine.config.stage_backdrop),
        "converted_to_live": convert_sim_to_live,
    }


async def push_show_bundle(
    target_base_url: str,
    bundle: dict[str, Any],
    *,
    convert_sim_to_live: bool = False,
    timeout: float = 8.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Push an exported show bundle directly from a Mac workstation to a remote Radxa Zero 3W / Pi 5."""
    base = target_base_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "http://" + base

    kwargs: dict[str, Any] = {"timeout": timeout}
    if transport is not None:
        kwargs["transport"] = transport

    async with httpx.AsyncClient(**kwargs) as client:
        resp = await client.post(
            f"{base}/api/show/import",
            json={"bundle": bundle, "convert_sim_to_live": convert_sim_to_live},
        )
        resp.raise_for_status()
        return resp.json()
