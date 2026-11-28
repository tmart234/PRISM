"""LedFx 2.x REST API integration for PRISM VJ.

Supports full orchestration of a local or LAN LedFx instance:
- Health & status inspection (`/api/info`, `/api/devices`, `/api/virtuals`, `/api/scenes`)
- One-click WLED discovery & DDP device registration (`/api/find_devices`, `POST /api/devices`)
- Scene triggering & curated VJ Scene Pack deployment (`PUT /api/scenes`, `POST /api/scenes`)
- Live effect parameter modulation & momentary fallback effects (`/api/virtuals/{id}/effects`, `/fallback`)
- Instant blinder / strobe / drop flashes across all virtuals (`POST /api/virtuals_tools` oneshot)
- Clean virtual stop/activate handoff when switching between Native DDP and LedFx modes.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from .config import FixtureConfig

logger = logging.getLogger(__name__)


# Curated VJ Scene Pack mapped to widely available LedFx 2.x built-in effects
LEDFX_VJ_SCENE_PACK: list[dict[str, Any]] = [
    {
        "id": "prism-abyssal",
        "name": "PRISM Abyssal",
        "tags": "prism,ambient,deep",
        "effect_type": "wavelength",
        "config": {
            "gradient_name": "linear-gradient(90deg, #02121a 0%, #0ea5e9 55%, #5eead4 100%)",
            "brightness": 0.9,
            "blur": 3.5,
            "mirror": True,
            "speed": 1.2,
        },
    },
    {
        "id": "prism-solar-drop",
        "name": "PRISM Solar Drop",
        "tags": "prism,drop,high-energy",
        "effect_type": "energy",
        "config": {
            "color_lows": "#ff2a1f",
            "color_mids": "#f59e0b",
            "color_high": "#fff7d6",
            "sensitivity": 0.78,
            "mixing_mode": "additive",
            "blur": 1.5,
            "brightness": 1.0,
            "mirror": True,
        },
    },
    {
        "id": "prism-kinetic-scroll",
        "name": "PRISM Kinetic",
        "tags": "prism,groove,techno",
        "effect_type": "scroll",
        "config": {
            "color_lows": "#ff4d2d",
            "color_mids": "#f59e0b",
            "color_high": "#38bdf8",
            "speed": 4.2,
            "decay": 0.94,
            "blur": 2.0,
            "brightness": 0.95,
            "mirror": True,
        },
    },
    {
        "id": "prism-sub-horizon",
        "name": "PRISM Sub Horizon",
        "tags": "prism,bass,cinematic",
        "effect_type": "power",
        "config": {
            "gradient_name": "linear-gradient(90deg, #1b0709 0%, #dc2626 48%, #fbbf24 100%)",
            "bass_decay_rate": 0.14,
            "blur": 2.4,
            "brightness": 0.95,
            "mirror": True,
        },
    },
    {
        "id": "prism-velvet-strobe",
        "name": "PRISM Velvet Pulse",
        "tags": "prism,buildup,club",
        "effect_type": "strobe",
        "config": {
            "strobe_color": "#fff3dc",
            "strobe_decay_rate": 0.72,
            "beat_skip": "none",
            "brightness": 0.9,
            "mirror": False,
        },
    },
    {
        "id": "prism-afterglow",
        "name": "PRISM Afterglow",
        "tags": "prism,breakdown,chill",
        "effect_type": "gradient",
        "config": {
            "gradient_name": "linear-gradient(90deg, #0b1120 0%, #0284c7 45%, #f59e0b 100%)",
            "speed": 0.85,
            "blur": 4.0,
            "brightness": 0.75,
            "mirror": True,
        },
    },
]


class LedFxClient:
    """Async REST client for LedFx 2.x."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8888",
        timeout: float = 2.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._transport = transport
        self.connected: bool = False
        self.version: str | None = None
        self.last_error: str | None = None

    def set_base_url(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def _client(self) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {"base_url": self.base_url, "timeout": self._timeout}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    async def _request(self, method: str, path: str, json_body: Any = None) -> dict[str, Any] | None:
        try:
            async with self._client() as client:
                resp = await client.request(method, path, json=json_body)
                resp.raise_for_status()
                self.connected = True
                self.last_error = None
                return resp.json()
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            logger.debug("LedFx %s %s failed: %s", method, path, exc)
            return None

    async def get_info(self) -> dict[str, Any] | None:
        data = await self._request("GET", "/api/info")
        if data:
            self.version = str(data.get("version") or "2.x")
        return data

    async def get_devices(self) -> dict[str, Any]:
        data = await self._request("GET", "/api/devices")
        if not data:
            return {}
        return data.get("devices", data) if isinstance(data, dict) else {}

    async def get_virtuals(self) -> dict[str, Any]:
        data = await self._request("GET", "/api/virtuals")
        if not data:
            return {}
        return data.get("virtuals", data) if isinstance(data, dict) else {}

    async def get_scenes(self) -> dict[str, Any]:
        data = await self._request("GET", "/api/scenes")
        if not data:
            return {}
        return data.get("scenes", data) if isinstance(data, dict) else {}

    async def get_audio_devices(self) -> dict[str, Any]:
        data = await self._request("GET", "/api/audio/devices")
        return data or {}

    async def set_audio_device(self, device_index: int) -> bool:
        res = await self._request("PUT", "/api/audio/devices", {"audio_device": int(device_index)})
        return bool(res and res.get("status") != "failed")

    async def get_snapshot(self) -> dict[str, Any]:
        """Fetch live LedFx status, devices, virtuals, and scenes in one snapshot."""
        info = await self.get_info()
        if not info:
            return {
                "connected": False,
                "base_url": self.base_url,
                "version": None,
                "error": self.last_error,
                "devices": {},
                "virtuals": {},
                "scenes": {},
            }

        devices = await self.get_devices()
        virtuals = await self.get_virtuals()
        scenes = await self.get_scenes()
        return {
            "connected": True,
            "base_url": self.base_url,
            "version": self.version,
            "error": None,
            "devices": devices,
            "virtuals": virtuals,
            "scenes": scenes,
        }

    async def trigger_find_devices(self) -> bool:
        """Ask LedFx to auto-discover all WLED devices on the LAN using DDP."""
        res = await self._request("POST", "/api/find_devices")
        return bool(res)

    async def register_fixture(self, fixture: FixtureConfig, *, refresh_rate: int = 60) -> dict[str, Any] | None:
        """Register a PRISM WLED fixture into LedFx as a DDP-backed WLED device."""
        payload = {
            "type": "ddp",
            "config": {
                "name": fixture.name,
                "ip_address": fixture.host,
                "port": fixture.port,
                "pixel_count": fixture.led_count,
                "refresh_rate": refresh_rate,
                "destination_id": fixture.ddp_destination_id,
                "create_segments": False,
            },
        }
        return await self._request("POST", "/api/devices", payload)

    async def sync_fixtures(self, fixtures: list[FixtureConfig], *, refresh_rate: int = 60) -> dict[str, Any]:
        """Push non-simulated PRISM WLED fixtures into LedFx if not already present by IP."""
        existing = await self.get_devices()
        existing_ips: set[str] = set()
        for dev in existing.values():
            if isinstance(dev, dict):
                cfg = dev.get("config", {})
                if isinstance(cfg, dict) and cfg.get("ip_address"):
                    existing_ips.add(str(cfg["ip_address"]))

        added: list[str] = []
        skipped: list[str] = []
        for fx in fixtures:
            if fx.simulated or not fx.enabled:
                skipped.append(fx.id)
                continue
            if fx.host in existing_ips:
                skipped.append(fx.id)
                continue
            res = await self.register_fixture(fx, refresh_rate=refresh_rate)
            if res and res.get("status") != "failed":
                added.append(fx.id)
                existing_ips.add(fx.host)
        return {"added": added, "skipped": skipped, "connected": self.connected}

    async def activate_scene(self, scene_id: str) -> bool:
        res = await self._request("PUT", "/api/scenes", {"id": scene_id, "action": "activate"})
        return bool(res and res.get("status") != "failed")

    async def deactivate_scene(self, scene_id: str) -> bool:
        res = await self._request("PUT", "/api/scenes", {"id": scene_id, "action": "deactivate"})
        return bool(res and res.get("status") != "failed")

    async def deploy_vj_scene_pack(self) -> dict[str, Any]:
        """Install PRISM's curated VJ Scene Pack across all current LedFx virtuals."""
        virtuals = await self.get_virtuals()
        virtual_ids = list(virtuals.keys())
        if not virtual_ids:
            return {"deployed": [], "reason": "No LedFx virtuals configured yet", "connected": self.connected}

        deployed: list[str] = []
        for scene in LEDFX_VJ_SCENE_PACK:
            scene_virtuals = {
                vid: {
                    "action": "activate",
                    "type": scene["effect_type"],
                    "config": dict(scene["config"]),
                }
                for vid in virtual_ids
            }
            payload = {
                "name": scene["name"],
                "scene_tags": scene["tags"],
                "virtuals": scene_virtuals,
            }
            res = await self._request("POST", "/api/scenes", payload)
            if res and res.get("status") != "failed":
                deployed.append(scene["name"])

        return {"deployed": deployed, "virtual_count": len(virtual_ids), "connected": self.connected}

    async def set_virtual_active(self, virtual_id: str, active: bool) -> bool:
        res = await self._request("PUT", f"/api/virtuals/{virtual_id}", {"active": bool(active)})
        return bool(res and res.get("status") != "failed")

    async def set_all_virtuals_active(self, active: bool) -> int:
        """Pause or resume all LedFx virtuals for clean DDP handoff."""
        virtuals = await self.get_virtuals()
        updated = 0
        for vid in virtuals:
            if await self.set_virtual_active(vid, active):
                updated += 1
        return updated

    async def set_virtual_effect(
        self,
        virtual_id: str,
        effect_type: str,
        config: dict[str, Any] | None = None,
        *,
        fallback: bool | float | None = None,
    ) -> bool:
        body: dict[str, Any] = {"type": effect_type, "config": config or {}}
        if fallback is not None:
            body["fallback"] = fallback
        res = await self._request("POST", f"/api/virtuals/{virtual_id}/effects", body)
        return bool(res and res.get("status") != "failed")

    async def update_all_virtual_configs(self, patch: dict[str, Any]) -> int:
        """Modulate live parameters (brightness, speed, blur) across active LedFx virtuals."""
        virtuals = await self.get_virtuals()
        updated = 0
        for vid, vinfo in virtuals.items():
            if not isinstance(vinfo, dict) or not vinfo.get("active"):
                continue
            effect = vinfo.get("effect") or {}
            effect_type = effect.get("type")
            if not effect_type:
                continue
            current_cfg = dict(effect.get("config") or {})
            current_cfg.update(patch)
            res = await self._request(
                "PUT",
                f"/api/virtuals/{vid}/effects",
                {"type": effect_type, "config": current_cfg},
            )
            if res and res.get("status") != "failed":
                updated += 1
        return updated

    async def fire_oneshot(
        self,
        *,
        color: str = "#fff4df",
        ramp: int = 10,
        hold: int = 140,
        fade: int = 550,
        brightness: float = 1.0,
        virtual_id: str | None = None,
    ) -> bool:
        """Trigger a LedFx oneshot impact flash (blinder, drop flash, strobe hit)."""
        path = f"/api/virtuals_tools/{virtual_id}" if virtual_id else "/api/virtuals_tools"
        payload = {
            "tool": "oneshot",
            "color": color,
            "ramp": max(0, int(ramp)),
            "hold": max(0, int(hold)),
            "fade": max(0, int(fade)),
            "brightness": max(0.0, min(1.0, float(brightness))),
        }
        res = await self._request("POST", path, payload)
        return bool(res and res.get("status") != "failed")

    async def cancel_oneshots(self) -> bool:
        res = await self._request("PUT", "/api/virtuals_tools", {"tool": "oneshot"})
        return bool(res and res.get("status") != "failed")

    async def force_blackout(self) -> bool:
        res = await self._request("PUT", "/api/virtuals_tools", {"tool": "force_color", "color": "#000000"})
        return bool(res and res.get("status") != "failed")
