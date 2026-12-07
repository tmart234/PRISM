"""WLED JSON API client and mDNS auto-discovery for Dig2Go, Dig-Next-2, and custom ESP32 nodes."""

from __future__ import annotations

import asyncio
import logging
import re
import socket
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from .config import FixtureConfig, HardwareKind

logger = logging.getLogger(__name__)


@dataclass
class DiscoveredWLED:
    """Metadata retrieved from a live WLED controller over IP."""

    host: str
    name: str
    led_count: int
    version: str
    arch: str
    mac: str
    rssi: int | None
    udp_port: int
    hardware_guess: HardwareKind
    is_matrix: bool = False
    bus_count: int = 1
    live_active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def infer_hardware_kind(name: str, led_count: int, bus_count: int = 1) -> HardwareKind:
    """Heuristically identify QuinLED Dig2Go, Dig-Next-2, Dig-Quad, Dig-Octa, Dig-Uno, or custom WLED."""
    lower = name.lower()
    if "dig2go" in lower or "dig-2go" in lower or "dig_2go" in lower:
        return "dig2go"
    if "octa" in lower or bus_count >= 8:
        return "dig-octa"
    if "next" in lower or "dig-2-next" in lower or "dignext" in lower or "dig-next" in lower:
        return "dig-next-2"
    if "quad" in lower or bus_count >= 4:
        return "dig-quad"
    if "uno" in lower:
        return "dig-uno"
    if bus_count == 2 and led_count >= 200:
        return "dig-next-2"
    return "custom"


def slugify_id(name: str, fallback: str = "wled-node") -> str:
    """Create a URL-safe fixture ID from a WLED device name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:48] or fallback


class WLEDClient:
    """Async HTTP JSON API client for WLED controllers."""

    def __init__(self, timeout: float = 2.5, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._timeout = timeout
        self._transport = transport

    def _make_client(self) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {"timeout": self._timeout}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    async def probe(self, host: str) -> DiscoveredWLED | None:
        """Query `GET /json/info` on a WLED controller and return normalized metadata."""
        url = f"http://{host}/json/info"
        try:
            async with self._make_client() as client:
                resp = await client.get(url)
                resp.raise_for_status()
                info = resp.json()
        except Exception as exc:
            logger.debug("WLED probe failed for %s: %s", host, exc)
            return None

        leds = info.get("leds", {}) or {}
        wifi = info.get("wifi", {}) or {}
        name = str(info.get("name") or f"WLED-{str(info.get('mac', host))[-4:]}")
        led_count = int(leds.get("count") or 60)
        bus_count = int(leds.get("seglc", [1])[0]) if isinstance(leds.get("seglc"), list) and leds.get("seglc") else 1
        matrix = leds.get("matrix") or {}
        is_matrix = bool(matrix.get("w") and matrix.get("h"))

        return DiscoveredWLED(
            host=host,
            name=name,
            led_count=led_count,
            version=str(info.get("ver") or "unknown"),
            arch=str(info.get("arch") or "esp32"),
            mac=str(info.get("mac") or ""),
            rssi=int(wifi["rssi"]) if isinstance(wifi.get("rssi"), (int, float)) else None,
            udp_port=int(info.get("udpport") or 21324),
            hardware_guess=infer_hardware_kind(name, led_count, bus_count),
            is_matrix=is_matrix,
            bus_count=bus_count,
            live_active=bool(info.get("live", False)),
        )

    async def set_state(self, host: str, payload: dict[str, Any]) -> bool:
        """POST state updates to `http://<host>/json/state`."""
        try:
            async with self._make_client() as client:
                resp = await client.post(f"http://{host}/json/state", json=payload)
                resp.raise_for_status()
                return True
        except Exception as exc:
            logger.warning("WLED set_state failed for %s: %s", host, exc)
            return False

    async def prepare_for_ddp(self, host: str, *, brightness: int = 255) -> bool:
        """Wake a WLED controller and ensure it accepts real-time DDP override smoothly."""
        return await self.set_state(
            host,
            {
                "on": True,
                "bri": max(1, min(255, brightness)),
                "lor": 0,  # Allow live DDP override
                "transition": 0,
            },
        )

    async def release_live_override(self, host: str) -> bool:
        """Return a WLED controller to its onboard preset/effect after DDP stops."""
        return await self.set_state(host, {"live": False, "lor": 0})

    async def identify(self, host: str, flashes: int = 3) -> bool:
        """Flash warm amber-white on a physical WLED controller so the VJ can locate it."""
        ok = True
        for _ in range(flashes):
            ok = ok and await self.set_state(
                host,
                {"on": True, "bri": 255, "transition": 0, "seg": [{"fx": 0, "col": [[255, 196, 92]]}]},
            )
            await asyncio.sleep(0.22)
            ok = ok and await self.set_state(
                host,
                {"on": True, "bri": 16, "transition": 0, "seg": [{"fx": 0, "col": [[0, 0, 0]]}]},
            )
            await asyncio.sleep(0.18)
        await self.set_state(host, {"on": True, "bri": 255, "lor": 0})
        return ok

    async def optimize_streaming_config(self, host: str, *, max_ma: int | None = None) -> bool:
        """Disable Wi-Fi power sleep on WLED (eliminates DDP jitter) and optionally set current limit."""
        cfg_patch: dict[str, Any] = {
            "wifi": {"sleep": False},
            "if": {
                "live": {
                    "en": True,
                    "timeout": 25,  # 2.5s fallback if stream stops
                    "maxbri": True,
                }
            },
        }
        if max_ma is not None and max_ma > 0:
            cfg_patch["hw"] = {"led": {"maxpwr": int(max_ma)}}
        try:
            async with self._make_client() as client:
                resp = await client.post(f"http://{host}/json/cfg", json=cfg_patch)
                resp.raise_for_status()
                return True
        except Exception as exc:
            logger.warning("WLED optimize_streaming_config failed for %s: %s", host, exc)
            return False

    async def discover(self, timeout: float = 2.5, extra_hosts: list[str] | None = None) -> list[DiscoveredWLED]:
        """Discover WLED nodes via mDNS (`_wled._tcp.local.`) and optional direct IP probes."""
        candidate_hosts: set[str] = set(extra_hosts or [])

        try:
            from zeroconf import ServiceBrowser, ServiceListener, Zeroconf  # type: ignore[import-untyped]

            class _Listener(ServiceListener):
                def add_service(self, zc: Zeroconf, type_: str, name: str) -> None:
                    info = zc.get_service_info(type_, name, timeout=800)
                    if not info:
                        return
                    for addr in info.addresses:
                        if len(addr) == 4:
                            candidate_hosts.add(socket.inet_ntoa(addr))

                def update_service(self, zc: Zeroconf, type_: str, name: str) -> None:
                    self.add_service(zc, type_, name)

                def remove_service(self, zc: Zeroconf, type_: str, name: str) -> None:
                    pass

            def _scan_mdns() -> None:
                zc = Zeroconf()
                try:
                    ServiceBrowser(zc, "_wled._tcp.local.", _Listener())
                    import time

                    time.sleep(timeout)
                finally:
                    zc.close()

            await asyncio.to_thread(_scan_mdns)
        except ImportError:
            logger.info("zeroconf not installed; skipping mDNS discovery")
        except Exception as exc:
            logger.warning("mDNS WLED discovery failed: %s", exc)

        if not candidate_hosts:
            return []

        results = await asyncio.gather(*(self.probe(ip) for ip in sorted(candidate_hosts)))
        return [item for item in results if item is not None]

    @staticmethod
    def to_fixture_config(node: DiscoveredWLED, existing_count: int = 0) -> FixtureConfig:
        """Convert a discovered WLED node into a ready-to-stream FixtureConfig."""
        slot_x = [0.0, -0.78, 0.78, 0.0, -0.45, 0.45][existing_count % 6]
        slot_y = [-0.42, 0.05, 0.05, 0.55, 0.35, 0.35][existing_count % 6]
        roles = ["center", "left", "right", "overhead", "accent", "accent"]
        shapes = ["bar", "column", "column", "arc", "strip", "strip"]
        return FixtureConfig(
            id=slugify_id(node.name, fallback=f"wled-{existing_count + 1}"),
            name=node.name,
            host=node.host,
            port=4048,
            led_count=node.led_count,
            hardware=node.hardware_guess,
            shape=shapes[existing_count % 6],  # type: ignore[arg-type]
            role=roles[existing_count % 6],  # type: ignore[arg-type]
            x=slot_x,
            y=slot_y,
            simulated=False,
            enabled=True,
        )
