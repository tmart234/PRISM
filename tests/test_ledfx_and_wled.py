"""Tests for WLED JSON client hardware profiling and LedFx 2.x REST API orchestration."""

from __future__ import annotations

import asyncio
import json

import httpx

from prism_vj.config import FixtureConfig
from prism_vj.ledfx import LEDFX_VJ_SCENE_PACK, LedFxClient
from prism_vj.wled import WLEDClient, infer_hardware_kind


def test_wled_hardware_inference_and_probe() -> None:
    assert infer_hardware_kind("QuinLED-Dig2Go-Booth", 144, 1) == "dig2go"
    assert infer_hardware_kind("Stage-Dig-Next-2", 300, 2) == "dig-next-2"
    assert infer_hardware_kind("Garage-DigQuad", 480, 4) == "dig-quad"
    assert infer_hardware_kind("Custom-Ring", 60, 1) == "custom"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/json/info":
            return httpx.Response(
                200,
                json={
                    "name": "Dig2Go-Totem",
                    "ver": "0.15.0",
                    "arch": "esp32",
                    "mac": "aabbccddeeff",
                    "udpport": 21324,
                    "live": False,
                    "leds": {"count": 144, "seglc": [1]},
                    "wifi": {"rssi": -54},
                },
            )
        if request.url.path in ("/json/state", "/json/cfg"):
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404)

    async def _run() -> None:
        client = WLEDClient(transport=httpx.MockTransport(handler))
        node = await client.probe("192.168.4.21")
        assert node is not None
        assert node.name == "Dig2Go-Totem"
        assert node.led_count == 144
        assert node.hardware_guess == "dig2go"
        assert node.rssi == -54
        assert await client.optimize_streaming_config("192.168.4.21", max_ma=2500)
        assert await client.prepare_for_ddp("192.168.4.21")

    asyncio.run(_run())


def test_ledfx_rest_client_sync_scenes_and_oneshot() -> None:
    recorded: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded.append((request.method, request.url.path, body))

        if request.url.path == "/api/info":
            return httpx.Response(200, json={"name": "LedFx", "version": "2.2.0"})
        if request.url.path == "/api/devices" and request.method == "GET":
            return httpx.Response(200, json={"devices": {}})
        if request.url.path == "/api/devices" and request.method == "POST":
            return httpx.Response(200, json={"status": "success", "device": body})
        if request.url.path == "/api/virtuals" and request.method == "GET":
            return httpx.Response(
                200,
                json={"virtuals": {"booth-dig2go": {"active": True, "effect": {"type": "scroll", "config": {}}}}},
            )
        if request.url.path == "/api/scenes" and request.method == "GET":
            return httpx.Response(200, json={"scenes": {"prism-abyssal": {"name": "PRISM Abyssal", "active": False}}})
        if request.url.path == "/api/scenes" and request.method in ("POST", "PUT"):
            return httpx.Response(200, json={"status": "success"})
        if request.url.path == "/api/virtuals_tools" and request.method == "POST":
            return httpx.Response(200, json={"status": "success", "tool": "oneshot"})
        return httpx.Response(200, json={"status": "success"})

    async def _run() -> None:
        client = LedFxClient(base_url="http://127.0.0.1:8888", transport=httpx.MockTransport(handler))
        snap = await client.get_snapshot()
        assert snap["connected"] is True
        assert snap["version"] == "2.2.0"

        fx = FixtureConfig(id="booth-dig2go", name="Booth", host="192.168.4.21", led_count=144, simulated=False)
        sync_res = await client.sync_fixtures([fx])
        assert sync_res["added"] == ["booth-dig2go"]

        pack_res = await client.deploy_vj_scene_pack()
        assert len(pack_res["deployed"]) == len(LEDFX_VJ_SCENE_PACK)

        assert await client.activate_scene("prism-abyssal")
        assert await client.fire_oneshot(color="#ffffff", ramp=10, hold=120, fade=400)

    asyncio.run(_run())

    # Verify exact LedFx 2.x payloads
    scene_puts = [b for m, p, b in recorded if m == "PUT" and p == "/api/scenes"]
    assert scene_puts == [{"id": "prism-abyssal", "action": "activate"}]

    oneshots = [b for m, p, b in recorded if m == "POST" and p == "/api/virtuals_tools"]
    assert oneshots and oneshots[0]["tool"] == "oneshot"
    assert oneshots[0]["color"] == "#ffffff"
