"""Tests for Universal AI OSC-Out Bridge (OSC 1.0 wire encoding + 4 target profiles)
and Portable Mac <-> Radxa Show Bundle Export, Import, and Direct HTTP Push.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from prism_vj.audio import AudioAnalyzer
from prism_vj.audio_ai import MusicContext
from prism_vj.bundle import export_show_bundle, import_show_bundle, push_show_bundle
from prism_vj.config import AudioConfig, OscOutConfig
from prism_vj.engine import PrismEngine
from prism_vj.osc_out import (
    UniversalOscOutBridge,
    decode_osc_packet,
    encode_osc_bundle,
    encode_osc_message,
)
from prism_vj.server import create_app


def test_osc10_encode_decode_roundtrip() -> None:
    m1 = encode_osc_message("/prism/ai/genre", "techno")
    m2 = encode_osc_message("/prism/ai/arousal", 0.75)
    m3 = encode_osc_message("/prism/event/beat", 1)
    assert decode_osc_packet(m1) == [("/prism/ai/genre", ["techno"])]
    decoded_f = decode_osc_packet(m2)
    assert decoded_f[0][0] == "/prism/ai/arousal"
    assert abs(decoded_f[0][1][0] - 0.75) < 1e-5

    bundle = encode_osc_bundle([m1, m2, m3])
    parsed = decode_osc_packet(bundle)
    assert [addr for addr, _ in parsed] == ["/prism/ai/genre", "/prism/ai/arousal", "/prism/event/beat"]


def test_universal_osc_out_bridge_udp_delivery_and_profiles() -> None:
    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind(("127.0.0.1", 0))
    recv_sock.settimeout(1.0)
    port = recv_sock.getsockname()[1]

    audio = AudioAnalyzer(AudioConfig(source="demo", demo_preset="vocal_melodic")).sample(now=10.0)
    audio.beat = True
    audio.downbeat = True
    ctx = MusicContext(
        genre="trance",
        vibe="euphoric_uplifting",
        valence=0.82,
        arousal=0.74,
        vocal_presence=0.85,
        instruments={"drums": 0.7, "bass": 0.6, "synth": 0.9, "vocals": 0.85},
    )

    try:
        for profile, expected_addr in (
            ("universal", "/prism/ai/genre"),
            ("resolume", "/composition/tempocontroller/tempo"),
            ("elm", "/elm/stages/stage1/intensity"),
            ("qlcplus", "/qlc/vocal"),
        ):
            bridge = UniversalOscOutBridge(
                OscOutConfig(enabled=True, host="127.0.0.1", port=port, profile=profile, rate_hz=30.0)
            )
            try:
                pkts = bridge.emit_frame(
                    audio,
                    ctx,
                    energy_state="DROP",
                    brightness=0.9,
                    speed=0.6,
                    reactivity=0.8,
                    program="solar_corona",
                    palette="biolume",
                    layer_opacities=[1.0, 0.75, 0.4],
                    now=100.0,
                    force=True,
                )
                assert pkts >= 1
                seen: dict[str, list] = {}
                for _ in range(pkts):
                    raw, _ = recv_sock.recvfrom(4096)
                    for addr, args in decode_osc_packet(raw):
                        seen[addr] = args
                assert expected_addr in seen
                assert "/prism/ai/genre" in seen and seen["/prism/ai/genre"] == ["trance"]
                assert "/prism/ai/instrument/vocals" in seen
                assert "/prism/event/beat" in seen

                # Drop impulse emits immediately
                drop_pkts = bridge.emit_drop()
                assert drop_pkts == 1
                raw_drop, _ = recv_sock.recvfrom(4096)
                drop_addrs = [a for a, _ in decode_osc_packet(raw_drop)]
                assert "/prism/event/drop" in drop_addrs
            finally:
                bridge.close()
    finally:
        recv_sock.close()


def test_mac_to_radxa_show_bundle_roundtrip_with_media_and_live_conversion(tmp_path: Path) -> None:
    from PIL import Image  # type: ignore[import-untyped]

    mac_engine = PrismEngine(config_path=tmp_path / "mac_rig.yaml", enable_osc=False, enable_show_control=False)
    radxa_engine = PrismEngine(config_path=tmp_path / "radxa_rig.yaml", enable_osc=False, enable_show_control=False)
    try:
        # Map & customize on Mac: move a prop in 3D, add a stage backdrop, upload an animated GIF
        mac_engine.config.name = "Warehouse Show 2026"
        mac_engine.transform_fixture("booth-dig2go", {"x": 0.22, "y": -0.30, "z": 0.45})
        mac_engine.config.stage_backdrop = "data:image/png;base64,iVBORw0KGgo="
        mac_engine.update_osc_out_config({"enabled": True, "host": "192.168.4.50", "port": 9001, "profile": "resolume"})

        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (255, 80, 0)).save(
            buf,
            format="GIF",
            save_all=True,
            append_images=[Image.new("RGB", (8, 8), (0, 200, 255))],
            duration=80,
            loop=0,
        )
        mac_engine.renderer.media.load_image_bytes("clip-logo", "Stage Logo", buf.getvalue())

        # Export portable bundle with simulated -> live hardware conversion
        bundle = export_show_bundle(mac_engine, convert_sim_to_live=True)
        assert bundle["schema"] == "prism-show/v3"
        assert len(bundle["media_clips"]) == 1
        assert all(c["simulated"] is False for c in bundle["controllers"])
        assert all(f["simulated"] is False for f in bundle["fixtures"])

        # Import onto fresh Radxa engine
        summary = import_show_bundle(radxa_engine, bundle)
        assert summary["name"] == "Warehouse Show 2026"
        assert summary["media_clips"] == 1
        assert summary["has_backdrop"] is True
        booth = radxa_engine.get_fixture("booth-dig2go")
        assert booth is not None
        assert abs(booth.x - 0.22) < 1e-4 and abs(booth.z - 0.45) < 1e-4
        assert booth.simulated is False
        assert radxa_engine.config.osc_out.profile == "resolume"
        assert len(radxa_engine.renderer.media.list_clips()) == 1
    finally:
        mac_engine.output.close()
        mac_engine.osc_out.close()
        radxa_engine.output.close()
        radxa_engine.osc_out.close()


def test_push_show_bundle_and_rest_api_endpoints(tmp_path: Path) -> None:
    app = create_app(config_path=tmp_path / "rig.yaml", enable_osc=False, enable_show_control=False)
    with TestClient(app) as client:
        # 1. OSC-Out REST config + test pulse
        r_put = client.put("/api/osc-out", json={"enabled": True, "host": "127.0.0.1", "port": 19999, "profile": "qlcplus"})
        assert r_put.status_code == 200
        assert r_put.json()["osc_out"]["profile"] == "qlcplus"

        r_test = client.post("/api/osc-out/test")
        assert r_test.status_code == 200
        assert r_test.json()["packets_sent"] >= 1

        # 2. Export -> Import REST roundtrip
        exported = client.get("/api/show/export?convert_sim_to_live=true").json()
        assert exported["schema"] == "prism-show/v3"
        exported["name"] = "Imported From Mac"

        imp = client.post("/api/show/import", json={"bundle": exported, "convert_sim_to_live": False})
        assert imp.status_code == 200
        assert imp.json()["imported"]["name"] == "Imported From Mac"

    # 3. Direct HTTP push_show_bundle helper with mock transport
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/show/import"
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"status": "ok", "imported": {"fixtures": 5}})

    res = asyncio.run(
        push_show_bundle(
            "prism-vj.local:8080",
            {"schema": "prism-show/v3", "name": "Test Push", "fixtures": []},
            convert_sim_to_live=True,
            transport=httpx.MockTransport(handler),
        )
    )
    assert res["status"] == "ok"
    assert captured and captured[0]["convert_sim_to_live"] is True
