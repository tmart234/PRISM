"""Tests for xLights XML import/export, native FSEQ v1/v2 playback, Show Bundle FSEQ sync, and Mac -> Radxa push."""

from __future__ import annotations

import asyncio
import base64
import struct
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from prism_vj.config import default_demo_controllers, default_demo_fixtures
from prism_vj.mac_push import push_from_studio, push_xlights_folder
from prism_vj.server import create_app
from prism_vj.xlights import (
    FseqPlayer,
    FseqSequence,
    build_fseq_v2_bytes,
    export_xlights_networks_xml,
    export_xlights_rgbeffects_xml,
    parse_xlights_networks,
    parse_xlights_rgbeffects,
)

SAMPLE_NETWORKS_MODERN = """<?xml version="1.0" encoding="UTF-8"?>
<Networks computer="MAC-STUDIO">
  <Controller Id="1" Name="Booth Dig2Go" Description="QuinLED Dig2Go" Protocol="DDP" IP="192.168.4.21" ActiveState="Active">
    <network NetworkType="DDP" ComPort="192.168.4.21" BaudRate="1440" MaxChannels="432" KeepChannelNumbers="0"/>
  </Controller>
  <Controller Id="2" Name="Wings Dig-Next-2" Description="Stage wings" Protocol="E131" IP="192.168.4.22" ActiveState="Active">
    <network NetworkType="E131" ComPort="192.168.4.22" BaudRate="1" MaxChannels="510"/>
    <network NetworkType="E131" ComPort="192.168.4.22" BaudRate="2" MaxChannels="510"/>
  </Controller>
  <Controller Id="3" Name="Matrix Dig-Quad" Description="ArtNet wall" Protocol="ArtNet" IP="192.168.4.23" ActiveState="Active">
    <network NetworkType="ArtNet" ComPort="192.168.4.23" BaudRate="10" MaxChannels="510"/>
  </Controller>
  <Controller Id="4" Name="Preview Only" Protocol="Null" ActiveState="Active">
    <network NetworkType="Null" MaxChannels="90"/>
  </Controller>
</Networks>
"""

SAMPLE_NETWORKS_LEGACY = """<?xml version="1.0" encoding="UTF-8"?>
<Networks>
  <network NetworkType="E131" ComPort="192.168.4.50" BaudRate="1" MaxChannels="510" Description="Legacy Wings"/>
  <network NetworkType="E131" ComPort="192.168.4.50" BaudRate="2" MaxChannels="510" Description="Legacy Wings"/>
  <network NetworkType="DDP" ComPort="192.168.4.51" BaudRate="1440" MaxChannels="300" Description="Legacy Dig2Go"/>
</Networks>
"""

SAMPLE_RGBEFFECTS = """<?xml version="1.0" encoding="UTF-8"?>
<xrgb>
  <models>
    <model name="Booth Bar" DisplayAs="Single Line" StringType="RGB Nodes" parm1="1" parm2="100" parm3="1"
           StartChannel="!Booth Dig2Go:1" Controller="Booth Dig2Go"
           WorldPosX="0" WorldPosY="-150" WorldPosZ="0" ScaleX="300" ScaleY="20" ScaleZ="1" RotateZ="0" Dir="L"/>
    <model name="Booth Accent" DisplayAs="Arches" StringType="RGB Nodes" parm1="1" parm2="44" parm3="1"
           StartChannel=">Booth Bar:1"
           WorldPosX="0" WorldPosY="180" WorldPosZ="20" ScaleX="260" ScaleY="90" ScaleZ="1" RotateZ="0" Dir="R"/>
    <model name="Stage Halo" DisplayAs="Circle" StringType="RGB Nodes" parm1="1" parm2="120" parm3="100"
           StartChannel="#1:1"
           WorldPosX="0" WorldPosY="20" WorldPosZ="-40" ScaleX="150" ScaleY="150" ScaleZ="1" RotateZ="0" Dir="L"/>
    <model name="Poly Neon" DisplayAs="Poly Line" StringType="RGB Nodes" parm1="1" parm2="60" parm3="1"
           SegsList="20,20,20"
           PointData="-100,-50,0,0,80,0,100,-50,0"
           StartChannel=">Stage Halo:1"
           WorldPosX="-250" WorldPosY="40" WorldPosZ="0" ScaleX="1" ScaleY="1" ScaleZ="1" RotateZ="0" Dir="L"/>
    <model name="LED Wall" DisplayAs="Horiz Matrix" StringType="RGB Nodes" parm1="8" parm2="16" parm3="1"
           StartChannel="!Matrix Dig-Quad:1" Controller="Matrix Dig-Quad"
           WorldPosX="260" WorldPosY="40" WorldPosZ="0" ScaleX="140" ScaleY="100" ScaleZ="1" RotateZ="0" Dir="L"/>
    <model name="Totem Logo" DisplayAs="Custom" StringType="RGBW Nodes" parm1="3" parm2="2" parm3="1"
           CustomModel="1,2,3;6,5,4"
           StartChannel="!Preview Only:1"
           WorldPosX="0" WorldPosY="240" WorldPosZ="0" ScaleX="60" ScaleY="40" ScaleZ="1" RotateZ="0" Dir="L"/>
  </models>
</xrgb>
"""


def _build_fseq_v1_bytes(frames: np.ndarray, step_time_ms: int = 25) -> bytes:
    arr = np.ascontiguousarray(frames, dtype=np.uint8)
    frame_count, ch_count = arr.shape
    hdr = bytearray(28)
    hdr[0:4] = b"PSEQ"
    struct.pack_into("<H", hdr, 4, 28)
    hdr[6] = 0
    hdr[7] = 1
    struct.pack_into("<H", hdr, 8, 28)
    struct.pack_into("<I", hdr, 10, ch_count)
    struct.pack_into("<I", hdr, 14, frame_count)
    hdr[18] = step_time_ms
    return bytes(hdr) + arr.tobytes()


def _build_fseq_v2_sparse_bytes(
    sparse_frames: np.ndarray,
    sparse_ranges: list[tuple[int, int]],
    *,
    step_time_ms: int = 25,
) -> bytes:
    arr = np.ascontiguousarray(sparse_frames, dtype=np.uint8)
    frame_count, stored_width = arr.shape
    total_ch = max(s + c for s, c in sparse_ranges)
    data_offset = 32 + 6 * len(sparse_ranges)
    hdr = bytearray(32)
    hdr[0:4] = b"PSEQ"
    struct.pack_into("<H", hdr, 4, data_offset)
    hdr[6] = 0
    hdr[7] = 2
    struct.pack_into("<H", hdr, 8, 32)
    struct.pack_into("<I", hdr, 10, total_ch)
    struct.pack_into("<I", hdr, 14, frame_count)
    hdr[18] = step_time_ms
    hdr[20] = 0  # uncompressed
    hdr[21] = 0
    hdr[22] = len(sparse_ranges)
    sparse_buf = bytearray()
    for start_ch, cnt_ch in sparse_ranges:
        sparse_buf.extend(
            bytes(
                [
                    start_ch & 0xFF,
                    (start_ch >> 8) & 0xFF,
                    (start_ch >> 16) & 0xFF,
                    cnt_ch & 0xFF,
                    (cnt_ch >> 8) & 0xFF,
                    (cnt_ch >> 16) & 0xFF,
                ]
            )
        )
    assert stored_width == sum(c for _, c in sparse_ranges)
    return bytes(hdr) + bytes(sparse_buf) + arr.tobytes()


def test_parse_xlights_networks_modern_and_legacy() -> None:
    net_map = parse_xlights_networks(SAMPLE_NETWORKS_MODERN, simulated=False)
    assert len(net_map.controllers) == 4
    c0, c1, c2, c3 = net_map.controllers

    assert c0.protocol == "ddp" and c0.host == "192.168.4.21" and c0.led_count == 144 and c0.hardware == "dig2go"
    assert c1.protocol == "sacn" and c1.host == "192.168.4.22" and c1.start_universe == 1 and c1.led_count == 340
    assert c2.protocol == "artnet" and c2.host == "192.168.4.23" and c2.start_universe == 10 and c2.led_count == 170
    assert c3.simulated is True  # Null controller forced simulated

    # Verify channel spans accumulated properly (1..432, 433..1452, 1453..1962, 1963..2052)
    assert net_map.spans[0].start_channel == 1
    assert net_map.spans[1].start_channel == 433
    assert net_map.spans[2].start_channel == 1453
    assert net_map.spans[3].start_channel == 1963

    # Legacy flat network format groups adjacent same-host E1.31 universes
    legacy = parse_xlights_networks(SAMPLE_NETWORKS_LEGACY)
    assert len(legacy.controllers) == 2
    assert legacy.controllers[0].protocol == "sacn"
    assert legacy.controllers[0].led_count == 340
    assert legacy.controllers[1].protocol == "ddp"
    assert legacy.controllers[1].led_count == 100


def test_parse_xlights_rgbeffects_models_and_chaining() -> None:
    net_map = parse_xlights_networks(SAMPLE_NETWORKS_MODERN, simulated=True)
    fixtures = parse_xlights_rgbeffects(SAMPLE_RGBEFFECTS, network_map=net_map, simulated=True)
    by_name = {f.name: f for f in fixtures}
    assert len(fixtures) == 6

    bar = by_name["Booth Bar"]
    assert bar.shape == "bar" and bar.led_count == 100
    assert bar.xlights_start_channel == 1
    assert bar.controller_id == net_map.controllers[0].id and bar.start_pixel == 0

    accent = by_name["Booth Accent"]
    assert accent.shape == "arc" and accent.led_count == 44 and accent.reverse is True
    assert accent.xlights_start_channel == 301  # chained after Booth Bar (1..300)
    assert accent.controller_id == net_map.controllers[0].id and accent.start_pixel == 100

    halo = by_name["Stage Halo"]
    assert halo.shape == "ring" and halo.led_count == 120
    assert halo.xlights_start_channel == 433  # Universe #1:1 on Wings Dig-Next-2
    assert halo.controller_id == net_map.controllers[1].id and halo.start_pixel == 0

    poly = by_name["Poly Neon"]
    assert poly.shape == "polyline" and poly.led_count == 60 and len(poly.points) == 3
    assert poly.xlights_start_channel == 433 + 360  # chained after Stage Halo

    wall = by_name["LED Wall"]
    assert wall.shape == "matrix" and wall.matrix_width == 16 and wall.matrix_height == 8 and wall.led_count == 128
    assert wall.controller_id == net_map.controllers[2].id and wall.start_pixel == 0

    logo = by_name["Totem Logo"]
    assert logo.shape == "custom" and logo.led_count == 6 and len(logo.points) == 6
    assert logo.pixel_format == "rgbw"


def test_export_and_reimport_xlights_roundtrip() -> None:
    ctrls = default_demo_controllers()
    fxs = default_demo_fixtures()
    net_xml = export_xlights_networks_xml(ctrls, fxs)
    rgb_xml = export_xlights_rgbeffects_xml(ctrls, fxs)

    net_map = parse_xlights_networks(net_xml, simulated=True)
    re_fxs = parse_xlights_rgbeffects(rgb_xml, network_map=net_map, simulated=True)

    assert len(net_map.controllers) == len(ctrls)
    assert len(re_fxs) == len(fxs)
    assert [f.led_count for f in re_fxs] == [f.led_count for f in fxs]
    assert [f.name for f in re_fxs] == [f.name for f in fxs]


def test_fseq_v1_v2_zlib_sparse_and_player_blending() -> None:
    # Synthetic 40 frames x 30 channels (10 RGB pixels)
    rng = np.random.default_rng(42)
    frames = rng.integers(0, 255, size=(40, 30), dtype=np.uint8)
    frames[5, 0:3] = [255, 10, 20]
    frames[5, 15:18] = [0, 240, 128]

    # 1. FSEQ v1 uncompressed
    raw_v1 = _build_fseq_v1_bytes(frames, step_time_ms=25)
    seq_v1 = FseqSequence.from_bytes("v1", "V1 Test", raw_v1)
    assert seq_v1.version == "1.0" and seq_v1.compression == "none"
    np.testing.assert_array_equal(seq_v1.frames, frames)

    # 2. FSEQ v2 uncompressed
    raw_v2_none = build_fseq_v2_bytes(frames, step_time_ms=25, compress="none")
    seq_v2_none = FseqSequence.from_bytes("v2n", "V2 None", raw_v2_none)
    assert seq_v2_none.version == "2.0" and seq_v2_none.compression == "none"
    np.testing.assert_array_equal(seq_v2_none.frames, frames)

    # 3. FSEQ v2 zlib multi-block compressed
    raw_v2_zlib = build_fseq_v2_bytes(frames, step_time_ms=25, compress="zlib", block_frames=12)
    seq_v2_zlib = FseqSequence.from_bytes("v2z", "V2 Zlib", raw_v2_zlib)
    assert seq_v2_zlib.version == "2.0" and seq_v2_zlib.compression == "zlib"
    np.testing.assert_array_equal(seq_v2_zlib.frames, frames)
    pix = seq_v2_zlib.sample_fixture_rgb(5, 0, 10)
    assert pix[0].tolist() == [255, 10, 20]
    assert pix[5].tolist() == [0, 240, 128]

    # 4. FSEQ v2 sparse ranges (only channels 15..29 stored)
    sparse_raw = _build_fseq_v2_sparse_bytes(frames[:, 15:30], [(15, 15)], step_time_ms=25)
    seq_sparse = FseqSequence.from_bytes("v2s", "V2 Sparse", sparse_raw)
    sparse_pix = seq_sparse.sample_fixture_rgb(5, 0, 10)
    assert sparse_pix[0].tolist() == [0, 0, 0]
    assert sparse_pix[5].tolist() == [0, 240, 128]

    # 5. FseqPlayer playback, seek, blend_mode="add", and blackout supremacy
    player = FseqPlayer()
    player.load_bytes("drop", "Drop Seq", raw_v2_zlib)
    player.configure(action="play", loop=True, blend_mode="add", opacity=1.0)
    player.step(0.126)  # 126 ms @ 25 ms/frame -> frame 5
    assert player.current_frame_index() == 5

    fxs = default_demo_fixtures()[:1]
    fxs[0].led_count = 10
    fxs[0].xlights_start_channel = 1
    base = {fxs[0].id: np.full((10, 3), 10, dtype=np.uint8)}

    blended = player.apply_to_frames(base, [], fxs, brightness=1.0, blackout=False)
    assert blended[fxs[0].id][0].tolist() == [255, 20, 30]  # 10 + [255, 10, 20] clamped

    blacked = player.apply_to_frames(base, [], fxs, brightness=1.0, blackout=True)
    assert blacked[fxs[0].id][0].tolist() == [10, 10, 10]  # 0 added when blackout active


def test_xlights_rest_api_and_bundle_fseq_roundtrip(tmp_path: Path) -> None:
    app = create_app(config_path=tmp_path / "rig.yaml", enable_osc=False, enable_show_control=False)
    with TestClient(app) as client:
        # 1. Import xLights XML via REST
        imp = client.post(
            "/api/xlights/import-layout",
            json={
                "rgbeffects_xml": SAMPLE_RGBEFFECTS,
                "networks_xml": SAMPLE_NETWORKS_MODERN,
                "replace_existing": True,
                "simulated": True,
            },
        )
        assert imp.status_code == 200
        assert imp.json()["imported"]["controllers"] == 4
        assert imp.json()["imported"]["fixtures"] == 6

        # 2. Export xLights XML via REST
        exp = client.get("/api/xlights/export-layout")
        assert exp.status_code == 200
        assert "<Networks" in exp.json()["networks_xml"]
        assert "<xrgb>" in exp.json()["rgbeffects_xml"]

        # 3. Upload zlib .fseq via REST & control player
        frames = np.full((20, 600), 120, dtype=np.uint8)
        fseq_bytes = build_fseq_v2_bytes(frames, step_time_ms=25, compress="zlib")
        up = client.post(
            "/api/xlights/sequences",
            json={
                "name": "Festival Intro",
                "data_b64": base64.b64encode(fseq_bytes).decode("ascii"),
                "auto_play": True,
            },
        )
        assert up.status_code == 200
        seq_id = up.json()["sequence"]["id"]
        assert up.json()["player"]["playing"] is True

        # 4. Export Show Bundle and verify .fseq is embedded
        bundle = client.get("/api/show/export?convert_sim_to_live=true").json()
        assert len(bundle["xlights_sequences"]) == 1
        assert bundle["xlights_sequences"][0]["id"] == seq_id

        # 5. Stop & delete sequence, then re-import bundle and confirm sequence restored!
        assert client.post("/api/xlights/player", json={"action": "stop"}).json()["player"]["playing"] is False
        assert client.delete(f"/api/xlights/sequences/{seq_id}").status_code == 200
        assert len(client.get("/api/xlights/sequences").json()["sequences"]) == 0

        reimp = client.post("/api/show/import", json={"bundle": bundle, "convert_sim_to_live": True})
        assert reimp.status_code == 200
        assert reimp.json()["imported"]["xlights_sequences"] == 1
        assert len(client.get("/api/xlights/sequences").json()["sequences"]) == 1


def test_mac_push_from_studio_and_xlights_folder_to_radxa(tmp_path: Path) -> None:
    """End-to-end test: Mac Studio -> Radxa Push AND Mac xLights Folder -> Radxa Push."""
    mac_app = create_app(config_path=tmp_path / "mac.yaml", enable_osc=False, enable_show_control=False)
    radxa_app = create_app(config_path=tmp_path / "radxa.yaml", enable_osc=False, enable_show_control=False)

    # Write a fake Mac xLights show directory on disk
    xl_dir = tmp_path / "xLightsShow"
    xl_dir.mkdir()
    (xl_dir / "xlights_networks.xml").write_text(SAMPLE_NETWORKS_MODERN, encoding="utf-8")
    (xl_dir / "xlights_rgbeffects.xml").write_text(SAMPLE_RGBEFFECTS, encoding="utf-8")
    fseq_bytes = build_fseq_v2_bytes(np.full((16, 450), 200, dtype=np.uint8), step_time_ms=25, compress="zlib")
    (xl_dir / "drop_hit.fseq").write_bytes(fseq_bytes)

    # 1. Push xLights folder directly from Mac -> Radxa with auto_play=True
    res_xl = asyncio.run(
        push_xlights_folder(
            xl_dir,
            "http://radxa-test.local:8080",
            include_all_fseq=True,
            simulated=False,
            auto_play=True,
            transport=httpx.ASGITransport(app=radxa_app),
        )
    )
    assert res_xl["layout"]["imported"]["fixtures"] == 6
    assert len(res_xl["sequences"]) == 1
    assert radxa_app.state.engine.xlights_player.playing is True
    # First 3 real controllers are live (Null stays simulated)
    assert radxa_app.state.engine.config.controllers[0].simulated is False

    # 2. Load a show + fseq into Mac Studio (simulated), then push Mac Studio -> Radxa (converted to live!)
    mac_app.state.engine.import_xlights_layout(
        SAMPLE_RGBEFFECTS,
        networks_xml=SAMPLE_NETWORKS_MODERN,
        replace_existing=True,
        simulated=True,
    )
    mac_app.state.engine.xlights_player.load_bytes("mac-seq", "Mac Seq", fseq_bytes)
    assert mac_app.state.engine.config.controllers[0].simulated is True

    res_studio = asyncio.run(
        push_from_studio(
            "http://127.0.0.1:8080",
            "http://radxa-test.local:8080",
            convert_sim_to_live=True,
            studio_transport=httpx.ASGITransport(app=mac_app),
            target_transport=httpx.ASGITransport(app=radxa_app),
        )
    )
    assert res_studio["imported"]["fixtures"] == 6
    assert res_studio["imported"]["xlights_sequences"] == 1
    assert radxa_app.state.engine.config.controllers[0].simulated is False
