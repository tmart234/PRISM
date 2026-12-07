"""Tests for Phase-1/3 ELM protocols (DDP RGBW, sACN E1.31, Art-Net 4), OutputRouter compositing,
2D/3D spatial mapping (polyline, serpentine matrix), PixelLocator, and Gray-Code Camera Auto-Mapper.
"""

from __future__ import annotations

import socket
import struct

import numpy as np

from prism_vj.config import ControllerConfig, FixtureConfig
from prism_vj.ddp import DDP_HEADER_FORMAT, DDP_TYPE_RGBW32, build_ddp_packets
from prism_vj.mapping import GrayCodeMapper, PixelLocator, build_fixture_geometry
from prism_vj.protocols import (
    OutputRouter,
    build_artnet_dmx_packet,
    build_artnet_sync_packet,
    build_sacn_packet,
    build_sacn_sync_packet,
    encode_pixels,
    sacn_multicast_address,
    split_pixel_bytes_into_universes,
)


def test_rgbw_white_extraction_and_color_calibration() -> None:
    rgb = np.array([[255, 255, 255], [200, 100, 50], [0, 255, 0]], dtype=np.uint8)
    rgbw = encode_pixels(rgb, pixel_format="rgbw")
    assert len(rgbw) == 12
    # Pure white -> (0, 0, 0, 255)
    assert list(rgbw[0:4]) == [0, 0, 0, 255]
    # Mixed orange -> W=50, R=150, G=50, B=0
    assert list(rgbw[4:8]) == [150, 50, 0, 50]
    # Pure green -> (0, 255, 0, 0)
    assert list(rgbw[8:12]) == [0, 255, 0, 0]

    # GRB channel swap + color balance
    grb = encode_pixels(np.array([[200, 100, 50]], dtype=np.uint8), pixel_format="grb", color_balance=(0.5, 1.0, 1.0))
    assert list(grb) == [100, 100, 50]


def test_ddp_rgbw_offset_packets() -> None:
    rgbw = bytes([10, 20, 30, 40] * 10)  # 40 bytes
    pkts = build_ddp_packets(rgbw, data_type=DDP_TYPE_RGBW32, bytes_per_pixel=4, start_offset=120)
    assert len(pkts) == 1
    flags1, seq, dtype, dest, offset, length = struct.unpack(DDP_HEADER_FORMAT, pkts[0][:10])
    assert dtype == DDP_TYPE_RGBW32
    assert offset == 120
    assert length == 40
    assert pkts[0][10:] == rgbw


def test_sacn_and_artnet_packet_formats() -> None:
    assert sacn_multicast_address(1) == "239.255.0.1"
    assert sacn_multicast_address(258) == "239.255.1.2"

    cid = b"\x01" * 16
    sacn_pkt = build_sacn_packet(bytes([255, 0, 128]), universe=5, sequence=9, cid=cid, priority=120)
    assert sacn_pkt[4:16] == b"ASC-E1.17\x00\x00\x00"
    assert struct.unpack("!H", sacn_pkt[113:115])[0] == 5
    assert sacn_pkt[111] == 9
    assert sacn_pkt[125] == 0x00  # DMX start code
    assert sacn_pkt[126:129] == bytes([255, 0, 128])

    sync_pkt = build_sacn_sync_packet(sync_universe=10, sequence=2, cid=cid)
    assert sync_pkt[4:16] == b"ASC-E1.17\x00\x00\x00"
    assert len(sync_pkt) == 49

    art_pkt = build_artnet_dmx_packet(bytes([10, 20, 30]), universe=3, sequence=4)
    assert art_pkt[:8] == b"Art-Net\x00"
    assert struct.unpack("<H", art_pkt[8:10])[0] == 0x5000
    assert art_pkt[18:22] == bytes([10, 20, 30, 0])  # Even padded length

    art_sync = build_artnet_sync_packet()
    assert art_sync[:8] == b"Art-Net\x00"
    assert struct.unpack("<H", art_sync[8:10])[0] == 0x5200

    # 200 RGB pixels (600 bytes) splits cleanly into 170 px (510 B) + 30 px (90 B)
    chunks = split_pixel_bytes_into_universes(bytes(600), bytes_per_pixel=3)
    assert [len(c) for c in chunks] == [510, 90]


def test_output_router_multi_fixture_quinled_compositing_and_dedup() -> None:
    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind(("127.0.0.1", 0))
    recv_sock.settimeout(1.0)
    port = recv_sock.getsockname()[1]

    ctrl = ControllerConfig(
        id="ctrl-dignext2",
        name="Dig-Next-2",
        host="127.0.0.1",
        port=port,
        protocol="ddp",
        hardware="dig-next-2",
        led_count=6,
        suppress_duplicates=True,
        simulated=False,
    )
    fx1 = FixtureConfig(id="wing-l", name="L", controller_id="ctrl-dignext2", start_pixel=0, led_count=3, simulated=False)
    fx2 = FixtureConfig(id="wing-r", name="R", controller_id="ctrl-dignext2", start_pixel=3, led_count=3, reverse=True, simulated=False)

    frames = {
        "wing-l": np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8),
        "wing-r": np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8),
    }

    router = OutputRouter()
    try:
        # 1. First send transmits 1 unified DDP packet containing BOTH wings
        pkts1 = router.send_rig_frame([ctrl], [fx1, fx2], frames, now=100.0)
        assert pkts1 == 1
        data, _ = recv_sock.recvfrom(2048)
        payload = data[10:]
        assert len(payload) == 18
        # wing-l forward + wing-r reversed
        assert list(payload[:9]) == [255, 0, 0, 0, 255, 0, 0, 0, 255]
        assert list(payload[9:18]) == [70, 80, 90, 40, 50, 60, 10, 20, 30]

        # 2. Immediate identical frame is suppressed (saves Wi-Fi airtime!)
        pkts2 = router.send_rig_frame([ctrl], [fx1, fx2], frames, now=100.1)
        assert pkts2 == 0
        assert router.get_stats("ctrl-dignext2", "ddp")["frames_skipped"] == 1

        # 3. After keepalive interval (1.0s), identical frame is retransmitted cleanly
        pkts3 = router.send_rig_frame([ctrl], [fx1, fx2], frames, now=101.2)
        assert pkts3 == 1
    finally:
        router.close()
        recv_sock.close()


def test_2d_3d_mapping_serpentine_matrix_and_polyline() -> None:
    mat_fx = FixtureConfig(
        id="panel-4x2",
        name="Panel",
        led_count=8,
        shape="matrix",
        matrix_width=4,
        matrix_height=2,
        serpentine=True,
        x=0.0,
        y=0.0,
        z=0.5,
        length=1.0,
    )
    geom = build_fixture_geometry(mat_fx, 0)
    assert geom.led_count == 8
    # Row 0 goes left->right, Row 1 snakes right->left
    assert geom.x[0] < geom.x[3]
    assert geom.x[4] > geom.x[7]
    assert np.allclose(geom.z, 0.5)

    poly_fx = FixtureConfig(
        id="truss-v",
        name="V Truss",
        led_count=11,
        shape="polyline",
        points=[[-1.0, 0.0, 0.0], [0.0, 1.0, 0.5], [1.0, 0.0, 0.0]],
    )
    pgeom = build_fixture_geometry(poly_fx, 1)
    assert abs(float(pgeom.x[5])) < 1e-4
    assert abs(float(pgeom.y[5]) - 1.0) < 1e-4
    assert abs(float(pgeom.z[5]) - 0.5) < 1e-4


def test_pixel_locator_and_graycode_camera_auto_mapper() -> None:
    locator = PixelLocator()
    locator.configure(active=True, fixture_id="f1", mode="pixel", pixel_index=5)
    frames = {"f1": np.zeros((16, 3), dtype=np.uint8), "f2": np.full((16, 3), 200, dtype=np.uint8)}
    out = locator.apply(frames, 0.016)
    assert list(out["f1"][5]) == [255, 255, 255]
    assert list(out["f1"][0]) == [0, 255, 64]  # Start marker green
    assert int(np.max(out["f2"])) < 40  # Non-selected dimmed

    # Simulate an 8-LED irregular curve captured via camera Gray-code structured light
    true_pts = [(round(-0.7 + i * 0.2, 3), round(np.sin(i * 0.5) * 0.5, 3)) for i in range(8)]
    mapper = GrayCodeMapper()
    sess = mapper.start("curve-8", 8)
    assert sess.bit_count == 3
    assert sess.total_steps == 8  # dark + bright + 6 bit planes

    for step in range(sess.total_steps):
        pattern = sess.frame_for_step(step)
        # Simulate camera seeing all lit LEDs except LED #4 (occluded — must be interpolated!)
        blobs = []
        for idx, (x, y) in enumerate(true_pts):
            if idx == 4:
                continue
            if int(pattern[idx, 0]) > 128:
                blobs.append([x, y, 1.0])
        mapper.record_blobs(step, blobs)

    decoded = mapper.decode(match_radius=0.04)
    assert len(decoded) == 8
    for idx in (0, 1, 2, 3, 5, 6, 7):
        assert abs(decoded[idx][0] - true_pts[idx][0]) < 1e-3
        assert abs(decoded[idx][1] - true_pts[idx][1]) < 1e-3
    # Occluded LED #4 smoothly interpolated between #3 and #5
    assert true_pts[3][0] < decoded[4][0] < true_pts[5][0]
