"""Tests for Distributed Display Protocol (DDP) v1 packet framing and UDP transmission."""

from __future__ import annotations

import socket
import struct

import numpy as np

from prism_vj.ddp import (
    DDP_FLAGS1_PUSH,
    DDP_FLAGS1_VER1,
    DDP_HEADER_FORMAT,
    DDP_MAX_BYTES_PER_PACKET,
    DDP_TYPE_RGB24,
    DDPSender,
    build_ddp_packets,
)


def test_single_packet_ddp_header_and_push_flag() -> None:
    rgb = bytes([255, 128, 0] * 10)  # 30 bytes = 10 pixels
    packets = build_ddp_packets(rgb, destination_id=1, sequence=7)
    assert len(packets) == 1

    pkt = packets[0]
    flags1, seq, dtype, dest, offset, length = struct.unpack(DDP_HEADER_FORMAT, pkt[:10])
    assert flags1 == (DDP_FLAGS1_VER1 | DDP_FLAGS1_PUSH)
    assert seq == 7
    assert dtype == DDP_TYPE_RGB24
    assert dest == 1
    assert offset == 0
    assert length == 30
    assert pkt[10:] == rgb


def test_multi_packet_ddp_splitting_at_480_pixels() -> None:
    # 600 pixels = 1800 bytes -> 2 packets (1440 bytes + 360 bytes)
    rgb = bytes([i % 256 for i in range(600 * 3)])
    packets = build_ddp_packets(rgb, destination_id=2, sequence=3)
    assert len(packets) == 2

    f0, s0, t0, d0, off0, len0 = struct.unpack(DDP_HEADER_FORMAT, packets[0][:10])
    assert f0 == DDP_FLAGS1_VER1  # No PUSH on intermediate packet
    assert s0 == 3
    assert t0 == DDP_TYPE_RGB24
    assert d0 == 2
    assert off0 == 0
    assert len0 == DDP_MAX_BYTES_PER_PACKET
    assert len(packets[0]) == 10 + DDP_MAX_BYTES_PER_PACKET

    f1, s1, t1, d1, off1, len1 = struct.unpack(DDP_HEADER_FORMAT, packets[1][:10])
    assert f1 == (DDP_FLAGS1_VER1 | DDP_FLAGS1_PUSH)  # PUSH on final packet
    assert s1 == 3
    assert off1 == DDP_MAX_BYTES_PER_PACKET
    assert len1 == 360
    assert packets[0][10:] + packets[1][10:] == rgb


def test_ddp_sender_loopback_udp_delivery_and_reverse() -> None:
    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind(("127.0.0.1", 0))
    recv_sock.settimeout(1.0)
    port = recv_sock.getsockname()[1]

    sender = DDPSender()
    try:
        pixels = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
        sent = sender.send_frame("test-strip", "127.0.0.1", pixels, port=port, reverse=True)
        assert sent == 1

        data, _ = recv_sock.recvfrom(2048)
        flags1, seq, dtype, dest, offset, length = struct.unpack(DDP_HEADER_FORMAT, data[:10])
        assert flags1 == (DDP_FLAGS1_VER1 | DDP_FLAGS1_PUSH)
        assert seq == 1
        assert dtype == DDP_TYPE_RGB24
        assert offset == 0
        assert length == 9
        # Reversed pixel order: Blue, Green, Red
        assert data[10:] == bytes([0, 0, 255, 0, 255, 0, 255, 0, 0])

        stats = sender.get_stats("test-strip")
        assert stats["frames_sent"] == 1
        assert stats["packets_sent"] == 1
        assert stats["errors"] == 0
    finally:
        sender.close()
        recv_sock.close()
