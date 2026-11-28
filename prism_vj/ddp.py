"""Distributed Display Protocol (DDP) v1 UDP sender for WLED IP streaming.

Implements the 3waylabs DDP v1 binary format over UDP port 4048, matching WLED 0.14–0.16
and LedFx 2.x conventions:
- 10-byte big-endian header: >BBBBIH
- flags1: 0x40 (version 1), OR'd with 0x01 (PUSH) on the final packet of each frame
- data_type: 0x0B (8-bit RGB888)
- destination_id: 1 (default WLED output)
- Maximum 480 RGB pixels (1,440 bytes) per UDP packet to stay within standard 1500-byte MTU.
"""

from __future__ import annotations

import logging
import socket
import struct
import time
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

DDP_DEFAULT_PORT = 4048
DDP_HEADER_FORMAT = ">BBBBIH"
DDP_FLAGS1_VER1 = 0x40
DDP_FLAGS1_PUSH = 0x01
DDP_TYPE_RGB24 = 0x0B  # 8-bit RGB (3 bytes/pixel)
DDP_MAX_PIXELS_PER_PACKET = 480
DDP_MAX_BYTES_PER_PACKET = DDP_MAX_PIXELS_PER_PACKET * 3  # 1440 bytes


def build_ddp_packets(
    rgb_bytes: bytes | bytearray | memoryview,
    *,
    destination_id: int = 1,
    sequence: int = 1,
    max_chunk_bytes: int = DDP_MAX_BYTES_PER_PACKET,
) -> list[bytes]:
    """Encode an RGB888 frame into one or more 10-byte-headed DDP v1 packets.

    Parameters
    ----------
    rgb_bytes:
        Raw RGB bytes (length must be a multiple of 3).
    destination_id:
        DDP output destination ID (1 for standard WLED receivers).
    sequence:
        4-bit sequence counter (0 disables sequence checking; 1..15 enables ordering).
    max_chunk_bytes:
        Maximum RGB payload bytes per packet (default 1440 = 480 pixels).
    """
    if max_chunk_bytes <= 0 or max_chunk_bytes % 3 != 0:
        raise ValueError("max_chunk_bytes must be a positive multiple of 3")

    mv = memoryview(rgb_bytes)
    total_bytes = len(mv)
    if total_bytes == 0:
        return []

    seq = sequence & 0x0F
    dest = destination_id & 0xFF
    packets: list[bytes] = []

    offset = 0
    while offset < total_bytes:
        chunk_end = min(offset + max_chunk_bytes, total_bytes)
        chunk_len = chunk_end - offset
        is_last = chunk_end >= total_bytes
        flags1 = DDP_FLAGS1_VER1 | (DDP_FLAGS1_PUSH if is_last else 0)
        header = struct.pack(
            DDP_HEADER_FORMAT,
            flags1,
            seq,
            DDP_TYPE_RGB24,
            dest,
            offset,
            chunk_len,
        )
        packets.append(header + bytes(mv[offset:chunk_end]))
        offset = chunk_end

    return packets


@dataclass
class FixtureStreamStats:
    """Rolling transmission telemetry for one DDP fixture."""

    frames_sent: int = 0
    packets_sent: int = 0
    errors: int = 0
    last_error: str | None = None
    last_sent_at: float = 0.0
    fps: float = 0.0
    _window_frames: int = 0
    _window_start: float = 0.0

    def record_frame(self, packet_count: int, now: float) -> None:
        self.frames_sent += 1
        self.packets_sent += packet_count
        self.last_sent_at = now
        if self._window_start == 0.0:
            self._window_start = now
        self._window_frames += 1
        elapsed = now - self._window_start
        if elapsed >= 1.0:
            self.fps = round(self._window_frames / elapsed, 1)
            self._window_frames = 0
            self._window_start = now

    def record_error(self, message: str) -> None:
        self.errors += 1
        self.last_error = message

    def to_dict(self) -> dict[str, object]:
        return {
            "frames_sent": self.frames_sent,
            "packets_sent": self.packets_sent,
            "errors": self.errors,
            "last_error": self.last_error,
            "fps": self.fps,
        }


class DDPSender:
    """High-throughput non-blocking UDP DDP broadcaster for multiple WLED nodes."""

    def __init__(self) -> None:
        self._sock: socket.socket | None = None
        self._sequences: dict[str, int] = {}
        self._stats: dict[str, FixtureStreamStats] = {}
        self._open_socket()

    def _open_socket(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262_144)
        except OSError:
            pass
        self._sock = sock

    def _next_sequence(self, key: str) -> int:
        seq = self._sequences.get(key, 0) + 1
        if seq > 15:
            seq = 1
        self._sequences[key] = seq
        return seq

    def send_frame(
        self,
        fixture_id: str,
        host: str,
        pixels: np.ndarray,
        *,
        port: int = DDP_DEFAULT_PORT,
        destination_id: int = 1,
        reverse: bool = False,
    ) -> int:
        """Send an `(N, 3)` uint8 RGB numpy array to a WLED node via DDP.

        Returns the number of UDP packets successfully transmitted.
        """
        if self._sock is None:
            self._open_socket()

        stats = self._stats.setdefault(fixture_id, FixtureStreamStats())
        if pixels.size == 0:
            return 0

        arr = pixels[::-1] if reverse else pixels
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        raw = np.ascontiguousarray(arr).tobytes()

        seq = self._next_sequence(fixture_id)
        packets = build_ddp_packets(raw, destination_id=destination_id, sequence=seq)

        sent = 0
        target = (host, port)
        for pkt in packets:
            try:
                assert self._sock is not None
                self._sock.sendto(pkt, target)
                sent += 1
            except (BlockingIOError, OSError) as exc:
                stats.record_error(str(exc))
                break

        if sent == len(packets):
            stats.record_frame(sent, time.monotonic())
        return sent

    def send_blackout(
        self,
        fixture_id: str,
        host: str,
        led_count: int,
        *,
        port: int = DDP_DEFAULT_PORT,
        destination_id: int = 1,
    ) -> int:
        """Transmit an all-black frame immediately to a WLED node."""
        zeros = np.zeros((max(1, led_count), 3), dtype=np.uint8)
        return self.send_frame(
            fixture_id,
            host,
            zeros,
            port=port,
            destination_id=destination_id,
        )

    def get_stats(self, fixture_id: str) -> dict[str, object]:
        stats = self._stats.get(fixture_id)
        return stats.to_dict() if stats else FixtureStreamStats().to_dict()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
