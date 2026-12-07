"""Distributed Display Protocol (DDP) v1 UDP sender for WLED / QuinLED IP streaming.

Implements the 3waylabs DDP v1 binary format over UDP port 4048, matching WLED 0.14–0.16,
QuinLED controllers (Dig2Go, Dig-Next-2, Dig-Quad, Dig-Octa), and LedFx 2.x conventions:
- 10-byte big-endian header: >BBBBIH
- flags1: 0x40 (version 1), OR'd with 0x01 (PUSH) on the final packet of each frame
- data_type: 0x0B (8-bit RGB888) or 0x1B (8-bit RGBW32)
- destination_id: 1 (default WLED output)
- Maximum 1,440 payload bytes per UDP packet (480 RGB or 360 RGBW pixels) within 1500-byte MTU.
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
DDP_TYPE_RGBW32 = 0x1B  # 8-bit RGBW (4 bytes/pixel, WLED 0.14+ supported)
DDP_MAX_PIXELS_PER_PACKET = 480
DDP_MAX_BYTES_PER_PACKET = DDP_MAX_PIXELS_PER_PACKET * 3  # 1440 bytes (divisible by both 3 and 4!)


def build_ddp_packets(
    pixel_bytes: bytes | bytearray | memoryview,
    *,
    destination_id: int = 1,
    sequence: int = 1,
    max_chunk_bytes: int = DDP_MAX_BYTES_PER_PACKET,
    data_type: int = DDP_TYPE_RGB24,
    start_offset: int = 0,
    bytes_per_pixel: int = 3,
) -> list[bytes]:
    """Encode a pixel buffer into one or more 10-byte-headed DDP v1 packets.

    Parameters
    ----------
    pixel_bytes:
        Raw RGB or RGBW bytes (length must be a multiple of ``bytes_per_pixel``).
    destination_id:
        DDP output destination ID (1 for standard WLED receivers).
    sequence:
        4-bit sequence counter (0 disables sequence checking; 1..15 enables ordering).
    max_chunk_bytes:
        Maximum payload bytes per packet (default 1440 = 480 RGB or 360 RGBW pixels).
    data_type:
        DDP data type byte (``0x0B`` for RGB888, ``0x1B`` for RGBW32).
    start_offset:
        Starting byte offset into the remote WLED buffer (enables partial/offset writes).
    bytes_per_pixel:
        3 for RGB/GRB/BGR or 4 for RGBW/GRBW.
    """
    bpp = max(1, int(bytes_per_pixel))
    if max_chunk_bytes <= 0 or max_chunk_bytes % bpp != 0:
        raise ValueError(f"max_chunk_bytes must be a positive multiple of {bpp}")

    mv = memoryview(pixel_bytes)
    total_bytes = len(mv)
    if total_bytes == 0:
        return []

    seq = sequence & 0x0F
    dest = destination_id & 0xFF
    dtype = data_type & 0xFF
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
            dtype,
            dest,
            start_offset + offset,
            chunk_len,
        )
        packets.append(header + bytes(mv[offset:chunk_end]))
        offset = chunk_end

    return packets


@dataclass
class FixtureStreamStats:
    """Rolling transmission telemetry for one DDP/eDMX stream target."""

    frames_sent: int = 0
    frames_skipped: int = 0
    packets_sent: int = 0
    bytes_sent: int = 0
    errors: int = 0
    last_error: str | None = None
    last_sent_at: float = 0.0
    fps: float = 0.0
    protocol: str = "ddp"
    _window_frames: int = 0
    _window_start: float = 0.0

    def record_frame(self, packet_count: int, byte_count: int, now: float) -> None:
        self.frames_sent += 1
        self.packets_sent += packet_count
        self.bytes_sent += byte_count
        self.last_sent_at = now
        if self._window_start == 0.0:
            self._window_start = now
        self._window_frames += 1
        elapsed = now - self._window_start
        if elapsed >= 1.0:
            self.fps = round(self._window_frames / elapsed, 1)
            self._window_frames = 0
            self._window_start = now

    def record_skip(self) -> None:
        self.frames_skipped += 1

    def record_error(self, message: str) -> None:
        self.errors += 1
        self.last_error = message

    def to_dict(self) -> dict[str, object]:
        return {
            "frames_sent": self.frames_sent,
            "frames_skipped": self.frames_skipped,
            "packets_sent": self.packets_sent,
            "bytes_sent": self.bytes_sent,
            "errors": self.errors,
            "last_error": self.last_error,
            "fps": self.fps,
            "protocol": self.protocol,
        }


class UdpSenderBase:
    """Shared non-blocking UDP socket lifecycle & per-target stream statistics."""

    protocol_name: str = "udp"
    enable_broadcast: bool = False
    multicast_ttl: int | None = None

    def __init__(self) -> None:
        self._sock: socket.socket | None = None
        self._stats: dict[str, FixtureStreamStats] = {}
        self._open_socket()

    def _open_socket(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262_144)
            if self.enable_broadcast:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            if self.multicast_ttl is not None:
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, self.multicast_ttl)
        except OSError:
            pass
        self._sock = sock

    def get_stats(self, target_id: str) -> dict[str, object]:
        stats = self._stats.get(target_id)
        return stats.to_dict() if stats else FixtureStreamStats(protocol=self.protocol_name).to_dict()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class DDPSender(UdpSenderBase):
    """High-throughput non-blocking UDP DDP broadcaster for multiple WLED / QuinLED nodes."""

    protocol_name = "ddp"

    def __init__(self) -> None:
        self._sequences: dict[str, int] = {}
        super().__init__()

    def _next_sequence(self, key: str) -> int:
        seq = self._sequences.get(key, 0) + 1
        if seq > 15:
            seq = 1
        self._sequences[key] = seq
        return seq

    def send_raw(
        self,
        target_id: str,
        host: str,
        raw_bytes: bytes,
        *,
        port: int = DDP_DEFAULT_PORT,
        destination_id: int = 1,
        data_type: int = DDP_TYPE_RGB24,
        bytes_per_pixel: int = 3,
        start_offset: int = 0,
    ) -> int:
        """Send pre-encoded RGB or RGBW bytes via DDP v1."""
        if self._sock is None:
            self._open_socket()

        stats = self._stats.setdefault(target_id, FixtureStreamStats(protocol="ddp"))
        if not raw_bytes:
            return 0

        seq = self._next_sequence(target_id)
        packets = build_ddp_packets(
            raw_bytes,
            destination_id=destination_id,
            sequence=seq,
            data_type=data_type,
            start_offset=start_offset,
            bytes_per_pixel=bytes_per_pixel,
        )

        sent = 0
        total_bytes = 0
        target = (host, port)
        for pkt in packets:
            try:
                assert self._sock is not None
                self._sock.sendto(pkt, target)
                sent += 1
                total_bytes += len(pkt)
            except (BlockingIOError, OSError) as exc:
                stats.record_error(str(exc))
                break

        if sent == len(packets):
            stats.record_frame(sent, total_bytes, time.monotonic())
        return sent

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
        """Send an `(N, 3)` uint8 RGB numpy array to a WLED node via DDP."""
        if pixels.size == 0:
            return 0

        arr = pixels[::-1] if reverse else pixels
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        raw = np.ascontiguousarray(arr).tobytes()
        return self.send_raw(
            fixture_id,
            host,
            raw,
            port=port,
            destination_id=destination_id,
            data_type=DDP_TYPE_RGB24,
            bytes_per_pixel=3,
        )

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
