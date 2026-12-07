"""Pro multi-protocol LED output engine: DDP, sACN (E1.31), Art-Net 4, RGBW extraction,
per-controller color calibration, multi-output QuinLED buffer compositing, and duplicate suppression.
"""

from __future__ import annotations

import hashlib
import logging
import socket
import struct
import time
import uuid
from typing import Iterable

import numpy as np

from .config import ControllerConfig, FixtureConfig, PixelFormat, ProtocolKind
from .ddp import DDP_DEFAULT_PORT, DDP_TYPE_RGB24, DDP_TYPE_RGBW32, DDPSender, FixtureStreamStats

logger = logging.getLogger(__name__)

SACN_DEFAULT_PORT = 5568
ARTNET_DEFAULT_PORT = 6454

# ANSI E1.31 (sACN) constants
_ACN_PID = b"ASC-E1.17\x00\x00\x00"
_VECTOR_ROOT_E131_DATA = 0x00000004
_VECTOR_ROOT_E131_EXTENDED = 0x00000008
_VECTOR_E131_DATA_PACKET = 0x00000002
_VECTOR_E131_EXTENDED_SYNCHRONIZATION = 0x00000001
_VECTOR_DMP_SET_PROPERTY = 0x02

# Art-Net 4 constants
_ARTNET_HEADER = b"Art-Net\x00"
_ARTNET_OP_DMX = 0x5000
_ARTNET_OP_SYNC = 0x5200
_ARTNET_PROT_VER = 14


def pixel_format_bpp(pixel_format: PixelFormat) -> int:
    return 4 if pixel_format in ("rgbw", "grbw") else 3


def encode_pixels(
    rgb: np.ndarray,
    *,
    pixel_format: PixelFormat = "rgb",
    color_balance: Iterable[float] = (1.0, 1.0, 1.0),
    white_temp: float = 0.0,
) -> bytes:
    """Convert an `(N, 3)` uint8/float RGB array into calibrated wire bytes for RGB/GRB/BGR/RGBW/GRBW.

    For RGBW/GRBW (e.g. SK6812 strips on QuinLED Dig-Next-2 / Dig-Octa), performs clean
    achromatic white-channel extraction (`W = min(R, G, B)`) with optional warm/cool compensation
    so whites are bright and saturated colors stay pure.
    """
    if rgb.size == 0:
        return b""

    bal = list(color_balance)
    if len(bal) < 3:
        bal = [1.0, 1.0, 1.0]
    has_cal = not (abs(bal[0] - 1.0) < 1e-4 and abs(bal[1] - 1.0) < 1e-4 and abs(bal[2] - 1.0) < 1e-4)

    if has_cal or rgb.dtype != np.uint8:
        arr_f = rgb.astype(np.float32, copy=False)
        if has_cal:
            scale = np.array([bal[0], bal[1], bal[2]], dtype=np.float32)
            arr_f = arr_f * scale[None, :]
        arr = np.clip(arr_f + 0.5, 0.0, 255.0).astype(np.uint8)
    else:
        arr = rgb

    if pixel_format == "rgb":
        return np.ascontiguousarray(arr).tobytes()
    if pixel_format == "grb":
        return np.ascontiguousarray(arr[:, [1, 0, 2]]).tobytes()
    if pixel_format == "bgr":
        return np.ascontiguousarray(arr[:, [2, 1, 0]]).tobytes()

    # RGBW / GRBW perceptual white extraction
    r = arr[:, 0].astype(np.int16)
    g = arr[:, 1].astype(np.int16)
    b = arr[:, 2].astype(np.int16)
    w = np.minimum(np.minimum(r, g), b)
    if abs(white_temp) > 1e-3:
        # Positive white_temp leans slightly warmer (keep more red/green); negative leans cooler
        w_scale = float(np.clip(1.0 - 0.18 * abs(white_temp), 0.7, 1.0))
        w = (w * w_scale).astype(np.int16)
    r_out = np.clip(r - w, 0, 255).astype(np.uint8)
    g_out = np.clip(g - w, 0, 255).astype(np.uint8)
    b_out = np.clip(b - w, 0, 255).astype(np.uint8)
    w_out = np.clip(w, 0, 255).astype(np.uint8)

    out = np.empty((arr.shape[0], 4), dtype=np.uint8)
    if pixel_format == "grbw":
        out[:, 0] = g_out
        out[:, 1] = r_out
        out[:, 2] = b_out
        out[:, 3] = w_out
    else:
        out[:, 0] = r_out
        out[:, 1] = g_out
        out[:, 2] = b_out
        out[:, 3] = w_out
    return out.tobytes()


def sacn_multicast_address(universe: int) -> str:
    """Compute ANSI E1.31 multicast IPv4 address `239.255.<hi>.<lo>` for a 16-bit universe."""
    u = max(1, min(63999, int(universe)))
    return f"239.255.{(u >> 8) & 0xFF}.{u & 0xFF}"


def build_sacn_packet(
    dmx_slots: bytes,
    *,
    universe: int,
    sequence: int,
    cid: bytes,
    source_name: str = "PRISM VJ",
    priority: int = 100,
    sync_universe: int = 0,
) -> bytes:
    """Build a compliant ANSI E1.31 (sACN) DMX Data Packet (max 512 channel slots)."""
    slots = dmx_slots[:512]
    slot_count = len(slots)
    prop_count = 1 + slot_count  # Start code (0x00) + DMX slots

    # DMP Layer
    dmp_len = 10 + prop_count
    dmp_flags_len = 0x7000 | dmp_len
    dmp = (
        struct.pack(
            "!HBBHHH",
            dmp_flags_len,
            _VECTOR_DMP_SET_PROPERTY,
            0xA1,  # Address Type & Data Type
            0x0000,  # First Property Address
            0x0001,  # Address Increment
            prop_count,
        )
        + b"\x00"  # DMX start code
        + slots
    )

    # Framing Layer
    src_bytes = source_name.encode("utf-8")[:64].ljust(64, b"\x00")
    framing_len = 77 + len(dmp)
    framing_flags_len = 0x7000 | framing_len
    framing = (
        struct.pack(
            "!HI64sBHBBH",
            framing_flags_len,
            _VECTOR_E131_DATA_PACKET,
            src_bytes,
            max(0, min(200, int(priority))),
            sync_universe & 0xFFFF,
            sequence & 0xFF,
            0x00,  # Options
            max(1, min(63999, int(universe))),
        )
        + dmp
    )

    # Root Layer
    root_len = 22 + len(framing)
    root_flags_len = 0x7000 | root_len
    root = (
        struct.pack(
            "!HH12sHI16s",
            0x0010,  # Preamble Size
            0x0000,  # Post-amble Size
            _ACN_PID,
            root_flags_len,
            _VECTOR_ROOT_E131_DATA,
            cid[:16].ljust(16, b"\x00"),
        )
        + framing
    )
    return root


def build_sacn_sync_packet(*, sync_universe: int, sequence: int, cid: bytes) -> bytes:
    """Build an ANSI E1.31 Universe Synchronization Packet so all universes latch simultaneously."""
    framing_len = 11
    framing = struct.pack(
        "!HIBHH",
        0x7000 | framing_len,
        _VECTOR_E131_EXTENDED_SYNCHRONIZATION,
        sequence & 0xFF,
        sync_universe & 0xFFFF,
        0x0000,
    )
    root_len = 22 + len(framing)
    root = struct.pack(
        "!HH12sHI16s",
        0x0010,
        0x0000,
        _ACN_PID,
        0x7000 | root_len,
        _VECTOR_ROOT_E131_EXTENDED,
        cid[:16].ljust(16, b"\x00"),
    )
    return root + framing


def build_artnet_dmx_packet(
    dmx_slots: bytes,
    *,
    universe: int,
    sequence: int = 0,
    physical: int = 0,
) -> bytes:
    """Build a compliant Art-Net 4 ArtDmx (`OpOutput 0x5000`) packet."""
    slots = dmx_slots[:512]
    # Art-Net requires an even payload length >= 2
    if len(slots) < 2:
        slots = slots.ljust(2, b"\x00")
    elif len(slots) % 2 == 1:
        slots = slots + b"\x00"

    port_addr = max(0, min(32767, int(universe)))
    sub_uni = port_addr & 0xFF
    net = (port_addr >> 8) & 0x7F
    header = (
        _ARTNET_HEADER
        + struct.pack("<H", _ARTNET_OP_DMX)
        + struct.pack(">HBBBBH", _ARTNET_PROT_VER, sequence & 0xFF, physical & 0xFF, sub_uni, net, len(slots))
    )
    return header + slots


def build_artnet_sync_packet() -> bytes:
    """Build an Art-Net 4 ArtSync (`OpSync 0x5200`) packet to lock multi-universe output."""
    return _ARTNET_HEADER + struct.pack("<H", _ARTNET_OP_SYNC) + struct.pack(">HBB", _ARTNET_PROT_VER, 0, 0)


def split_pixel_bytes_into_universes(pixel_bytes: bytes, *, bytes_per_pixel: int = 3) -> list[bytes]:
    """Slice raw RGB/RGBW bytes cleanly on pixel boundaries within 512-byte DMX universes."""
    bpp = max(1, int(bytes_per_pixel))
    max_slots = (512 // bpp) * bpp  # 510 bytes for RGB (170 px), 512 bytes for RGBW (128 px)
    return [pixel_bytes[i : i + max_slots] for i in range(0, len(pixel_bytes), max_slots)]


class SacnSender:
    """Non-blocking ANSI E1.31 (sACN) UDP sender supporting unicast, multicast, and E1.31 Sync."""

    def __init__(self, source_name: str = "PRISM VJ") -> None:
        self.source_name = source_name
        self._cid = uuid.uuid4().bytes
        self._sock: socket.socket | None = None
        self._sequences: dict[int, int] = {}
        self._stats: dict[str, FixtureStreamStats] = {}
        self._open_socket()

    def _open_socket(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262_144)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        except OSError:
            pass
        self._sock = sock

    def _next_seq(self, universe: int) -> int:
        seq = (self._sequences.get(universe, 0) + 1) & 0xFF
        self._sequences[universe] = seq
        return seq

    def send_raw(
        self,
        target_id: str,
        host: str,
        raw_bytes: bytes,
        *,
        port: int = SACN_DEFAULT_PORT,
        start_universe: int = 1,
        bytes_per_pixel: int = 3,
        priority: int = 100,
        multicast: bool = False,
        sync_universe: int = 0,
    ) -> int:
        if self._sock is None:
            self._open_socket()
        stats = self._stats.setdefault(target_id, FixtureStreamStats(protocol="sacn"))
        if not raw_bytes:
            return 0

        chunks = split_pixel_bytes_into_universes(raw_bytes, bytes_per_pixel=bytes_per_pixel)
        sent = 0
        total_bytes = 0
        for idx, chunk in enumerate(chunks):
            uni = max(1, start_universe + idx)
            pkt = build_sacn_packet(
                chunk,
                universe=uni,
                sequence=self._next_seq(uni),
                cid=self._cid,
                source_name=self.source_name,
                priority=priority,
                sync_universe=sync_universe,
            )
            dest_ip = sacn_multicast_address(uni) if multicast else host
            try:
                assert self._sock is not None
                self._sock.sendto(pkt, (dest_ip, port))
                sent += 1
                total_bytes += len(pkt)
            except (BlockingIOError, OSError) as exc:
                stats.record_error(str(exc))
                break

        if sent == len(chunks):
            stats.record_frame(sent, total_bytes, time.monotonic())
        return sent

    def send_sync(self, sync_universe: int, *, host: str | None = None, port: int = SACN_DEFAULT_PORT) -> bool:
        if self._sock is None or sync_universe <= 0:
            return False
        pkt = build_sacn_sync_packet(
            sync_universe=sync_universe,
            sequence=self._next_seq(sync_universe),
            cid=self._cid,
        )
        dest_ip = host or sacn_multicast_address(sync_universe)
        try:
            self._sock.sendto(pkt, (dest_ip, port))
            return True
        except (BlockingIOError, OSError):
            return False

    def get_stats(self, target_id: str) -> dict[str, object]:
        stats = self._stats.get(target_id)
        return stats.to_dict() if stats else FixtureStreamStats(protocol="sacn").to_dict()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class ArtNetSender:
    """Non-blocking Art-Net 4 (ArtDmx + ArtSync) UDP sender."""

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
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        except OSError:
            pass
        self._sock = sock

    def _next_seq(self, key: str) -> int:
        seq = self._sequences.get(key, 0) + 1
        if seq > 255:
            seq = 1
        self._sequences[key] = seq
        return seq

    def send_raw(
        self,
        target_id: str,
        host: str,
        raw_bytes: bytes,
        *,
        port: int = ARTNET_DEFAULT_PORT,
        start_universe: int = 0,
        bytes_per_pixel: int = 3,
    ) -> int:
        if self._sock is None:
            self._open_socket()
        stats = self._stats.setdefault(target_id, FixtureStreamStats(protocol="artnet"))
        if not raw_bytes:
            return 0

        chunks = split_pixel_bytes_into_universes(raw_bytes, bytes_per_pixel=bytes_per_pixel)
        seq = self._next_seq(target_id)
        sent = 0
        total_bytes = 0
        for idx, chunk in enumerate(chunks):
            pkt = build_artnet_dmx_packet(chunk, universe=start_universe + idx, sequence=seq)
            try:
                assert self._sock is not None
                self._sock.sendto(pkt, (host, port))
                sent += 1
                total_bytes += len(pkt)
            except (BlockingIOError, OSError) as exc:
                stats.record_error(str(exc))
                break

        if sent == len(chunks):
            stats.record_frame(sent, total_bytes, time.monotonic())
        return sent

    def send_sync(self, host: str = "255.255.255.255", port: int = ARTNET_DEFAULT_PORT) -> bool:
        if self._sock is None:
            return False
        try:
            self._sock.sendto(build_artnet_sync_packet(), (host, port))
            return True
        except (BlockingIOError, OSError):
            return False

    def get_stats(self, target_id: str) -> dict[str, object]:
        stats = self._stats.get(target_id)
        return stats.to_dict() if stats else FixtureStreamStats(protocol="artnet").to_dict()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class OutputRouter:
    """Unified ELM output router managing DDP, sACN, Art-Net 4, and multi-fixture QuinLED compositing.

    Key Wi-Fi optimization for Radxa Zero 3W + QuinLED rigs:
    - Fixtures sharing a ``controller_id`` are composited into a single RGB buffer before encoding,
      so a dual-output Dig-Next-2 or 8-output Dig-Octa receives ONE cohesive DDP/sACN/Art-Net stream.
    - Duplicate-frame suppression skips redundant identical frames on static looks while sending a
      guaranteed keepalive every 0.9 s so WLED never drops out of realtime mode.
    """

    def __init__(self, ddp: DDPSender | None = None) -> None:
        self.ddp = ddp or DDPSender()
        self.sacn = SacnSender()
        self.artnet = ArtNetSender()
        self._last_hashes: dict[str, bytes] = {}
        self._last_tx_time: dict[str, float] = {}
        self._keepalive_interval: float = 0.9
        self._controller_buffers: dict[str, np.ndarray] = {}

    def _should_skip(self, target_id: str, raw: bytes, suppress: bool, now: float) -> bool:
        if not suppress:
            return False
        digest = hashlib.blake2b(raw, digest_size=8).digest()
        prev = self._last_hashes.get(target_id)
        last_t = self._last_tx_time.get(target_id, 0.0)
        if prev == digest and (now - last_t) < self._keepalive_interval:
            return True
        self._last_hashes[target_id] = digest
        self._last_tx_time[target_id] = now
        return False

    def _dispatch_raw(
        self,
        target_id: str,
        protocol: ProtocolKind,
        host: str,
        port: int,
        raw: bytes,
        *,
        pixel_format: PixelFormat,
        ddp_destination_id: int,
        start_universe: int,
        sacn_priority: int,
        sacn_multicast: bool,
    ) -> int:
        bpp = pixel_format_bpp(pixel_format)
        if protocol == "sacn":
            return self.sacn.send_raw(
                target_id,
                host,
                raw,
                port=port,
                start_universe=start_universe,
                bytes_per_pixel=bpp,
                priority=sacn_priority,
                multicast=sacn_multicast,
            )
        if protocol == "artnet":
            return self.artnet.send_raw(
                target_id,
                host,
                raw,
                port=port,
                start_universe=start_universe,
                bytes_per_pixel=bpp,
            )
        dtype = DDP_TYPE_RGBW32 if bpp == 4 else DDP_TYPE_RGB24
        return self.ddp.send_raw(
            target_id,
            host,
            raw,
            port=port,
            destination_id=ddp_destination_id,
            data_type=dtype,
            bytes_per_pixel=bpp,
        )

    def send_rig_frame(
        self,
        controllers: list[ControllerConfig],
        fixtures: list[FixtureConfig],
        frames: dict[str, np.ndarray],
        *,
        now: float | None = None,
    ) -> int:
        """Route all rendered fixture RGB frames to physical controllers and standalone nodes."""
        t = now if now is not None else time.monotonic()
        ctrl_map = {c.id: c for c in controllers}
        used_controllers: set[str] = set()
        total_packets = 0

        # 1. Clear buffers for enabled, live controllers referenced by fixtures
        for ctrl in controllers:
            if not ctrl.enabled or ctrl.simulated:
                continue
            buf = self._controller_buffers.get(ctrl.id)
            if buf is None or buf.shape != (ctrl.led_count, 3):
                buf = np.zeros((ctrl.led_count, 3), dtype=np.uint8)
                self._controller_buffers[ctrl.id] = buf
            else:
                buf.fill(0)

        # 2. Composite patched fixtures into their controller buffers, or stream standalone fixtures
        for fx in fixtures:
            if not fx.enabled:
                continue
            pix = frames.get(fx.id)
            if pix is None or pix.size == 0:
                continue
            arr = pix[::-1] if fx.reverse else pix

            if fx.controller_id and fx.controller_id in ctrl_map:
                ctrl = ctrl_map[fx.controller_id]
                if not ctrl.enabled or ctrl.simulated:
                    continue
                buf = self._controller_buffers[ctrl.id]
                start = max(0, int(fx.start_pixel))
                end = min(ctrl.led_count, start + arr.shape[0])
                if end > start:
                    buf[start:end] = arr[: end - start]
                    used_controllers.add(ctrl.id)
            else:
                if fx.simulated:
                    continue
                raw = encode_pixels(
                    arr,
                    pixel_format=fx.pixel_format,
                    color_balance=fx.color_balance,
                    white_temp=fx.white_temp,
                )
                if self._should_skip(fx.id, raw, fx.suppress_duplicates, t):
                    self._record_skip(fx.id, fx.protocol)
                    continue
                total_packets += self._dispatch_raw(
                    fx.id,
                    fx.protocol,
                    fx.host,
                    fx.port,
                    raw,
                    pixel_format=fx.pixel_format,
                    ddp_destination_id=fx.ddp_destination_id,
                    start_universe=fx.start_universe,
                    sacn_priority=fx.sacn_priority,
                    sacn_multicast=fx.sacn_multicast,
                )

        # 3. Flush each composited multi-output controller in a single coherent stream
        used_artnet = False
        for cid in used_controllers:
            ctrl = ctrl_map[cid]
            buf = self._controller_buffers[cid]
            raw = encode_pixels(
                buf,
                pixel_format=ctrl.pixel_format,
                color_balance=ctrl.color_balance,
                white_temp=ctrl.white_temp,
            )
            if self._should_skip(ctrl.id, raw, ctrl.suppress_duplicates, t):
                self._record_skip(ctrl.id, ctrl.protocol)
                continue
            sent = self._dispatch_raw(
                ctrl.id,
                ctrl.protocol,
                ctrl.host,
                ctrl.effective_port(),
                raw,
                pixel_format=ctrl.pixel_format,
                ddp_destination_id=ctrl.ddp_destination_id,
                start_universe=ctrl.start_universe,
                sacn_priority=ctrl.sacn_priority,
                sacn_multicast=ctrl.sacn_multicast,
            )
            total_packets += sent
            if ctrl.protocol == "artnet" and sent > 0:
                used_artnet = True

        if used_artnet:
            self.artnet.send_sync()

        return total_packets

    def send_blackout_all(self, controllers: list[ControllerConfig], fixtures: list[FixtureConfig]) -> None:
        """Immediately zero out all live physical controllers and standalone fixtures."""
        ctrl_ids = {c.id for c in controllers}
        for ctrl in controllers:
            if not ctrl.enabled or ctrl.simulated:
                continue
            zeros = np.zeros((ctrl.led_count, 3), dtype=np.uint8)
            raw = encode_pixels(zeros, pixel_format=ctrl.pixel_format)
            self._dispatch_raw(
                ctrl.id,
                ctrl.protocol,
                ctrl.host,
                ctrl.effective_port(),
                raw,
                pixel_format=ctrl.pixel_format,
                ddp_destination_id=ctrl.ddp_destination_id,
                start_universe=ctrl.start_universe,
                sacn_priority=ctrl.sacn_priority,
                sacn_multicast=ctrl.sacn_multicast,
            )
        for fx in fixtures:
            if not fx.enabled or fx.simulated:
                continue
            if fx.controller_id and fx.controller_id in ctrl_ids:
                continue
            zeros = np.zeros((fx.led_count, 3), dtype=np.uint8)
            raw = encode_pixels(zeros, pixel_format=fx.pixel_format)
            self._dispatch_raw(
                fx.id,
                fx.protocol,
                fx.host,
                fx.port,
                raw,
                pixel_format=fx.pixel_format,
                ddp_destination_id=fx.ddp_destination_id,
                start_universe=fx.start_universe,
                sacn_priority=fx.sacn_priority,
                sacn_multicast=fx.sacn_multicast,
            )

    def _record_skip(self, target_id: str, protocol: ProtocolKind) -> None:
        sender = self.sacn if protocol == "sacn" else self.artnet if protocol == "artnet" else self.ddp
        stats = sender._stats.setdefault(target_id, FixtureStreamStats(protocol=protocol))
        stats.record_skip()

    def get_stats(self, target_id: str, protocol: ProtocolKind = "ddp") -> dict[str, object]:
        if protocol == "sacn":
            return self.sacn.get_stats(target_id)
        if protocol == "artnet":
            return self.artnet.get_stats(target_id)
        return self.ddp.get_stats(target_id)

    def close(self) -> None:
        self.ddp.close()
        self.sacn.close()
        self.artnet.close()
