"""Universal Real-Time AI OSC-Out Bridge for PRISM VJ v3.

Streams Tier-1 Audio DSP (HPSS, kick/snare/hat, chromagram key, BPM/beat/bar phase) and
Tier-2/3 Real-Time AI Music Context (Genre, Vibe, Valence/Arousal, 8 Instruments, Novelty,
Energy State) over standard UDP OSC 1.0 with zero external C/Python dependencies.

Supports pluggable target profiles:
- ``universal``: Clean ``/prism/audio/*``, ``/prism/ai/*``, ``/prism/event/*`` schema for
  TouchDesigner, Max/MSP, Unity/Unreal, MadMapper, or custom scripts.
- ``resolume``: Adds Resolume Arena OSC bindings (tempo, resync, master & layer opacities).
- ``elm``: Adds ENTTEC ELM OSC bindings (stage intensity, speed, transition triggers).
- ``qlcplus``: Adds QLC+ Virtual Console OSC bindings (master, speed, stems, beat/drop).
"""

from __future__ import annotations

import logging
import socket
import struct
import time
from typing import Any

from .audio import AudioFrame
from .audio_ai import MusicContext
from .config import OscOutConfig

logger = logging.getLogger(__name__)


def _osc_pad(raw: bytes) -> bytes:
    """Pad bytes with trailing NULs to a 4-byte OSC boundary (always at least 1 NUL for strings)."""
    rem = len(raw) % 4
    return raw if rem == 0 else raw + (b"\x00" * (4 - rem))


def _osc_string(text: str) -> bytes:
    return _osc_pad(text.encode("utf-8") + b"\x00")


def encode_osc_message(address: str, *args: Any) -> bytes:
    """Encode a single OSC 1.0 binary message (supports float32, int32, bool, and UTF-8 string)."""
    if not address.startswith("/"):
        address = "/" + address
    tags = [","]
    payload = bytearray()
    for arg in args:
        if isinstance(arg, bool):
            tags.append("i")
            payload.extend(struct.pack(">i", 1 if arg else 0))
        elif isinstance(arg, int):
            tags.append("i")
            payload.extend(struct.pack(">i", arg))
        elif isinstance(arg, float):
            tags.append("f")
            payload.extend(struct.pack(">f", arg))
        else:
            tags.append("s")
            payload.extend(_osc_string(str(arg)))
    return _osc_string(address) + _osc_string("".join(tags)) + bytes(payload)


def encode_osc_bundle(messages: list[bytes], timetag: int = 1) -> bytes:
    """Pack multiple encoded OSC messages into a single atomic `#bundle` UDP datagram."""
    out = bytearray(b"#bundle\x00")
    out.extend(struct.pack(">Q", timetag))
    for msg in messages:
        out.extend(struct.pack(">i", len(msg)))
        out.extend(msg)
    return bytes(out)


def decode_osc_packet(data: bytes) -> list[tuple[str, list[Any]]]:
    """Lightweight OSC 1.0 message/bundle decoder (useful for tests & diagnostics)."""
    if data.startswith(b"#bundle\x00") and len(data) >= 16:
        msgs: list[tuple[str, list[Any]]] = []
        pos = 16
        while pos + 4 <= len(data):
            size = struct.unpack(">i", data[pos : pos + 4])[0]
            pos += 4
            if size <= 0 or pos + size > len(data):
                break
            msgs.extend(decode_osc_packet(data[pos : pos + size]))
            pos += size
        return msgs

    nul = data.find(b"\x00")
    if nul < 0:
        return []
    addr = data[:nul].decode("utf-8", errors="ignore")
    pos = (nul + 4) & ~3
    if pos >= len(data) or data[pos : pos + 1] != b",":
        return [(addr, [])]
    tnul = data.find(b"\x00", pos)
    if tnul < 0:
        return [(addr, [])]
    typetags = data[pos + 1 : tnul].decode("ascii", errors="ignore")
    pos = (tnul + 4) & ~3

    args: list[Any] = []
    for tag in typetags:
        if tag == "f" and pos + 4 <= len(data):
            args.append(struct.unpack(">f", data[pos : pos + 4])[0])
            pos += 4
        elif tag == "i" and pos + 4 <= len(data):
            args.append(struct.unpack(">i", data[pos : pos + 4])[0])
            pos += 4
        elif tag == "s":
            snul = data.find(b"\x00", pos)
            if snul < 0:
                break
            args.append(data[pos:snul].decode("utf-8", errors="ignore"))
            pos = (snul + 4) & ~3
    return [(addr, args)]


OSC_ADDRESS_CATALOG: dict[str, list[str]] = {
    "universal": [
        "/prism/audio/{rms,sub,bass,mid,high,percussive,harmonic,percussive_ratio,kick,snare,hihat,vocal_energy,bpm,beat_phase,bar_phase,phrase_bar,key_index,key_name}",
        "/prism/ai/{genre,vibe,valence,arousal,danceability,vocal_presence,novelty,energy_state}",
        "/prism/ai/instrument/{drums,bass,synth,vocals,guitar,piano,brass,strings}",
        "/prism/event/{beat,downbeat,drop}",
    ],
    "resolume": [
        "/composition/tempocontroller/tempo",
        "/composition/tempocontroller/resync",
        "/composition/video/opacity",
        "/composition/layers/{1,2,3}/video/opacity",
        "(+ all /prism/ai/* & /prism/audio/* paths)",
    ],
    "elm": [
        "/elm/stages/stage1/intensity",
        "/elm/stages/stage1/speed",
        "/elm/stages/stage1/transition",
        "(+ all /prism/ai/* & /prism/audio/* paths)",
    ],
    "qlcplus": [
        "/qlc/master",
        "/qlc/speed",
        "/qlc/bass",
        "/qlc/vocal",
        "/qlc/percussive",
        "/qlc/beat",
        "/qlc/drop",
        "(+ all /prism/ai/* & /prism/audio/* paths)",
    ],
}


class UniversalOscOutBridge:
    """Rate-limited non-blocking UDP OSC broadcaster for external VJ & DMX engines."""

    def __init__(self, config: OscOutConfig) -> None:
        self.config = config
        self._sock: socket.socket | None = None
        self._last_sent_at: float = 0.0
        self.packets_sent: int = 0
        self.messages_sent: int = 0
        self.errors: int = 0
        self.last_error: str | None = None
        self._open_socket()

    def _open_socket(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        except OSError:
            pass
        self._sock = sock

    def reconfigure(self, config: OscOutConfig) -> None:
        self.config = config

    def _send_messages(self, messages: list[bytes]) -> int:
        if not messages or not self.config.enabled:
            return 0
        if self._sock is None:
            self._open_socket()

        # Pack into MTU-safe bundles (<= 1350 bytes each) so receivers get clean atomic frames
        target = (self.config.host, int(self.config.port))
        batch: list[bytes] = []
        batch_size = 16
        sent_pkts = 0

        def _flush(items: list[bytes]) -> None:
            nonlocal sent_pkts
            if not items or self._sock is None:
                return
            pkt = items[0] if len(items) == 1 else encode_osc_bundle(items)
            try:
                self._sock.sendto(pkt, target)
                sent_pkts += 1
                self.packets_sent += 1
                self.messages_sent += len(items)
            except (BlockingIOError, OSError) as exc:
                self.errors += 1
                self.last_error = str(exc)

        for msg in messages:
            if batch and (batch_size + len(msg) + 4) > 1350:
                _flush(batch)
                batch = []
                batch_size = 16
            batch.append(msg)
            batch_size += len(msg) + 4
        if batch:
            _flush(batch)
        return sent_pkts

    def emit_frame(
        self,
        audio: AudioFrame,
        context: MusicContext,
        *,
        energy_state: str,
        brightness: float,
        speed: float,
        reactivity: float,
        program: str,
        palette: str,
        layer_opacities: list[float] | None = None,
        now: float | None = None,
        force: bool = False,
    ) -> int:
        """Emit beat/downbeat impulses immediately and stream continuous AI/DSP state at `rate_hz`."""
        if not self.config.enabled:
            return 0
        t = now if now is not None else time.monotonic()
        interval = 1.0 / max(1.0, min(60.0, float(self.config.rate_hz)))
        send_continuous = force or (t - self._last_sent_at) >= interval

        msgs: list[bytes] = []

        # 1. Immediate beat/downbeat impulses (never delayed by telemetry rate limit)
        if self.config.send_events:
            if audio.beat:
                msgs.append(encode_osc_message("/prism/event/beat", 1))
                if self.config.profile == "qlcplus":
                    msgs.append(encode_osc_message("/qlc/beat", 1.0))
            if audio.downbeat:
                msgs.append(encode_osc_message("/prism/event/downbeat", 1))
                if self.config.profile == "resolume":
                    msgs.append(encode_osc_message("/composition/tempocontroller/resync", 1))

        if send_continuous:
            self._last_sent_at = t
            # Core AI Music Context
            msgs.extend(
                [
                    encode_osc_message("/prism/ai/genre", context.genre),
                    encode_osc_message("/prism/ai/vibe", context.vibe),
                    encode_osc_message("/prism/ai/valence", float(context.valence)),
                    encode_osc_message("/prism/ai/arousal", float(context.arousal)),
                    encode_osc_message("/prism/ai/danceability", float(context.danceability)),
                    encode_osc_message("/prism/ai/vocal_presence", float(context.vocal_presence)),
                    encode_osc_message("/prism/ai/novelty", float(context.novelty)),
                    encode_osc_message("/prism/ai/energy_state", energy_state),
                    encode_osc_message("/prism/state/brightness", float(brightness)),
                    encode_osc_message("/prism/state/speed", float(speed)),
                    encode_osc_message("/prism/state/reactivity", float(reactivity)),
                    encode_osc_message("/prism/state/program", program),
                    encode_osc_message("/prism/state/palette", palette),
                ]
            )

            if self.config.send_instruments:
                for inst_name, prob in context.instruments.items():
                    msgs.append(encode_osc_message(f"/prism/ai/instrument/{inst_name}", float(prob)))

            if self.config.send_audio_bands:
                msgs.extend(
                    [
                        encode_osc_message("/prism/audio/rms", float(audio.rms)),
                        encode_osc_message("/prism/audio/sub", float(audio.sub)),
                        encode_osc_message("/prism/audio/bass", float(audio.bass)),
                        encode_osc_message("/prism/audio/mid", float(audio.mid)),
                        encode_osc_message("/prism/audio/high", float(audio.high)),
                        encode_osc_message("/prism/audio/percussive", float(audio.percussive)),
                        encode_osc_message("/prism/audio/harmonic", float(audio.harmonic)),
                        encode_osc_message("/prism/audio/percussive_ratio", float(audio.percussive_ratio)),
                        encode_osc_message("/prism/audio/kick", float(audio.kick)),
                        encode_osc_message("/prism/audio/snare", float(audio.snare)),
                        encode_osc_message("/prism/audio/hihat", float(audio.hihat)),
                        encode_osc_message("/prism/audio/vocal_energy", float(audio.vocal_energy)),
                        encode_osc_message("/prism/audio/bpm", float(audio.bpm)),
                        encode_osc_message("/prism/audio/beat_phase", float(audio.beat_phase)),
                        encode_osc_message("/prism/audio/bar_phase", float(audio.bar_phase)),
                        encode_osc_message("/prism/audio/phrase_bar", int(audio.phrase_bar)),
                        encode_osc_message("/prism/audio/key_index", int(audio.key_index)),
                        encode_osc_message("/prism/audio/key_name", audio.key_name),
                    ]
                )

            # Profile-specific convenience mirrors for popular VJ & DMX apps
            ops = layer_opacities or []
            if self.config.profile == "resolume":
                # Resolume maps normalized BPM 20..500 -> 0..1 on /composition/tempocontroller/tempo
                res_bpm = max(0.0, min(1.0, (float(audio.bpm) - 20.0) / 480.0))
                msgs.append(encode_osc_message("/composition/tempocontroller/tempo", res_bpm))
                msgs.append(encode_osc_message("/composition/video/opacity", float(brightness)))
                for idx, op in enumerate(ops[:3], start=1):
                    msgs.append(encode_osc_message(f"/composition/layers/{idx}/video/opacity", float(op)))
            elif self.config.profile == "elm":
                msgs.append(encode_osc_message("/elm/stages/stage1/intensity", float(brightness)))
                msgs.append(encode_osc_message("/elm/stages/stage1/speed", float(speed)))
            elif self.config.profile == "qlcplus":
                msgs.extend(
                    [
                        encode_osc_message("/qlc/master", float(brightness)),
                        encode_osc_message("/qlc/speed", float(speed)),
                        encode_osc_message("/qlc/bass", float(max(audio.sub, audio.bass))),
                        encode_osc_message("/qlc/vocal", float(context.vocal_presence)),
                        encode_osc_message("/qlc/percussive", float(audio.percussive)),
                    ]
                )

        return self._send_messages(msgs)

    def emit_drop(self) -> int:
        """Broadcast an immediate drop-impact OSC impulse."""
        if not self.config.enabled or not self.config.send_events:
            return 0
        msgs = [encode_osc_message("/prism/event/drop", 1)]
        if self.config.profile == "qlcplus":
            msgs.append(encode_osc_message("/qlc/drop", 1.0))
        elif self.config.profile == "elm":
            msgs.append(encode_osc_message("/elm/stages/stage1/transition", 1))
        return self._send_messages(msgs)

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "host": self.config.host,
            "port": self.config.port,
            "profile": self.config.profile,
            "rate_hz": self.config.rate_hz,
            "send_instruments": self.config.send_instruments,
            "send_audio_bands": self.config.send_audio_bands,
            "send_events": self.config.send_events,
            "packets_sent": self.packets_sent,
            "messages_sent": self.messages_sent,
            "errors": self.errors,
            "last_error": self.last_error,
            "catalog": OSC_ADDRESS_CATALOG.get(self.config.profile, OSC_ADDRESS_CATALOG["universal"]),
        }

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
