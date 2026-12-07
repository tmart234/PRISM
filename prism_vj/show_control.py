"""Phase-3 Pro Show Control & Clock Sync: Ableton Link / Carabiner (Pro DJ Link), USB MIDI, & DMX-In.

All listeners are lightweight, non-blocking, and gracefully optional so PRISM boots cleanly on
minimal Radxa Zero 3W images without requiring C++ SDKs:
- ``LinkClockClient``: connects to an Ableton Link / Carabiner daemon (TCP 17000 — compatible with
  Pioneer CDJ Beat Link Trigger!) to lock PRISM's BPM & downbeat grid to ~1 ms accuracy.
- ``MidiControllerBridge``: optional ``mido`` listener mapping hardware faders/pads (APC Mini,
  Launchpad, generic MIDI CC) directly into master brightness, speed, reactivity, trail,
  layer opacities, programs, palettes, and live FX pads.
- ``DmxControlInput``: lightweight UDP Art-Net / sACN control-universe listener allowing a venue
  lighting console (GrandMA, Onyx, Chamsys, ENTTEC) to drive PRISM live over DMX channels.
"""

from __future__ import annotations

import asyncio
import logging
import re
import struct
import time
from typing import TYPE_CHECKING, Any

from .config import ShowControlConfig
from .effects import PROGRAMS
from .palettes import PALETTE_LIST

if TYPE_CHECKING:
    from .engine import PrismEngine

logger = logging.getLogger(__name__)

# Standard 12-channel PRISM DMX Personality (ELM-compatible console control map):
#   Ch +0: Master Brightness (0..255)
#   Ch +1: Program Select (maps across PROGRAMS)
#   Ch +2: Palette Select (maps across PALETTE_LIST)
#   Ch +3: Motion Speed (0..255)
#   Ch +4: Audio Reactivity (0..255)
#   Ch +5: Liquid Trail (0..255 -> 0..0.88)
#   Ch +6: Layer 2 Opacity (0..255)
#   Ch +7: Layer 3 Opacity (0..255)
#   Ch +8: Strobe (>127 ON)
#   Ch +9: Blinder (>127 ON)
#   Ch +10: Drop Hit Trigger (rising edge >200)
#   Ch +11: Auto-VJ Arm (>127 ON, <=127 Manual)
DMX_PERSONALITY_CHANNELS = 12


class LinkClockClient:
    """Async TCP client for Carabiner / Ableton Link / Pioneer Pro DJ Link beat-grid sync."""

    def __init__(self, engine: PrismEngine, host: str = "127.0.0.1", port: int = 17000) -> None:
        self.engine = engine
        self.host = host
        self.port = port
        self.connected: bool = False
        self.peers: int = 0
        self.bpm: float | None = None
        self.last_sync_at: float = 0.0
        self._task: asyncio.Task[None] | None = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll_loop(), name="prism-link-clock")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self.connected = False

    async def _poll_loop(self) -> None:
        while self._running:
            reader = writer = None
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(self.host, self.port),
                    timeout=1.5,
                )
                self.connected = True
                logger.info("Connected to Ableton Link / Carabiner bridge at %s:%d", self.host, self.port)
                while self._running:
                    writer.write(b"status\n")
                    await writer.drain()
                    line = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    if not line:
                        break
                    self._parse_carabiner_status(line.decode("utf-8", errors="ignore"))
                    await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                break
            except Exception:
                self.connected = False
                await asyncio.sleep(4.0)
            finally:
                if writer is not None:
                    try:
                        writer.close()
                        await writer.wait_closed()
                    except Exception:
                        pass

    def _parse_carabiner_status(self, line: str) -> None:
        """Parse Carabiner s-expression status: `status { :peers 1 :bpm 128.0 :start ... :beat 42.3 }`."""
        m_bpm = re.search(r":bpm\s+([0-9.]+)", line)
        m_beat = re.search(r":beat\s+(-?[0-9.]+)", line)
        m_peers = re.search(r":peers\s+(\d+)", line)
        if m_peers:
            self.peers = int(m_peers.group(1))
        if m_bpm and m_beat:
            bpm = float(m_bpm.group(1))
            beat_val = float(m_beat.group(1))
            self.bpm = bpm
            self.last_sync_at = time.monotonic()
            beat_phase = beat_val % 1.0
            bar_phase = (beat_val / 4.0) % 1.0
            phrase_bar = (int(beat_val // 4) % 16) + 1
            self.engine.audio.set_external_clock(
                bpm=bpm,
                beat_phase=beat_phase,
                bar_phase=bar_phase,
                phrase_bar=phrase_bar,
                source="link",
                ttl=1.2,
            )

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "connected": self.connected,
            "host": self.host,
            "port": self.port,
            "peers": self.peers,
            "bpm": round(self.bpm, 2) if self.bpm is not None else None,
        }


class MidiControllerBridge:
    """Optional USB MIDI controller bridge (Akai APC Mini / Launchpad / generic CC faders)."""

    def __init__(self, engine: PrismEngine, preferred_port: str | None = None) -> None:
        self.engine = engine
        self.preferred_port = preferred_port
        self.connected: bool = False
        self.active_port: str | None = None
        self.available_ports: list[str] = []
        self.last_event: str | None = None
        self._port_handle: Any = None

    def start(self) -> bool:
        try:
            import mido  # type: ignore[import-untyped]

            self.available_ports = list(mido.get_input_names())
            if not self.available_ports:
                return False
            chosen = self.preferred_port if self.preferred_port in self.available_ports else self.available_ports[0]
            self._port_handle = mido.open_input(chosen, callback=self._on_message)
            self.active_port = chosen
            self.connected = True
            logger.info("MIDI controller connected: %s", chosen)
            return True
        except ImportError:
            logger.debug("mido not installed; USB MIDI bridge inactive")
            return False
        except Exception as exc:
            logger.debug("USB MIDI unavailable: %s", exc)
            return False

    def stop(self) -> None:
        if self._port_handle is not None:
            try:
                self._port_handle.close()
            except Exception:
                pass
            self._port_handle = None
        self.connected = False

    def handle_midi_event(self, msg_type: str, control_or_note: int, value: int) -> None:
        """Process a normalized MIDI CC or Note event (directly testable without hardware)."""
        self.last_event = f"{msg_type} #{control_or_note} val={value}"
        norm = max(0.0, min(1.0, value / 127.0))

        if msg_type == "control_change":
            # Standard CC fader layout (works out of the box with APC Mini / LaunchControl / DJ CC)
            cc_map = {
                1: ("brightness", norm),
                7: ("brightness", norm),
                48: ("brightness", norm),
                2: ("speed", norm),
                49: ("speed", norm),
                3: ("reactivity", norm),
                50: ("reactivity", norm),
                4: ("trail", norm * 0.85),
                51: ("trail", norm * 0.85),
                5: ("auto_aggression", norm),
                52: ("auto_aggression", norm),
            }
            if control_or_note in cc_map:
                key, val = cc_map[control_or_note]
                self.engine.update_control(**{key: val})
            elif control_or_note in (6, 53) and len(self.engine.renderer.layers) > 1:
                self.engine.update_layer(self.engine.renderer.layers[1].id, {"opacity": round(norm, 3)})
            elif control_or_note in (8, 54) and len(self.engine.renderer.layers) > 2:
                self.engine.update_layer(self.engine.renderer.layers[2].id, {"opacity": round(norm, 3)})
        elif msg_type in ("note_on", "note_off"):
            pressed = msg_type == "note_on" and value > 0
            # Notes 0..7 -> Programs 1..8
            if 0 <= control_or_note < len(PROGRAMS) and pressed:
                self.engine.update_control(program=PROGRAMS[control_or_note].id)
            # Notes 8..15 -> Palettes 1..8
            elif 8 <= control_or_note < 8 + len(PALETTE_LIST) and pressed:
                self.engine.update_control(palette=PALETTE_LIST[control_or_note - 8].id)
            # Live Performance Pads (Notes 36..41 — standard drum pad bank)
            elif control_or_note == 36 and pressed:
                self.engine.trigger_drop(advance_program=True)
            elif control_or_note == 37:
                self.engine.update_control(blinder=pressed)
            elif control_or_note == 38:
                self.engine.update_control(strobe=pressed)
            elif control_or_note == 39 and pressed:
                self.engine.update_control(freeze=not self.engine.state.freeze)
            elif control_or_note == 40 and pressed:
                self.engine.update_control(blackout=not self.engine.state.blackout)
            elif control_or_note == 41 and pressed:
                self.engine.tap_bpm()

    def _on_message(self, msg: Any) -> None:
        mtype = getattr(msg, "type", "")
        if mtype == "control_change":
            self.handle_midi_event(mtype, int(msg.control), int(msg.value))
        elif mtype in ("note_on", "note_off"):
            self.handle_midi_event(mtype, int(msg.note), int(msg.velocity))

    def status(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "active_port": self.active_port,
            "available_ports": self.available_ports,
            "last_event": self.last_event,
        }


class _DmxDatagramProtocol(asyncio.DatagramProtocol):
    def __init__(self, owner: DmxControlInput) -> None:
        self.owner = owner

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self.owner.ingest_packet(data, addr[0])


class DmxControlInput:
    """Listen on an Art-Net or sACN control universe so a lighting desk can drive PRISM live."""

    def __init__(self, engine: PrismEngine, config: ShowControlConfig) -> None:
        self.engine = engine
        self.config = config
        self.running: bool = False
        self.last_source: str | None = None
        self.packets_received: int = 0
        self._transport: asyncio.BaseTransport | None = None
        self._prev_drop_hi: bool = False

    async def start(self) -> bool:
        if not self.config.dmx_in_enabled or self.running:
            return False
        port = 6454 if self.config.dmx_in_protocol == "artnet" else 5568
        try:
            loop = asyncio.get_running_loop()
            self._transport, _ = await loop.create_datagram_endpoint(
                lambda: _DmxDatagramProtocol(self),
                local_addr=("0.0.0.0", port),
                reuse_port=False,
            )
            self.running = True
            logger.info(
                "DMX-In listening on %s UDP %d (universe %d, ch %d..%d)",
                self.config.dmx_in_protocol,
                port,
                self.config.dmx_in_universe,
                self.config.dmx_in_start_channel,
                self.config.dmx_in_start_channel + DMX_PERSONALITY_CHANNELS - 1,
            )
            return True
        except OSError as exc:
            logger.warning("DMX-In could not bind UDP %d: %s", port, exc)
            return False

    def stop(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        self.running = False

    def ingest_packet(self, data: bytes, source_ip: str = "dmx") -> bool:
        """Decode either an Art-Net ArtDmx or sACN E1.31 packet and apply the 12-ch personality."""
        universe: int | None = None
        slots: bytes | None = None

        if len(data) >= 18 and data[:8] == b"Art-Net\x00":
            opcode = struct.unpack("<H", data[8:10])[0]
            if opcode != 0x5000:
                return False
            sub_uni, net, dmx_len = struct.unpack(">BBH", data[14:18])
            universe = ((net & 0x7F) << 8) | sub_uni
            slots = data[18 : 18 + dmx_len]
        elif len(data) >= 126 and data[4:16] == b"ASC-E1.17\x00\x00\x00":
            universe = struct.unpack("!H", data[113:115])[0]
            prop_cnt = struct.unpack("!H", data[123:125])[0]
            slots = data[126 : 126 + max(0, prop_cnt - 1)]

        if universe is None or slots is None or universe != self.config.dmx_in_universe:
            return False

        self.packets_received += 1
        self.last_source = source_ip
        return self.apply_dmx_slots(slots)

    def apply_dmx_slots(self, slots: bytes) -> bool:
        """Apply the 12-channel PRISM DMX console personality starting at `dmx_in_start_channel`."""
        base = max(0, int(self.config.dmx_in_start_channel) - 1)
        if len(slots) < base + DMX_PERSONALITY_CHANNELS:
            return False

        ch = slots[base : base + DMX_PERSONALITY_CHANNELS]
        patch: dict[str, Any] = {
            "brightness": ch[0] / 255.0,
            "speed": ch[3] / 255.0,
            "reactivity": ch[4] / 255.0,
            "trail": (ch[5] / 255.0) * 0.85,
            "strobe": ch[8] > 127,
            "blinder": ch[9] > 127,
            "auto_vj": ch[11] > 127,
        }
        prog_idx = min(len(PROGRAMS) - 1, int((ch[1] / 256.0) * len(PROGRAMS)))
        pal_idx = min(len(PALETTE_LIST) - 1, int((ch[2] / 256.0) * len(PALETTE_LIST)))
        patch["program"] = PROGRAMS[prog_idx].id
        patch["palette"] = PALETTE_LIST[pal_idx].id
        self.engine.update_control(**patch)

        if len(self.engine.renderer.layers) > 1:
            self.engine.update_layer(self.engine.renderer.layers[1].id, {"opacity": round(ch[6] / 255.0, 3)})
        if len(self.engine.renderer.layers) > 2:
            self.engine.update_layer(self.engine.renderer.layers[2].id, {"opacity": round(ch[7] / 255.0, 3)})

        drop_hi = ch[10] > 200
        if drop_hi and not self._prev_drop_hi:
            self.engine.trigger_drop(advance_program=False)
        self._prev_drop_hi = drop_hi
        return True

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.config.dmx_in_enabled,
            "running": self.running,
            "protocol": self.config.dmx_in_protocol,
            "universe": self.config.dmx_in_universe,
            "start_channel": self.config.dmx_in_start_channel,
            "channels": DMX_PERSONALITY_CHANNELS,
            "packets_received": self.packets_received,
            "last_source": self.last_source,
        }
