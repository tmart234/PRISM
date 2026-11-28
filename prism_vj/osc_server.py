"""Built-in OSC / TouchOSC UDP controller bridge for PRISM VJ.

Replaces the legacy ``osc_to_midi_bridge.py`` (which required ALSA virtual MIDI drivers)
with direct low-latency async control over both PRISM's Native DDP engine and LedFx.
Preserves legacy ``/ledfx/*`` OSC paths alongside modern ``/prism/*`` paths.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .engine import PrismEngine

logger = logging.getLogger(__name__)


class PrismOSCServer:
    """Async UDP OSC listener wired directly into ``PrismEngine``."""

    def __init__(self, engine: PrismEngine, host: str = "0.0.0.0", port: int = 8000) -> None:
        self.engine = engine
        self.host = host
        self.port = port
        self._transport: asyncio.BaseTransport | None = None
        self.running: bool = False
        self.last_message: str | None = None

    async def start(self) -> bool:
        try:
            from pythonosc.dispatcher import Dispatcher  # type: ignore[import-untyped]
            from pythonosc.osc_server import AsyncIOOSCUDPServer  # type: ignore[import-untyped]
        except ImportError:
            logger.info("python-osc not installed; OSC server disabled")
            return False

        disp = Dispatcher()
        disp.map("/prism/brightness", self._on_brightness)
        disp.map("/prism/speed", self._on_speed)
        disp.map("/prism/reactivity", self._on_reactivity)
        disp.map("/prism/trail", self._on_trail)
        disp.map("/prism/xy", self._on_xy)
        disp.map("/prism/program/*", self._on_program)
        disp.map("/prism/palette/*", self._on_palette)
        disp.map("/prism/fx/*", self._on_fx)
        disp.map("/prism/bpm/tap", self._on_tap)
        disp.map("/prism/auto_vj", self._on_auto_vj)

        # Legacy TouchOSC paths from original pi_5_ledfx repo
        disp.map("/ledfx/master/brightness", self._on_brightness)
        disp.map("/ledfx/bass/reactivity", self._on_reactivity)
        disp.map("/ledfx/mid/reactivity", self._on_reactivity)
        disp.map("/ledfx/high/reactivity", self._on_reactivity)
        disp.map("/ledfx/effect/speed", self._on_speed)
        disp.map("/ledfx/effect/blur", self._on_trail)

        try:
            loop = asyncio.get_running_loop()
            server = AsyncIOOSCUDPServer((self.host, self.port), disp, loop)
            self._transport, _ = await server.create_serve_endpoint()
            self.running = True
            logger.info("OSC server listening on udp://%s:%d", self.host, self.port)
            return True
        except OSError as exc:
            logger.warning("Could not bind OSC UDP port %d: %s", self.port, exc)
            self.running = False
            return False

    def stop(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        self.running = False

    def _record(self, address: str, args: tuple[Any, ...]) -> None:
        self.last_message = f"{address} {list(args)}"

    @staticmethod
    def _float01(args: tuple[Any, ...], idx: int = 0) -> float | None:
        if len(args) <= idx:
            return None
        try:
            return max(0.0, min(1.0, float(args[idx])))
        except (TypeError, ValueError):
            return None

    def _on_brightness(self, address: str, *args: Any) -> None:
        self._record(address, args)
        val = self._float01(args)
        if val is not None:
            self.engine.update_control(brightness=val)

    def _on_speed(self, address: str, *args: Any) -> None:
        self._record(address, args)
        val = self._float01(args)
        if val is not None:
            self.engine.update_control(speed=val)

    def _on_reactivity(self, address: str, *args: Any) -> None:
        self._record(address, args)
        val = self._float01(args)
        if val is not None:
            self.engine.update_control(reactivity=val)

    def _on_trail(self, address: str, *args: Any) -> None:
        self._record(address, args)
        val = self._float01(args)
        if val is not None:
            self.engine.update_control(trail=val * 0.85)

    def _on_xy(self, address: str, *args: Any) -> None:
        self._record(address, args)
        x = self._float01(args, 0)
        y = self._float01(args, 1)
        patch: dict[str, Any] = {}
        if x is not None:
            patch["speed"] = x
        if y is not None:
            patch["reactivity"] = y
        if patch:
            self.engine.update_control(**patch)

    def _on_program(self, address: str, *args: Any) -> None:
        self._record(address, args)
        if args and float(args[0]) <= 0.0:
            return
        prog_id = address.rsplit("/", 1)[-1]
        self.engine.update_control(program=prog_id)

    def _on_palette(self, address: str, *args: Any) -> None:
        self._record(address, args)
        if args and float(args[0]) <= 0.0:
            return
        pal_id = address.rsplit("/", 1)[-1]
        self.engine.update_control(palette=pal_id)

    def _on_fx(self, address: str, *args: Any) -> None:
        self._record(address, args)
        fx_name = address.rsplit("/", 1)[-1]
        pressed = bool(float(args[0]) > 0.5) if args else True
        if fx_name == "drop" and pressed:
            self.engine.trigger_drop(advance_program=True)
        elif fx_name in ("strobe", "blinder", "blackout", "freeze"):
            self.engine.update_control(**{fx_name: pressed})

    def _on_tap(self, address: str, *args: Any) -> None:
        self._record(address, args)
        if not args or float(args[0]) > 0.5:
            self.engine.tap_bpm()

    def _on_auto_vj(self, address: str, *args: Any) -> None:
        self._record(address, args)
        if args:
            self.engine.update_control(auto_vj=bool(float(args[0]) > 0.5))
