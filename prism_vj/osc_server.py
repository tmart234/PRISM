"""Built-in OSC / TouchOSC UDP controller bridge for PRISM VJ v3.

Replaces the legacy ``osc_to_midi_bridge.py`` (which required ALSA virtual MIDI drivers)
with direct low-latency async control over PRISM's ELM multi-layer engine, DDP/sACN/Art-Net
router, and LedFx. Preserves legacy ``/ledfx/*`` OSC paths alongside modern ``/prism/*`` paths.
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
        disp.map("/prism/hue_shift", self._on_hue_shift)
        disp.map("/prism/xy", self._on_xy)
        disp.map("/prism/program/*", self._on_program)
        disp.map("/prism/palette/*", self._on_palette)
        disp.map("/prism/fx/*", self._on_fx)
        disp.map("/prism/bpm/tap", self._on_tap)
        disp.map("/prism/auto_vj", self._on_auto_vj)
        disp.map("/prism/layer/*/opacity", self._on_layer_opacity)
        disp.map("/prism/layer/*/enabled", self._on_layer_enabled)
        disp.map("/prism/locator/pixel", self._on_locator_pixel)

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

    def _resolve_layer_id(self, token: str) -> str | None:
        if token.isdigit():
            idx = int(token)
            if 0 <= idx < len(self.engine.renderer.layers):
                return self.engine.renderer.layers[idx].id
        for layer in self.engine.renderer.layers:
            if layer.id == token:
                return layer.id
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

    def _on_hue_shift(self, address: str, *args: Any) -> None:
        self._record(address, args)
        val = self._float01(args)
        if val is not None:
            self.engine.update_control(hue_shift=(val - 0.5) * 360.0)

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

    def _on_layer_opacity(self, address: str, *args: Any) -> None:
        self._record(address, args)
        parts = address.strip("/").split("/")
        if len(parts) >= 4:
            lid = self._resolve_layer_id(parts[2])
            val = self._float01(args)
            if lid and val is not None:
                self.engine.update_layer(lid, {"opacity": val})

    def _on_layer_enabled(self, address: str, *args: Any) -> None:
        self._record(address, args)
        parts = address.strip("/").split("/")
        if len(parts) >= 4 and args:
            lid = self._resolve_layer_id(parts[2])
            if lid:
                self.engine.update_layer(lid, {"enabled": bool(float(args[0]) > 0.5)})

    def _on_locator_pixel(self, address: str, *args: Any) -> None:
        self._record(address, args)
        if args:
            self.engine.renderer.locator.configure(active=True, mode="pixel", pixel_index=int(float(args[0])))
