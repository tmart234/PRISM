"""Curated cinema-grade LED color palettes with smooth crossfading and perceptual gamma."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PaletteSpec:
    id: str
    name: str
    mood: str
    stops: tuple[tuple[float, tuple[int, int, int]], ...]

    def preview_hex(self) -> list[str]:
        return [f"#{r:02x}{g:02x}{b:02x}" for _, (r, g, b) in self.stops]

    def build_lut(self, size: int = 256) -> np.ndarray:
        """Build a smooth `(size, 3)` float32 RGB LUT in range `0..255`."""
        positions = np.array([p for p, _ in self.stops], dtype=np.float32)
        colors = np.array([c for _, c in self.stops], dtype=np.float32)
        grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
        lut = np.empty((size, 3), dtype=np.float32)
        for ch in range(3):
            lut[:, ch] = np.interp(grid, positions, colors[:, ch])
        return lut

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "mood": self.mood,
            "swatches": self.preview_hex(),
        }


PALETTE_LIST: tuple[PaletteSpec, ...] = (
    PaletteSpec(
        id="solar_flare",
        name="Solar Flare",
        mood="Incandescent ember & molten tungsten",
        stops=(
            (0.00, (4, 2, 6)),
            (0.24, (92, 10, 16)),
            (0.52, (232, 62, 20)),
            (0.80, (255, 166, 32)),
            (1.00, (255, 244, 214)),
        ),
    ),
    PaletteSpec(
        id="biolume",
        name="Biolume",
        mood="Abyssal ocean teal & electric seafoam",
        stops=(
            (0.00, (2, 6, 14)),
            (0.26, (4, 48, 72)),
            (0.55, (10, 168, 186)),
            (0.82, (86, 245, 214)),
            (1.00, (226, 255, 250)),
        ),
    ),
    PaletteSpec(
        id="infrared",
        name="Infrared",
        mood="Deep oxblood crimson & coral flare",
        stops=(
            (0.00, (6, 2, 5)),
            (0.28, (118, 6, 36)),
            (0.58, (242, 38, 72)),
            (0.84, (255, 128, 96)),
            (1.00, (255, 232, 218)),
        ),
    ),
    PaletteSpec(
        id="glacier",
        name="Glacier",
        mood="Midnight cobalt & crisp xenon ice",
        stops=(
            (0.00, (2, 4, 14)),
            (0.28, (14, 48, 138)),
            (0.58, (32, 148, 248)),
            (0.84, (148, 224, 255)),
            (1.00, (245, 252, 255)),
        ),
    ),
    PaletteSpec(
        id="acid_citrus",
        name="Acid Citrus",
        mood="Obsidian emerald & kinetic lime",
        stops=(
            (0.00, (3, 8, 5)),
            (0.26, (8, 86, 44)),
            (0.56, (34, 212, 92)),
            (0.82, (194, 252, 54)),
            (1.00, (248, 255, 212)),
        ),
    ),
    PaletteSpec(
        id="dune_gold",
        name="Dune Gold",
        mood="Charred bronze, ochre & warm champagne",
        stops=(
            (0.00, (8, 5, 3)),
            (0.28, (94, 46, 14)),
            (0.58, (208, 128, 28)),
            (0.84, (252, 206, 98)),
            (1.00, (255, 248, 226)),
        ),
    ),
    PaletteSpec(
        id="ultraviolet",
        name="Ultraviolet",
        mood="Deep indigo dusk, magenta & hot coral",
        stops=(
            (0.00, (5, 3, 14)),
            (0.28, (64, 14, 124)),
            (0.58, (214, 34, 132)),
            (0.84, (255, 108, 92)),
            (1.00, (255, 232, 224)),
        ),
    ),
    PaletteSpec(
        id="monolith",
        name="Monolith",
        mood="Architectural warm tungsten & cool xenon",
        stops=(
            (0.00, (2, 3, 5)),
            (0.32, (62, 54, 46)),
            (0.64, (218, 174, 118)),
            (0.86, (255, 230, 192)),
            (1.00, (246, 250, 255)),
        ),
    ),
)

PALETTES: dict[str, PaletteSpec] = {p.id: p for p in PALETTE_LIST}
_PALETTE_LUTS: dict[str, np.ndarray] = {p.id: p.build_lut(256) for p in PALETTE_LIST}


class PaletteBlender:
    """Smoothly crossfades active color palettes so palette shifts melt organically."""

    def __init__(self, initial_palette: str = "solar_flare", blend_seconds: float = 1.1) -> None:
        self.target_id = initial_palette if initial_palette in PALETTES else "solar_flare"
        self._from_lut = _PALETTE_LUTS[self.target_id].copy()
        self._to_lut = _PALETTE_LUTS[self.target_id].copy()
        self._current_lut = _PALETTE_LUTS[self.target_id].copy()
        self._progress = 1.0
        self._blend_seconds = max(0.05, blend_seconds)

    def set_palette(self, palette_id: str, *, instant: bool = False) -> bool:
        if palette_id not in PALETTES:
            return False
        if palette_id == self.target_id and not instant:
            return True
        self.target_id = palette_id
        self._from_lut = self._current_lut.copy()
        self._to_lut = _PALETTE_LUTS[palette_id].copy()
        if instant:
            self._current_lut = self._to_lut.copy()
            self._progress = 1.0
        else:
            self._progress = 0.0
        return True

    def step(self, dt: float) -> np.ndarray:
        if self._progress < 1.0:
            self._progress = min(1.0, self._progress + dt / self._blend_seconds)
            # Smoothstep easing for velvety transitions
            s = self._progress * self._progress * (3.0 - 2.0 * self._progress)
            self._current_lut = (1.0 - s) * self._from_lut + s * self._to_lut
        return self._current_lut

    def sample(self, values: np.ndarray) -> np.ndarray:
        """Map normalized scalar array `values` in `0..1` to `(N, 3)` float32 RGB (`0..255`)."""
        idx = (values * 255.0).astype(np.int32)
        idx.clip(0, 255, out=idx)
        return self._current_lut[idx]
