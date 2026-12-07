"""Spatial 2D/3D multi-fixture generative light engines, ELM multi-layer compositor, & live FX overlays.

Every pixel in every WLED/QuinLED/eDMX fixture is evaluated in unified 3D stage coordinates
``(x, y, z)`` alongside its local strip parameter ``u`` and composited across N live layers
with Photoshop/ELM blend modes (``normal``, ``add``, ``screen``, ``multiply``, ``max``, ``mask``),
zone targeting, and audio-stem routing (``full``, ``percussive``, ``harmonic``, ``vocals``, etc.).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .audio import AudioFrame
from .config import BlendMode, FixtureConfig, LayerConfig, default_layers
from .mapping import FixtureGeometry, GrayCodeMapper, PixelLocator, build_fixture_geometry
from .media import MediaCanvasEngine
from .palettes import PALETTES, PaletteBlender

# Re-export geometry primitives for backwards compatibility with v2 imports
__all__ = [
    "PROGRAMS",
    "PROGRAM_MAP",
    "ProgramSpec",
    "FixtureGeometry",
    "PerformanceState",
    "VisualRenderer",
    "build_fixture_geometry",
    "blend_rgb",
]


@dataclass(frozen=True)
class ProgramSpec:
    id: str
    name: str
    category: str
    description: str
    default_palette: str
    ledfx_scene_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "default_palette": self.default_palette,
            "ledfx_scene_hint": self.ledfx_scene_hint,
        }


PROGRAMS: tuple[ProgramSpec, ...] = (
    ProgramSpec(
        id="abyssal_aurora",
        name="Abyssal Aurora",
        category="Hypnotic",
        description="Domain-warped 3D luminous ribbons breathing with sub-bass & sparkling high dust",
        default_palette="biolume",
        ledfx_scene_hint="prism-abyssal",
    ),
    ProgramSpec(
        id="plasma_cathedral",
        name="Plasma Cathedral",
        category="Kinetic",
        description="3D standing-wave harmonic interference with kick-launched spherical shockwaves",
        default_palette="solar_flare",
        ledfx_scene_hint="prism-solar-drop",
    ),
    ProgramSpec(
        id="kinetic_embers",
        name="Kinetic Embers",
        category="Organic",
        description="Incandescent rising spark field ejected from stage floor on drum transients",
        default_palette="dune_gold",
        ledfx_scene_hint="prism-kinetic-scroll",
    ),
    ProgramSpec(
        id="prism_pendulum",
        name="Prism Pendulum",
        category="Hypnotic",
        description="Coupled BPM-locked pendulum wave braids that converge and refract every 4 bars",
        default_palette="glacier",
        ledfx_scene_hint="prism-afterglow",
    ),
    ProgramSpec(
        id="sub_horizon",
        name="Sub Horizon",
        category="Bass",
        description="Symmetrical molten bass core expanding outward through crystalline mid caustics",
        default_palette="infrared",
        ledfx_scene_hint="prism-sub-horizon",
    ),
    ProgramSpec(
        id="neural_pulse",
        name="Neural Pulse",
        category="Kinetic",
        description="Synaptic light packets racing sequentially across fixtures & firing on beats",
        default_palette="acid_citrus",
        ledfx_scene_hint="prism-kinetic-scroll",
    ),
    ProgramSpec(
        id="velvet_strobe",
        name="Velvet Strobe",
        category="Club",
        description="Architectural sculpted sweeps, rhythmic shutters & tension-building risers",
        default_palette="monolith",
        ledfx_scene_hint="prism-velvet-strobe",
    ),
    ProgramSpec(
        id="solar_corona",
        name="Solar Corona",
        category="Drop",
        description="Rotating eclipse flares & turbulent solar arcs driven by spectral centroid",
        default_palette="ultraviolet",
        ledfx_scene_hint="prism-solar-drop",
    ),
)

PROGRAM_MAP: dict[str, ProgramSpec] = {p.id: p for p in PROGRAMS}


def blend_rgb(base: np.ndarray, top: np.ndarray, mode: BlendMode, opacity: float) -> np.ndarray:
    """Composite two `(N, 3)` float32 RGB buffers (0..255) using ELM-style blend modes."""
    op = float(np.clip(opacity, 0.0, 1.0))
    if op <= 1e-4:
        return base

    if mode == "add":
        return np.clip(base + top * op, 0.0, 255.0)
    if mode == "screen":
        b = base / 255.0
        t = (top * op) / 255.0
        return np.clip((1.0 - (1.0 - b) * (1.0 - t)) * 255.0, 0.0, 255.0)
    if mode == "multiply":
        mul = (base * (top / 255.0))
        return np.clip(base * (1.0 - op) + mul * op, 0.0, 255.0)
    if mode == "max":
        return np.maximum(base, top * op)
    if mode == "mask":
        # Luminance of `top` gates `base` (great for rhythmic architectural shutters & zone stencils!)
        luma = np.clip(np.mean(top, axis=1, keepdims=True) / 255.0, 0.0, 1.0)
        return np.clip(base * ((1.0 - op) + op * luma), 0.0, 255.0)
    # normal alpha blend
    return np.clip(base * (1.0 - op) + top * op, 0.0, 255.0)


def _apply_hue_shift(rgb: np.ndarray, degrees: float) -> np.ndarray:
    """Fast vectorized Rodrigues hue rotation in RGB space (0..255 float32)."""
    if abs(degrees) < 0.5:
        return rgb
    rad = math.radians(degrees)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    k = 1.0 / 3.0
    sqrt_k = math.sqrt(k)
    m = np.array(
        [
            [cos_a + (1.0 - cos_a) * k, k * (1.0 - cos_a) - sqrt_k * sin_a, k * (1.0 - cos_a) + sqrt_k * sin_a],
            [k * (1.0 - cos_a) + sqrt_k * sin_a, cos_a + k * (1.0 - cos_a), k * (1.0 - cos_a) - sqrt_k * sin_a],
            [k * (1.0 - cos_a) - sqrt_k * sin_a, k * (1.0 - cos_a) + sqrt_k * sin_a, cos_a + k * (1.0 - cos_a)],
        ],
        dtype=np.float32,
    )
    return np.clip(rgb @ m.T, 0.0, 255.0)


@dataclass
class PerformanceState:
    """Live VJ deck controls modified by phone UI, MIDI, OSC, DMX-In, or AI Director."""

    program: str = "abyssal_aurora"
    palette: str = "solar_flare"
    brightness: float = 0.92
    speed: float = 0.55  # 0..1 (XY pad X)
    reactivity: float = 0.72  # 0..1 (XY pad Y)
    trail: float = 0.45  # temporal persistence 0..0.88
    symmetry: bool = True
    gamma: float = 1.9
    auto_vj: bool = True
    auto_aggression: float = 0.55
    hue_shift: float = 0.0  # -180..180 deg live or chromagram-driven tint shift

    # Tactile FX states (momentary or latched)
    blackout: bool = False
    freeze: bool = False
    strobe: bool = False
    blinder: bool = False


class VisualRenderer:
    """High-FPS ELM multi-layer 2D/3D spatial renderer with trails, crossfades, shaders, & live FX."""

    def __init__(
        self,
        fixtures: list[FixtureConfig],
        state: PerformanceState | None = None,
        layers: list[LayerConfig] | None = None,
    ) -> None:
        self.state = state or PerformanceState()
        self.palette = PaletteBlender(self.state.palette)
        self.media = MediaCanvasEngine(width=64, height=64)
        self.locator = PixelLocator()
        self.gray_mapper = GrayCodeMapper()

        self._geoms: dict[str, FixtureGeometry] = {}
        self._trails: dict[str, np.ndarray] = {}
        self._frozen_frames: dict[str, np.ndarray] = {}
        self._layer_palettes: dict[str, PaletteBlender] = {}
        self._layers: list[LayerConfig] = list(layers) if layers else default_layers()
        self._sync_base_layer_from_state()

        self._prev_program: str = self.state.program
        self._crossfade: float = 1.0
        self._phase: float = 0.0
        self._tick: int = 0

        # Active shockwave rings & transient flash envelopes
        self._shockwaves: list[dict[str, float]] = []
        self._blinder_env: float = 0.0
        self._drop_flash_env: float = 0.0
        self._ember_seeds: np.ndarray = np.linspace(0.0, 1.0, 28, dtype=np.float32)
        self._ember_pos: np.ndarray = np.random.default_rng(42).uniform(0.0, 1.0, size=28).astype(np.float32)
        self._ember_vel: np.ndarray = np.random.default_rng(43).uniform(0.18, 0.65, size=28).astype(np.float32)
        self._ember_life: np.ndarray = np.random.default_rng(44).uniform(0.2, 1.0, size=28).astype(np.float32)
        self._rng = np.random.default_rng(2026)

        self.set_fixtures(fixtures)

    @property
    def layers(self) -> list[LayerConfig]:
        return self._layers

    def set_layers(self, layers: list[LayerConfig]) -> None:
        self._layers = list(layers) if layers else default_layers()
        # Keep master program synced with layer 0 if layer 0 is a program layer
        if self._layers and self._layers[0].source_type == "program" and self._layers[0].program in PROGRAM_MAP:
            self.state.program = self._layers[0].program

    def update_layer(self, layer_id: str, patch: dict[str, Any]) -> LayerConfig | None:
        for idx, layer in enumerate(self._layers):
            if layer.id == layer_id:
                merged = layer.model_dump()
                merged.update({k: v for k, v in patch.items() if k in merged})
                updated = LayerConfig.model_validate(merged)
                self._layers[idx] = updated
                if idx == 0 and updated.source_type == "program" and updated.program in PROGRAM_MAP:
                    self.state.program = updated.program
                return updated
        return None

    def _sync_base_layer_from_state(self) -> None:
        if self._layers and self._layers[0].id == "layer-base":
            self._layers[0].program = self.state.program

    def set_fixtures(self, fixtures: list[FixtureConfig]) -> None:
        new_geoms: dict[str, FixtureGeometry] = {}
        for idx, fx in enumerate(fixtures):
            new_geoms[fx.id] = build_fixture_geometry(fx, idx)
            if fx.id not in self._trails or self._trails[fx.id].shape != (fx.led_count, 3):
                self._trails[fx.id] = np.zeros((fx.led_count, 3), dtype=np.float32)
        self._geoms = new_geoms

    def get_geometries_preview(self, max_samples: int = 64) -> dict[str, list[list[float]]]:
        """Return compact 3D preview coordinates for every fixture for the ELM Stage Canvas."""
        return {fid: g.sample_points_preview(max_samples=max_samples) for fid, g in self._geoms.items()}

    def set_program(self, program_id: str, *, snap: bool = False) -> bool:
        if program_id not in PROGRAM_MAP:
            return False
        if program_id == self.state.program:
            self._sync_base_layer_from_state()
            return True
        self._prev_program = self.state.program
        self.state.program = program_id
        self._crossfade = 1.0 if snap else 0.0
        self._sync_base_layer_from_state()
        return True

    def set_palette(self, palette_id: str, *, instant: bool = False) -> bool:
        if self.palette.set_palette(palette_id, instant=instant):
            self.state.palette = palette_id
            return True
        return False

    def trigger_shockwave(self, strength: float = 1.0, speed: float = 1.65) -> None:
        self._shockwaves.append({"radius": 0.0, "strength": float(strength), "speed": float(speed)})
        if len(self._shockwaves) > 6:
            self._shockwaves.pop(0)

    def trigger_drop_hit(self) -> None:
        """Fire an explosive incandescent drop impact + outward 3D spherical shockwave."""
        self._drop_flash_env = 1.0
        self.trigger_shockwave(strength=1.25, speed=2.1)

    def _get_layer_palette(self, layer: LayerConfig, dt: float) -> PaletteBlender:
        if not layer.palette or layer.palette not in PALETTES:
            return self.palette
        pb = self._layer_palettes.get(layer.id)
        if pb is None:
            pb = PaletteBlender(layer.palette)
            self._layer_palettes[layer.id] = pb
        elif pb.target_id != layer.palette:
            pb.set_palette(layer.palette)
        pb.step(dt)
        return pb

    @staticmethod
    def _matches_zones(geom: FixtureGeometry, layer_zones: list[str]) -> bool:
        if not layer_zones or "all" in layer_zones:
            return True
        want = {z.strip().lower() for z in layer_zones if z}
        return any(gz in want for gz in geom.zones)

    def render(self, audio: AudioFrame, dt: float) -> dict[str, np.ndarray]:
        """Render one complete multi-layer, multi-fixture RGB888 frame for every fixture."""
        self._tick += 1
        self.palette.step(dt)
        self.media.begin_frame(self._tick, dt)

        speed_mult = 0.25 + 2.4 * float(self.state.speed)
        react = float(self.state.reactivity)
        self._phase += dt * speed_mult * (1.0 + 0.45 * react * audio.rms)

        if self._crossfade < 1.0:
            self._crossfade = min(1.0, self._crossfade + dt / 0.65)

        if audio.beat and (audio.sub > 0.28 or audio.kick > 0.55):
            self.trigger_shockwave(strength=0.65 + 0.55 * max(audio.sub, audio.kick) * react, speed=1.35 + 0.9 * self.state.speed)

        alive_waves: list[dict[str, float]] = []
        for wave in self._shockwaves:
            wave["radius"] += dt * wave["speed"]
            wave["strength"] *= math.exp(-dt * 1.45)
            if wave["radius"] < 2.6 and wave["strength"] > 0.04:
                alive_waves.append(wave)
        self._shockwaves = alive_waves

        self._step_embers(audio, dt, speed_mult, react)

        if self.state.blinder:
            self._blinder_env = min(1.0, self._blinder_env + dt * 11.0)
        else:
            self._blinder_env *= math.exp(-dt * 4.5)
        self._drop_flash_env *= math.exp(-dt * 4.2)

        strobe_gate = 0.0
        if self.state.strobe:
            sub_phase = (audio.beat_phase * 4.0) % 1.0
            strobe_gate = 1.0 if sub_phase < 0.24 else 0.0

        # Handle Freeze latch cleanly
        if self.state.freeze and self._frozen_frames:
            out_frozen: dict[str, np.ndarray] = {}
            for fid, geom in self._geoms.items():
                if self.state.blackout:
                    out_frozen[fid] = np.zeros((geom.led_count, 3), dtype=np.uint8)
                else:
                    out_frozen[fid] = self._frozen_frames.get(
                        fid, np.zeros((geom.led_count, 3), dtype=np.uint8)
                    ).copy()
            out_frozen = self.locator.apply(out_frozen, dt)
            return self.gray_mapper.apply(out_frozen)

        # Precompute per-stem AudioFrame views once per frame
        stem_cache: dict[str, AudioFrame] = {"full": audio}
        active_layers: list[tuple[LayerConfig, PaletteBlender, AudioFrame]] = []
        for idx, layer in enumerate(self._layers):
            if not layer.enabled or layer.opacity <= 1e-4:
                continue
            if layer.audio_stem not in stem_cache:
                stem_cache[layer.audio_stem] = audio.stem_view(layer.audio_stem)
            pb = self._get_layer_palette(layer, dt)
            active_layers.append((layer, pb, stem_cache[layer.audio_stem]))

        out: dict[str, np.ndarray] = {}
        brightness = 0.0 if self.state.blackout else float(np.clip(self.state.brightness, 0.0, 1.0))
        trail_keep = float(np.clip(self.state.trail, 0.0, 0.88)) ** (dt * 60.0)
        gamma = float(np.clip(self.state.gamma, 1.0, 2.8))
        hue_shift = float(self.state.hue_shift)

        for fid, geom in self._geoms.items():
            comp = np.zeros((geom.led_count, 3), dtype=np.float32)

            for layer_idx, (layer, pb, stem_audio) in enumerate(active_layers):
                if not self._matches_zones(geom, layer.zones):
                    continue
                layer_react = float(np.clip(react * layer.reactivity_mult, 0.0, 1.5))
                layer_phase = self._phase * float(layer.speed_mult)

                if layer.source_type in ("canvas", "media"):
                    layer_rgb = self.media.render_for_fixture(
                        source_type=layer.source_type,
                        shader_id=layer.canvas_shader,
                        media_id=layer.media_id,
                        geom=geom,
                        audio=stem_audio,
                        palette=pb,
                        phase=layer_phase,
                        react=layer_react,
                        symmetry=self.state.symmetry,
                    )
                else:
                    prog_id = layer.program if layer.program in PROGRAM_MAP else self.state.program
                    layer_rgb = self._render_program(prog_id, geom, stem_audio, layer_react, pb, layer_phase)
                    # Smooth program crossfade on the primary base layer
                    if layer_idx == 0 and self._crossfade < 1.0 and self._prev_program != self.state.program:
                        prev_rgb = self._render_program(self._prev_program, geom, stem_audio, layer_react, pb, layer_phase)
                        s = self._crossfade * self._crossfade * (3.0 - 2.0 * self._crossfade)
                        layer_rgb = (1.0 - s) * prev_rgb + s * layer_rgb

                comp = blend_rgb(comp, layer_rgb, layer.blend_mode, layer.opacity)

            # Subtle temporal persistence / trail smoothing
            prev_trail = self._trails.get(fid)
            if prev_trail is None or prev_trail.shape != comp.shape:
                prev_trail = comp.copy()
            blended = np.maximum(comp, prev_trail * trail_keep)
            blended = 0.72 * blended + 0.28 * (prev_trail * trail_keep + comp * (1.0 - trail_keep))
            self._trails[fid] = blended

            frame = blended.copy()
            if abs(hue_shift) >= 0.5:
                frame = _apply_hue_shift(frame, hue_shift)

            if self._drop_flash_env > 0.02:
                warm_white = np.array([255.0, 238.0, 208.0], dtype=np.float32)
                frame = frame * (1.0 - 0.75 * self._drop_flash_env) + warm_white * (0.95 * self._drop_flash_env)

            if self._blinder_env > 0.02:
                tungsten = np.array([255.0, 214.0, 146.0], dtype=np.float32)
                frame = np.clip(frame * (1.0 - 0.85 * self._blinder_env) + tungsten * self._blinder_env, 0.0, 255.0)

            if self.state.strobe:
                if strobe_gate > 0.5:
                    frame = np.full_like(frame, np.array([245.0, 250.0, 255.0], dtype=np.float32))
                else:
                    frame = frame * 0.08

            norm = np.clip((frame / 255.0) * brightness, 0.0, 1.0)
            if gamma != 1.0:
                norm = np.power(norm, gamma)
            out[fid] = np.clip(norm * 255.0 + 0.5, 0, 255).astype(np.uint8)

        if not self.state.freeze:
            self._frozen_frames = {k: v.copy() for k, v in out.items()}

        # Apply interactive Pixel Locator & Camera Gray-Code calibration overrides last
        out = self.locator.apply(out, dt)
        out = self.gray_mapper.apply(out)
        return out

    def _step_embers(self, audio: AudioFrame, dt: float, speed_mult: float, react: float) -> None:
        self._ember_pos += self._ember_vel * dt * (0.55 + 0.55 * speed_mult)
        self._ember_life -= dt * 0.42
        respawn = (self._ember_pos > 1.25) | (self._ember_life <= 0.0)
        if audio.beat and audio.bass > 0.25:
            burst = self._rng.random(self._ember_pos.shape) < (0.35 + 0.4 * react)
            respawn = respawn | burst
        count = int(np.sum(respawn))
        if count > 0:
            self._ember_pos[respawn] = self._rng.uniform(-0.1, 0.22, size=count).astype(np.float32)
            self._ember_vel[respawn] = self._rng.uniform(0.32, 1.15, size=count).astype(np.float32) * (0.7 + 0.7 * audio.rms)
            self._ember_life[respawn] = self._rng.uniform(0.55, 1.15, size=count).astype(np.float32)

    def _render_program(
        self,
        program_id: str,
        geom: FixtureGeometry,
        audio: AudioFrame,
        react: float,
        palette: PaletteBlender,
        t: float,
    ) -> np.ndarray:
        x = np.abs(geom.x) if self.state.symmetry else geom.x
        y = geom.y
        z = geom.z
        r = geom.r3d
        u = geom.d if self.state.symmetry else geom.u

        if program_id == "abyssal_aurora":
            warp = np.sin(x * 3.2 - t * 0.9 + np.cos(y * 2.6 + z * 2.4 + t * 0.55))
            ribbon1 = 0.5 + 0.5 * np.sin(y * 3.8 + z * 1.8 + warp * 1.9 - t * 1.15)
            ribbon2 = 0.5 + 0.5 * np.cos(x * 4.5 - y * 2.1 + z * 2.8 + t * 0.78)
            core = np.exp(-((r - 0.15) ** 2) / (0.42 + 0.55 * audio.sub * react))
            shimmer = (0.5 + 0.5 * np.sin(u * 29.0 + t * 4.6)) ** 4 * audio.high * react * 0.75
            val = np.clip(0.24 + 0.48 * (ribbon1 * 0.65 + ribbon2 * 0.35) + 0.36 * core * (0.45 + audio.bass * react) + shimmer, 0.0, 1.0)
            lum = np.clip(0.42 + 0.62 * (val ** 1.05) * (0.68 + 0.52 * audio.rms * react + 0.28 * audio.beat_pulse * react), 0.0, 1.2)
            return np.clip(palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "plasma_cathedral":
            w1 = np.sin(x * 5.2 + t * 1.65)
            w2 = np.sin(y * 4.8 - t * 1.35)
            w3 = np.sin((x + y + z * 1.4) * 3.7 + t * 1.1)
            field = 0.5 + 0.5 * np.sin((w1 + w2 + w3) * 1.15 + r * 2.4 - t * 0.9)
            shock = np.zeros_like(r)
            for wave in self._shockwaves:
                shock += np.exp(-((r - wave["radius"]) ** 2) / 0.025) * wave["strength"]
            shock = np.clip(shock, 0.0, 1.25)
            val = np.clip(0.18 + field * 0.68 + shock * 0.52, 0.0, 1.0)
            lum = np.clip(0.36 + 0.64 * field * (0.62 + 0.58 * audio.bass * react) + 0.85 * shock, 0.0, 1.25)
            return np.clip(palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "kinetic_embers":
            stage_h = np.clip((y + 0.75) / 1.55, 0.0, 1.0)
            dist = np.abs(stage_h[:, None] - self._ember_pos[None, :])
            px_phase = np.sin((x[:, None] + z[:, None] * 0.7) * 4.2 + self._ember_seeds[None, :] * 19.0)
            spread = 0.032 + 0.035 * audio.mid * react
            sparks = np.exp(-(dist ** 2) / (spread * spread)) * np.clip(0.55 + 0.45 * px_phase, 0.0, 1.0) * self._ember_life[None, :]
            heat = np.clip(np.sum(sparks, axis=1) * 0.48, 0.0, 1.0)
            bed = np.exp(-((stage_h) ** 2) / 0.09) * (0.35 + 0.75 * audio.sub * react)
            val = np.clip(heat * 0.88 + bed * 0.62, 0.0, 1.0)
            lum = np.clip(0.14 + 0.95 * val + 0.25 * audio.beat_pulse * react * bed, 0.0, 1.2)
            return np.clip(palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "prism_pendulum":
            beat_rad = (audio.phrase_bar + audio.bar_phase) * math.pi * 0.5
            freq = 1.0 + 0.35 * (geom.fixture_index + 1)
            braid1 = np.exp(-(((u - (0.5 + 0.44 * np.sin(beat_rad * 0.5 * freq + r * 1.4))) ** 2) / 0.018))
            braid2 = np.exp(-(((u - (0.5 + 0.44 * np.cos(beat_rad * 0.75 * freq - r * 1.2))) ** 2) / 0.024))
            caustic = 0.5 + 0.5 * np.sin(u * 9.0 + z * 3.0 + t * 1.8 - r * 3.0)
            energy = np.clip(braid1 + 0.72 * braid2 + 0.22 * caustic * (0.4 + audio.mid * react), 0.0, 1.0)
            color_idx = np.clip(0.22 + 0.58 * energy + 0.22 * audio.centroid, 0.0, 1.0)
            lum = np.clip(0.12 + 0.95 * energy * (0.68 + 0.45 * audio.rms * react + 0.25 * audio.beat_pulse), 0.0, 1.2)
            return np.clip(palette.sample(color_idx) * lum[:, None], 0.0, 255.0)

        if program_id == "sub_horizon":
            spec_idx = np.clip((u * 31.0).astype(np.int32), 0, 31)
            spec_val = audio.spectrum[spec_idx]
            bass_reach = 0.24 + 0.72 * np.clip(audio.sub * 0.7 + audio.bass * 0.5, 0.0, 1.0) * (0.5 + 0.65 * react)
            horizon = np.exp(-((r / max(0.18, bass_reach)) ** 2.4))
            caustic = np.clip(spec_val * (0.55 + 0.65 * react), 0.0, 1.0)
            ripple = 0.5 + 0.5 * np.sin(r * 10.0 - z * 4.0 - t * 2.6)
            val = np.clip(horizon * 0.82 + caustic * 0.42 + ripple * 0.14 * audio.high, 0.0, 1.0)
            lum = np.clip(0.10 + 0.92 * np.maximum(horizon, caustic * 0.82) * (0.75 + 0.35 * audio.beat_pulse), 0.0, 1.2)
            return np.clip(palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "neural_pulse":
            head1 = (t * 0.42 + geom.fixture_index * 0.19) % 1.0
            head2 = (1.0 - (t * 0.31 + geom.fixture_index * 0.27) % 1.0)
            d1 = np.minimum(np.abs(u - head1), 1.0 - np.abs(u - head1))
            d2 = np.minimum(np.abs(u - head2), 1.0 - np.abs(u - head2))
            width = 0.045 + 0.06 * audio.bass * react
            p1 = np.exp(-(d1 ** 2) / (width * width))
            p2 = np.exp(-(d2 ** 2) / ((width * 1.2) ** 2)) * (0.45 + 0.65 * audio.mid * react)
            synapse = np.clip(p1 + p2, 0.0, 1.0)
            nodes = (0.5 + 0.5 * np.cos(u * math.pi * 6.0)) ** 6 * audio.beat_pulse * react
            val = np.clip(0.2 + 0.72 * synapse + 0.35 * nodes, 0.0, 1.0)
            lum = np.clip(0.08 + 0.98 * np.maximum(synapse, nodes * 0.9), 0.0, 1.2)
            return np.clip(palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "velvet_strobe":
            beam_angle = t * 1.35 + audio.bar_phase * math.pi * 2.0
            beam = np.cos(geom.theta - beam_angle + z * 1.2)
            beam_mask = np.clip((beam - 0.15) / 0.85, 0.0, 1.0) ** 2.2
            gate = 0.22 + 0.78 * (audio.beat_pulse ** 0.65)
            bar_sweep = np.exp(-(((u - audio.beat_phase) ** 2) / 0.03))
            val = np.clip(0.25 + 0.55 * beam_mask + 0.38 * bar_sweep, 0.0, 1.0)
            lum = np.clip((0.18 + 0.88 * np.maximum(beam_mask * gate, bar_sweep * (0.4 + 0.7 * audio.high * react))), 0.0, 1.2)
            return np.clip(palette.sample(val) * lum[:, None], 0.0, 255.0)

        # solar_corona
        angle = geom.theta + t * 0.75 + 0.55 * np.sin(r * 3.5 + z * 2.0 - t * 1.1)
        flares = 0.5 + 0.5 * np.sin(angle * 3.0 + np.sin(r * 5.0 - t * 1.9))
        corona_ring = np.exp(-((r - (0.48 + 0.18 * audio.bass * react)) ** 2) / 0.065)
        turbulence = 0.5 + 0.5 * np.cos(x * 6.0 - y * 4.5 + z * 3.0 + t * 2.1)
        val = np.clip(0.18 + 0.52 * flares + 0.42 * corona_ring + 0.24 * turbulence * audio.centroid, 0.0, 1.0)
        lum = np.clip(0.20 + 0.82 * (0.55 * flares + 0.75 * corona_ring) * (0.65 + 0.5 * audio.rms * react + 0.3 * audio.beat_pulse), 0.0, 1.25)
        return np.clip(palette.sample(val) * lum[:, None], 0.0, 255.0)
