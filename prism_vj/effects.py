"""Spatial multi-fixture generative light engines & tactile live FX overlays.

Every pixel in every WLED fixture is evaluated in unified 2D stage coordinates ``(x, y)``
alongside its local strip parameter ``u`` so waves, aurora ribbons, harmonic plasma,
and particle shockwaves flow continuously across Dig2Go, Dig-Next-2, and custom nodes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .audio import AudioFrame
from .config import FixtureConfig
from .palettes import PaletteBlender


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
        description="Domain-warped luminous ribbons breathing with sub-bass & sparkling high dust",
        default_palette="biolume",
        ledfx_scene_hint="prism-abyssal",
    ),
    ProgramSpec(
        id="plasma_cathedral",
        name="Plasma Cathedral",
        category="Kinetic",
        description="Standing-wave harmonic interference with kick-launched radial shockwaves",
        default_palette="solar_flare",
        ledfx_scene_hint="prism-solar-drop",
    ),
    ProgramSpec(
        id="kinetic_embers",
        name="Kinetic Embers",
        category="Organic",
        description="Incandescent rising spark field ejected from center stage on drum transients",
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


@dataclass
class FixtureGeometry:
    """Precomputed vectorized spatial coordinates for a fixture's LEDs."""

    fixture_id: str
    led_count: int
    u: np.ndarray  # 0..1 along strip
    d: np.ndarray  # 0..1 distance from strip center
    x: np.ndarray  # stage X (-1.5..1.5)
    y: np.ndarray  # stage Y (-1.5..1.5)
    r: np.ndarray  # radial distance from stage center (0, 0)
    theta: np.ndarray  # polar angle around stage center (-pi..pi)
    fixture_index: int


def build_fixture_geometry(fixture: FixtureConfig, fixture_index: int) -> FixtureGeometry:
    """Project a fixture's LEDs into unified 2D stage space."""
    n = max(1, fixture.led_count)
    u = np.linspace(0.0, 1.0, n, dtype=np.float32)
    d = np.abs(2.0 * u - 1.0).astype(np.float32)

    half_len = float(fixture.length) * 0.5
    rad = math.radians(float(fixture.angle))
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    if fixture.shape == "ring":
        ang = u * (2.0 * math.pi) + rad
        radius = half_len
        x = fixture.x + radius * np.cos(ang)
        y = fixture.y + radius * np.sin(ang)
    elif fixture.shape == "arc":
        span = math.pi * 0.72
        ang = (u - 0.5) * span + math.pi * 0.5 + rad
        radius = half_len * 1.15
        x = fixture.x + radius * np.cos(ang)
        y = fixture.y - radius * 0.45 + radius * 0.55 * np.sin(ang)
    else:
        # bar, column, strip
        local = (u - 0.5) * 2.0 * half_len
        x = fixture.x + local * cos_a
        y = fixture.y + local * sin_a

    x = x.astype(np.float32)
    y = y.astype(np.float32)
    r = np.sqrt(x * x + y * y).astype(np.float32)
    theta = np.arctan2(y, x).astype(np.float32)
    return FixtureGeometry(
        fixture_id=fixture.id,
        led_count=n,
        u=u,
        d=d,
        x=x,
        y=y,
        r=r,
        theta=theta,
        fixture_index=fixture_index,
    )


@dataclass
class PerformanceState:
    """Live VJ deck controls modified by phone UI, OSC, or Auto-VJ conductor."""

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

    # Tactile FX states (momentary or latched)
    blackout: bool = False
    freeze: bool = False
    strobe: bool = False
    blinder: bool = False


class VisualRenderer:
    """High-FPS multi-fixture spatial renderer with trails, crossfades, and live performance FX."""

    def __init__(self, fixtures: list[FixtureConfig], state: PerformanceState | None = None) -> None:
        self.state = state or PerformanceState()
        self.palette = PaletteBlender(self.state.palette)
        self._geoms: dict[str, FixtureGeometry] = {}
        self._trails: dict[str, np.ndarray] = {}
        self._frozen_frames: dict[str, np.ndarray] = {}
        self._prev_program: str = self.state.program
        self._crossfade: float = 1.0
        self._phase: float = 0.0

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

    def set_fixtures(self, fixtures: list[FixtureConfig]) -> None:
        new_geoms: dict[str, FixtureGeometry] = {}
        for idx, fx in enumerate(fixtures):
            new_geoms[fx.id] = build_fixture_geometry(fx, idx)
            if fx.id not in self._trails or self._trails[fx.id].shape != (fx.led_count, 3):
                self._trails[fx.id] = np.zeros((fx.led_count, 3), dtype=np.float32)
        self._geoms = new_geoms

    def set_program(self, program_id: str, *, snap: bool = False) -> bool:
        if program_id not in PROGRAM_MAP:
            return False
        if program_id == self.state.program:
            return True
        self._prev_program = self.state.program
        self.state.program = program_id
        self._crossfade = 1.0 if snap else 0.0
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
        """Fire an explosive incandescent drop impact + outward shockwave."""
        self._drop_flash_env = 1.0
        self.trigger_shockwave(strength=1.25, speed=2.1)

    def render(self, audio: AudioFrame, dt: float) -> dict[str, np.ndarray]:
        """Render one complete multi-fixture RGB888 frame for every fixture."""
        self.palette.step(dt)

        # Advance continuous time phase scaled by speed & subtle audio push
        speed_mult = 0.25 + 2.4 * float(self.state.speed)
        react = float(self.state.reactivity)
        self._phase += dt * speed_mult * (1.0 + 0.45 * react * audio.rms)

        # Advance program crossfade
        if self._crossfade < 1.0:
            self._crossfade = min(1.0, self._crossfade + dt / 0.65)

        # Launch beat shockwaves
        if audio.beat and audio.sub > 0.28:
            self.trigger_shockwave(strength=0.65 + 0.55 * audio.sub * react, speed=1.35 + 0.9 * self.state.speed)

        # Update traveling shockwaves
        alive_waves: list[dict[str, float]] = []
        for wave in self._shockwaves:
            wave["radius"] += dt * wave["speed"]
            wave["strength"] *= math.exp(-dt * 1.45)
            if wave["radius"] < 2.4 and wave["strength"] > 0.04:
                alive_waves.append(wave)
        self._shockwaves = alive_waves

        # Update ember particles
        self._step_embers(audio, dt, speed_mult, react)

        # Update blinder & drop flash envelopes
        if self.state.blinder:
            self._blinder_env = min(1.0, self._blinder_env + dt * 11.0)
        else:
            self._blinder_env *= math.exp(-dt * 4.5)
        self._drop_flash_env *= math.exp(-dt * 4.2)

        # BPM-synced architectural strobe gate (1/16th note rhythm)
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
            return out_frozen

        out: dict[str, np.ndarray] = {}
        brightness = 0.0 if self.state.blackout else float(np.clip(self.state.brightness, 0.0, 1.0))
        trail_keep = float(np.clip(self.state.trail, 0.0, 0.88)) ** (dt * 60.0)
        gamma = float(np.clip(self.state.gamma, 1.0, 2.8))

        for fid, geom in self._geoms.items():
            rgb = self._render_program(self.state.program, geom, audio, react)
            if self._crossfade < 1.0 and self._prev_program != self.state.program:
                prev_rgb = self._render_program(self._prev_program, geom, audio, react)
                s = self._crossfade * self._crossfade * (3.0 - 2.0 * self._crossfade)
                rgb = (1.0 - s) * prev_rgb + s * rgb

            # Subtle temporal persistence / trail smoothing (makes LEDs feel liquid!)
            prev_trail = self._trails.get(fid)
            if prev_trail is None or prev_trail.shape != rgb.shape:
                prev_trail = rgb.copy()
            blended = np.maximum(rgb, prev_trail * trail_keep)
            # Add tiny low-pass smoothing so fast flashes still sparkle while trails melt cleanly
            blended = 0.72 * blended + 0.28 * (prev_trail * trail_keep + rgb * (1.0 - trail_keep))
            self._trails[fid] = blended

            frame = blended.copy()

            # Overlay drop shockwave flash
            if self._drop_flash_env > 0.02:
                warm_white = np.array([255.0, 238.0, 208.0], dtype=np.float32)
                frame = frame * (1.0 - 0.75 * self._drop_flash_env) + warm_white * (0.95 * self._drop_flash_env)

            # Overlay warm tungsten blinder wash
            if self._blinder_env > 0.02:
                tungsten = np.array([255.0, 214.0, 146.0], dtype=np.float32)
                frame = np.clip(frame * (1.0 - 0.85 * self._blinder_env) + tungsten * self._blinder_env, 0.0, 255.0)

            # Overlay crisp xenon strobe shutter
            if self.state.strobe:
                if strobe_gate > 0.5:
                    frame = np.full_like(frame, np.array([245.0, 250.0, 255.0], dtype=np.float32))
                else:
                    frame = frame * 0.08

            # Master brightness + perceptual gamma
            norm = np.clip((frame / 255.0) * brightness, 0.0, 1.0)
            if gamma != 1.0:
                norm = np.power(norm, gamma)
            u8 = np.clip(norm * 255.0 + 0.5, 0, 255).astype(np.uint8)
            out[fid] = u8

        if not self.state.freeze:
            self._frozen_frames = {k: v.copy() for k, v in out.items()}

        return out

    def _step_embers(self, audio: AudioFrame, dt: float, speed_mult: float, react: float) -> None:
        self._ember_pos += self._ember_vel * dt * (0.55 + 0.55 * speed_mult)
        self._ember_life -= dt * 0.42
        respawn = (self._ember_pos > 1.25) | (self._ember_life <= 0.0)
        if audio.beat and audio.bass > 0.25:
            # Burst extra sparks on drum hits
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
    ) -> np.ndarray:
        x = np.abs(geom.x) if self.state.symmetry else geom.x
        y = geom.y
        r = geom.r
        u = geom.d if self.state.symmetry else geom.u
        t = self._phase

        if program_id == "abyssal_aurora":
            # Multi-octave domain-warped ribbons + bioluminescent high shimmer
            warp = np.sin(x * 3.2 - t * 0.9 + np.cos(y * 2.6 + t * 0.55))
            ribbon1 = 0.5 + 0.5 * np.sin(y * 3.8 + warp * 1.9 - t * 1.15)
            ribbon2 = 0.5 + 0.5 * np.cos(x * 4.5 - y * 2.1 + t * 0.78)
            core = np.exp(-((r - 0.15) ** 2) / (0.42 + 0.55 * audio.sub * react))
            shimmer = (0.5 + 0.5 * np.sin(u * 29.0 + t * 4.6)) ** 4 * audio.high * react * 0.75
            val = np.clip(0.24 + 0.48 * (ribbon1 * 0.65 + ribbon2 * 0.35) + 0.36 * core * (0.45 + audio.bass * react) + shimmer, 0.0, 1.0)
            lum = np.clip(0.42 + 0.62 * (val ** 1.05) * (0.68 + 0.52 * audio.rms * react + 0.28 * audio.beat_pulse * react), 0.0, 1.2)
            return np.clip(self.palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "plasma_cathedral":
            # Harmonic interference + radial kick shockwaves
            w1 = np.sin(x * 5.2 + t * 1.65)
            w2 = np.sin(y * 4.8 - t * 1.35)
            w3 = np.sin((x + y) * 3.7 + t * 1.1)
            field = 0.5 + 0.5 * np.sin((w1 + w2 + w3) * 1.15 + r * 2.4 - t * 0.9)
            shock = np.zeros_like(r)
            for wave in self._shockwaves:
                shock += np.exp(-((r - wave["radius"]) ** 2) / 0.025) * wave["strength"]
            shock = np.clip(shock, 0.0, 1.25)
            val = np.clip(0.18 + field * 0.68 + shock * 0.52, 0.0, 1.0)
            lum = np.clip(0.36 + 0.64 * field * (0.62 + 0.58 * audio.bass * react) + 0.85 * shock, 0.0, 1.25)
            return np.clip(self.palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "kinetic_embers":
            # Particle-physics incandescent embers ascending across the entire rig
            stage_h = np.clip((y + 0.75) / 1.55, 0.0, 1.0)
            heat = np.zeros_like(stage_h)
            # Evaluate 28 ember particles in vectorized form
            dist = np.abs(stage_h[:, None] - self._ember_pos[None, :])
            # Offset horizontally per particle so different fixtures catch distinct sparks
            px_phase = np.sin(x[:, None] * 4.2 + self._ember_seeds[None, :] * 19.0)
            spread = 0.032 + 0.035 * audio.mid * react
            sparks = np.exp(-(dist ** 2) / (spread * spread)) * np.clip(0.55 + 0.45 * px_phase, 0.0, 1.0) * self._ember_life[None, :]
            heat = np.clip(np.sum(sparks, axis=1) * 0.48, 0.0, 1.0)
            bed = np.exp(-((stage_h) ** 2) / 0.09) * (0.35 + 0.75 * audio.sub * react)
            val = np.clip(heat * 0.88 + bed * 0.62, 0.0, 1.0)
            lum = np.clip(0.14 + 0.95 * val + 0.25 * audio.beat_pulse * react * bed, 0.0, 1.2)
            return np.clip(self.palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "prism_pendulum":
            # Coupled pendulum wave braids locked to BPM phrase
            # Frequencies slightly detuned per spatial X so the whole stage weaves in and out of phase
            beat_rad = (audio.phrase_bar + audio.bar_phase) * math.pi * 0.5
            freq = 1.0 + 0.35 * (geom.fixture_index + 1)
            braid1 = np.exp(-(((u - (0.5 + 0.44 * np.sin(beat_rad * 0.5 * freq + r * 1.4))) ** 2) / 0.018))
            braid2 = np.exp(-(((u - (0.5 + 0.44 * np.cos(beat_rad * 0.75 * freq - r * 1.2))) ** 2) / 0.024))
            caustic = 0.5 + 0.5 * np.sin(u * 9.0 + t * 1.8 - r * 3.0)
            energy = np.clip(braid1 + 0.72 * braid2 + 0.22 * caustic * (0.4 + audio.mid * react), 0.0, 1.0)
            color_idx = np.clip(0.22 + 0.58 * energy + 0.22 * audio.centroid, 0.0, 1.0)
            lum = np.clip(0.12 + 0.95 * energy * (0.68 + 0.45 * audio.rms * react + 0.25 * audio.beat_pulse), 0.0, 1.2)
            return np.clip(self.palette.sample(color_idx) * lum[:, None], 0.0, 255.0)

        if program_id == "sub_horizon":
            # Deep symmetrical bass core + crystalline spectrum reflection
            spec_idx = np.clip((u * 31.0).astype(np.int32), 0, 31)
            spec_val = audio.spectrum[spec_idx]
            bass_reach = 0.24 + 0.72 * np.clip(audio.sub * 0.7 + audio.bass * 0.5, 0.0, 1.0) * (0.5 + 0.65 * react)
            horizon = np.exp(-((r / max(0.18, bass_reach)) ** 2.4))
            caustic = np.clip(spec_val * (0.55 + 0.65 * react), 0.0, 1.0)
            ripple = 0.5 + 0.5 * np.sin(r * 10.0 - t * 2.6)
            val = np.clip(horizon * 0.82 + caustic * 0.42 + ripple * 0.14 * audio.high, 0.0, 1.0)
            lum = np.clip(0.10 + 0.92 * np.maximum(horizon, caustic * 0.82) * (0.75 + 0.35 * audio.beat_pulse), 0.0, 1.2)
            return np.clip(self.palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "neural_pulse":
            # Synaptic packets racing across fixtures and bifurcating on beat hits
            head1 = (t * 0.42 + geom.fixture_index * 0.19) % 1.0
            head2 = (1.0 - (t * 0.31 + geom.fixture_index * 0.27) % 1.0)
            # Circular distance on [0, 1]
            d1 = np.minimum(np.abs(u - head1), 1.0 - np.abs(u - head1))
            d2 = np.minimum(np.abs(u - head2), 1.0 - np.abs(u - head2))
            width = 0.045 + 0.06 * audio.bass * react
            p1 = np.exp(-(d1 ** 2) / (width * width))
            p2 = np.exp(-(d2 ** 2) / ((width * 1.2) ** 2)) * (0.45 + 0.65 * audio.mid * react)
            synapse = np.clip(p1 + p2, 0.0, 1.0)
            nodes = (0.5 + 0.5 * np.cos(u * math.pi * 6.0)) ** 6 * audio.beat_pulse * react
            val = np.clip(0.2 + 0.72 * synapse + 0.35 * nodes, 0.0, 1.0)
            lum = np.clip(0.08 + 0.98 * np.maximum(synapse, nodes * 0.9), 0.0, 1.2)
            return np.clip(self.palette.sample(val) * lum[:, None], 0.0, 255.0)

        if program_id == "velvet_strobe":
            # Sculpted architectural club beam sweeps + rhythmic beat shutter
            beam_angle = t * 1.35 + audio.bar_phase * math.pi * 2.0
            beam = np.cos(geom.theta - beam_angle)
            beam_mask = np.clip((beam - 0.15) / 0.85, 0.0, 1.0) ** 2.2
            gate = 0.22 + 0.78 * (audio.beat_pulse ** 0.65)
            bar_sweep = np.exp(-(((u - audio.beat_phase) ** 2) / 0.03))
            val = np.clip(0.25 + 0.55 * beam_mask + 0.38 * bar_sweep, 0.0, 1.0)
            lum = np.clip((0.18 + 0.88 * np.maximum(beam_mask * gate, bar_sweep * (0.4 + 0.7 * audio.high * react))), 0.0, 1.2)
            return np.clip(self.palette.sample(val) * lum[:, None], 0.0, 255.0)

        # solar_corona (default fallback)
        angle = geom.theta + t * 0.75 + 0.55 * np.sin(r * 3.5 - t * 1.1)
        flares = 0.5 + 0.5 * np.sin(angle * 3.0 + np.sin(r * 5.0 - t * 1.9))
        corona_ring = np.exp(-((r - (0.48 + 0.18 * audio.bass * react)) ** 2) / 0.065)
        turbulence = 0.5 + 0.5 * np.cos(x * 6.0 - y * 4.5 + t * 2.1)
        val = np.clip(0.18 + 0.52 * flares + 0.42 * corona_ring + 0.24 * turbulence * audio.centroid, 0.0, 1.0)
        lum = np.clip(0.20 + 0.82 * (0.55 * flares + 0.75 * corona_ring) * (0.65 + 0.5 * audio.rms * react + 0.3 * audio.beat_pulse), 0.0, 1.25)
        return np.clip(self.palette.sample(val) * lum[:, None], 0.0, 255.0)
