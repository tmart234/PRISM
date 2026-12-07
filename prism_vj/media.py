"""ELM-style 2D Procedural Shader Canvas & Image/Animated-GIF Media Sampler.

Renders lightweight 2D visual textures (`64x64` float32 RGB, ultra-fast on Radxa Zero 3W RK3566)
and bilinearly samples every fixture's `(x, y)` coordinates from the unified stage canvas.
Supports both built-in audio-reactive 2D shaders and user-uploaded images / animated GIFs.
"""

from __future__ import annotations

import base64
import io
import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .audio import AudioFrame
from .mapping import FixtureGeometry
from .palettes import PaletteBlender

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CanvasShaderSpec:
    id: str
    name: str
    category: str
    description: str

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
        }


CANVAS_SHADERS: tuple[CanvasShaderSpec, ...] = (
    CanvasShaderSpec(
        id="shader_tunnel",
        name="Hyper Tunnel",
        category="2D Shader",
        description="Infinite polar warp tunnel accelerating on kicks & spiraling with tempo",
    ),
    CanvasShaderSpec(
        id="shader_laser_fans",
        name="Laser Fans",
        category="2D Shader",
        description="Architectural sweeping club laser fans slicing across wings & overhead arches",
    ),
    CanvasShaderSpec(
        id="shader_voronoi_caustics",
        name="Liquid Caustics",
        category="2D Shader",
        description="Refractive underwater light caustics pulsing gently with harmonic mid-bands",
    ),
    CanvasShaderSpec(
        id="shader_plasma_grid",
        name="Cyber Matrix",
        category="2D Shader",
        description="Orthogonal scanline & interference grid built for 2D LED matrices and trusses",
    ),
    CanvasShaderSpec(
        id="shader_kaleidoscope",
        name="Prism Mandala",
        category="2D Shader",
        description="6-fold mirrored kaleidoscope petals rotating smoothly to bar phase",
    ),
    CanvasShaderSpec(
        id="shader_liquid_metal",
        name="Chrome Ripples",
        category="2D Shader",
        description="High-contrast specular interference waves reacting to hi-hats & spectral centroid",
    ),
)

CANVAS_SHADER_MAP: dict[str, CanvasShaderSpec] = {s.id: s for s in CANVAS_SHADERS}


@dataclass
class MediaClip:
    """Decoded in-memory image or animated GIF resized to the stage canvas."""

    id: str
    name: str
    frames: list[np.ndarray]  # list of (H, W, 3) float32 arrays in 0..255
    frame_durations: list[float]  # seconds per frame
    width: int
    height: int
    raw_bytes: bytes | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "frame_count": len(self.frames),
            "width": self.width,
            "height": self.height,
        }


class MediaCanvasEngine:
    """2D virtual canvas renderer + uploaded image/GIF player + bilinear pixel-map sampler."""

    def __init__(self, width: int = 64, height: int = 64) -> None:
        self.width = width
        self.height = height
        self._clips: dict[str, MediaClip] = {}
        self._clip_time: float = 0.0

        # Precompute normalized 2D canvas coordinate grid (-1.2..1.2)
        xs = np.linspace(-1.2, 1.2, width, dtype=np.float32)
        ys = np.linspace(1.2, -1.2, height, dtype=np.float32)  # +Y = top of stage
        self._gx, self._gy = np.meshgrid(xs, ys)
        self._gr = np.sqrt(self._gx * self._gx + self._gy * self._gy) + 1e-5
        self._gtheta = np.arctan2(self._gy, self._gx)

        # Cache per-tick rendered shader canvases so multiple fixtures sample the same texture once
        self._tick_id: int = -1
        self._canvas_cache: dict[str, np.ndarray] = {}

    def begin_frame(self, tick_id: int, dt: float) -> None:
        self._tick_id = tick_id
        self._canvas_cache.clear()
        self._clip_time += dt

    def list_clips(self) -> list[dict[str, Any]]:
        return [c.to_dict() for c in self._clips.values()]

    def iter_clips(self) -> list[MediaClip]:
        return list(self._clips.values())

    def delete_clip(self, clip_id: str) -> bool:
        return self._clips.pop(clip_id, None) is not None

    def load_image_bytes(self, clip_id: str, name: str, raw_bytes: bytes) -> MediaClip:
        """Decode PNG/JPEG/WEBP/GIF bytes via Pillow into an animated canvas MediaClip."""
        try:
            from PIL import Image, ImageSequence  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("Pillow is required for image/GIF media uploads (`pip install pillow`)") from exc

        img = Image.open(io.BytesIO(raw_bytes))
        frames: list[np.ndarray] = []
        durations: list[float] = []
        max_frames = 96  # Keeps Radxa Zero 3W RAM tiny even for large GIFs

        for idx, frame in enumerate(ImageSequence.Iterator(img)):
            if idx >= max_frames:
                break
            rgb = frame.convert("RGB").resize((self.width, self.height), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32)
            frames.append(arr)
            dur_ms = frame.info.get("duration", 60)
            durations.append(max(0.02, float(dur_ms) / 1000.0))

        if not frames:
            raise ValueError("Uploaded media contained no readable image frames")

        clip = MediaClip(
            id=clip_id,
            name=name,
            frames=frames,
            frame_durations=durations,
            width=self.width,
            height=self.height,
            raw_bytes=raw_bytes,
        )
        self._clips[clip_id] = clip
        return clip

    def load_base64_media(self, clip_id: str, name: str, data_b64: str) -> MediaClip:
        """Load a raw or data-URI base64 encoded image/GIF."""
        payload = data_b64.split(",", 1)[-1]
        raw = base64.b64decode(payload)
        return self.load_image_bytes(clip_id, name, raw)

    def _render_shader_canvas(
        self,
        shader_id: str,
        audio: AudioFrame,
        palette: PaletteBlender,
        phase: float,
        react: float,
        symmetry: bool,
    ) -> np.ndarray:
        cache_key = f"{shader_id}:{palette.target_id}:{symmetry}:{round(react, 2)}"
        cached = self._canvas_cache.get(cache_key)
        if cached is not None:
            return cached

        x = np.abs(self._gx) if symmetry else self._gx
        y = self._gy
        r = self._gr
        th = self._gtheta
        t = phase

        if shader_id == "shader_tunnel":
            inv_r = 1.0 / (r + 0.18)
            rings = 0.5 + 0.5 * np.sin(inv_r * 3.8 - t * 3.2 - audio.beat_pulse * 1.4 * react)
            spokes = 0.5 + 0.5 * np.cos(th * 6.0 + inv_r * 1.2 + t * 0.9)
            val = np.clip(0.16 + 0.58 * rings + 0.34 * spokes * (0.4 + audio.mid * react), 0.0, 1.0)
            lum = np.clip((0.28 + 0.85 * rings * (0.65 + 0.5 * audio.bass * react)) * np.clip(r * 1.4, 0.2, 1.0), 0.0, 1.2)
        elif shader_id == "shader_laser_fans":
            fan_a = th + math.sin(t * 0.9) * 1.2 + audio.bar_phase * math.pi * 2.0
            beams = np.power(np.clip(np.cos(fan_a * 4.0), 0.0, 1.0), 6.0)
            sweep = np.exp(-((y - math.sin(t * 1.7) * 0.85) ** 2) / (0.04 + 0.06 * audio.percussive * react))
            gate = 0.25 + 0.75 * (0.45 * audio.beat_pulse + 0.55 * max(audio.kick, audio.snare, audio.percussive))
            val = np.clip(0.22 + 0.72 * np.maximum(beams, sweep * 0.85), 0.0, 1.0)
            lum = np.clip(np.maximum(beams * gate * 1.15, sweep * (0.35 + 0.75 * audio.high * react)), 0.0, 1.25)
        elif shader_id == "shader_voronoi_caustics":
            c1 = np.sin(x * 4.5 + np.cos(y * 3.8 + t * 0.9) * 1.6 + t * 0.7)
            c2 = np.cos(y * 5.2 - np.sin(x * 4.1 - t * 1.1) * 1.5 - t * 0.8)
            ridge = 1.0 - np.abs(c1 + c2) * 0.5
            caustic = np.power(np.clip(ridge, 0.0, 1.0), 2.6)
            val = np.clip(0.18 + 0.82 * caustic, 0.0, 1.0)
            lum = np.clip(0.22 + 0.95 * caustic * (0.58 + 0.55 * audio.harmonic * react + 0.25 * audio.mid), 0.0, 1.2)
        elif shader_id == "shader_plasma_grid":
            gx = np.power(0.5 + 0.5 * np.cos(x * 11.0 + t * 2.2), 5.0)
            gy = np.power(0.5 + 0.5 * np.cos(y * 11.0 - t * 1.8), 5.0)
            scan = np.exp(-(((y + 1.1 - ((t * 0.75) % 2.2)) ** 2) / 0.05))
            grid = np.clip(gx + gy + scan * (0.5 + 0.6 * audio.beat_pulse * react), 0.0, 1.0)
            val = np.clip(0.2 + 0.78 * grid, 0.0, 1.0)
            lum = np.clip(0.12 + 1.05 * grid * (0.62 + 0.5 * audio.rms * react), 0.0, 1.2)
        elif shader_id == "shader_kaleidoscope":
            # 6-fold angular mirror symmetry
            fold = np.abs(((th + math.pi) % (math.pi / 3.0)) - (math.pi / 6.0))
            kx = r * np.cos(fold)
            ky = r * np.sin(fold)
            petals = 0.5 + 0.5 * np.sin(kx * 7.5 - t * 1.9 + np.cos(ky * 9.0 + t * 1.2))
            ring = np.exp(-((r - (0.35 + 0.35 * audio.bass * react)) ** 2) / 0.08)
            val = np.clip(0.15 + 0.62 * petals + 0.35 * ring, 0.0, 1.0)
            lum = np.clip(0.20 + 0.92 * np.maximum(petals * 0.85, ring) * (0.65 + 0.45 * audio.rms * react), 0.0, 1.2)
        else:
            # shader_liquid_metal
            w = np.sin(x * 6.0 + t * 2.0) * np.cos(y * 5.0 - t * 1.5) + np.sin(r * 8.0 - t * 2.8)
            spec = np.power(0.5 + 0.5 * np.sin(w * 2.4 + audio.centroid * 3.0), 3.0)
            val = np.clip(0.12 + 0.88 * spec, 0.0, 1.0)
            lum = np.clip(0.16 + 1.05 * spec * (0.55 + 0.65 * max(audio.high, audio.rms) * react), 0.0, 1.25)

        flat_rgb = palette.sample(val.reshape(-1)).reshape(self.height, self.width, 3)
        canvas = np.clip(flat_rgb * lum[:, :, None], 0.0, 255.0).astype(np.float32)
        self._canvas_cache[cache_key] = canvas
        return canvas

    def _render_media_canvas(self, media_id: str | None, audio: AudioFrame, react: float) -> np.ndarray | None:
        if not media_id or media_id not in self._clips:
            return None
        clip = self._clips[media_id]
        if len(clip.frames) == 1:
            frame = clip.frames[0]
        else:
            total_dur = max(0.05, sum(clip.frame_durations))
            t_mod = self._clip_time % total_dur
            acc = 0.0
            chosen = clip.frames[0]
            for f, dur in zip(clip.frames, clip.frame_durations):
                acc += dur
                if t_mod <= acc:
                    chosen = f
                    break
            frame = chosen
        pulse = 0.72 + 0.48 * audio.rms * react + 0.22 * audio.beat_pulse * react
        return np.clip(frame * pulse, 0.0, 255.0).astype(np.float32)

    def sample_geometry(self, canvas: np.ndarray, geom: FixtureGeometry) -> np.ndarray:
        """Bilinearly sample a `(H, W, 3)` 2D stage canvas at every LED's `(x, y)` coordinate."""
        h, w, _ = canvas.shape
        # Map stage coordinates [-1.2, 1.2] -> pixel indices [0, W-1] and [H-1, 0]
        fx = np.clip((geom.x + 1.2) / 2.4, 0.0, 1.0) * (w - 1)
        fy = np.clip((1.2 - geom.y) / 2.4, 0.0, 1.0) * (h - 1)

        x0 = np.floor(fx).astype(np.int32)
        y0 = np.floor(fy).astype(np.int32)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)

        dx = (fx - x0)[:, None]
        dy = (fy - y0)[:, None]

        c00 = canvas[y0, x0]
        c10 = canvas[y0, x1]
        c01 = canvas[y1, x0]
        c11 = canvas[y1, x1]

        top = c00 * (1.0 - dx) + c10 * dx
        bot = c01 * (1.0 - dx) + c11 * dx
        return (top * (1.0 - dy) + bot * dy).astype(np.float32)

    def render_for_fixture(
        self,
        *,
        source_type: str,
        shader_id: str,
        media_id: str | None,
        geom: FixtureGeometry,
        audio: AudioFrame,
        palette: PaletteBlender,
        phase: float,
        react: float,
        symmetry: bool,
    ) -> np.ndarray:
        if source_type == "media":
            canvas = self._render_media_canvas(media_id, audio, react)
            if canvas is None:
                canvas = self._render_shader_canvas(shader_id, audio, palette, phase, react, symmetry)
        else:
            canvas = self._render_shader_canvas(shader_id, audio, palette, phase, react, symmetry)
        return self.sample_geometry(canvas, geom)
