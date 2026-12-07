"""2D / 3D ELM spatial pixel mapping, interactive Pixel-Walk Locator, and Camera Gray-Code Auto-Mapper.

Supports:
- Classic 1D shapes in 3D space (`bar`, `column`, `strip`, `arc`, `ring`) with yaw (`angle`) and tilt (`pitch`)
- `polyline`: arbitrary 2D/3D multi-vertex paths resampled uniformly by arc length
- `matrix`: 2D LED panels with progressive or serpentine/zigzag wiring order
- `custom`: exact per-LED `(x, y, z)` coordinates (e.g. from phone camera auto-mapping)
- `PixelLocator`: ELM-style live cursor & start/mid/end index tracer for verifying physical wiring
- `GrayCodeMapper`: structured-light binary Gray-code encoder & camera snapshot decoder
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import FixtureConfig


@dataclass
class FixtureGeometry:
    """Precomputed vectorized 3D spatial coordinates and zone tags for a fixture's LEDs."""

    fixture_id: str
    led_count: int
    u: np.ndarray  # 0..1 along strip
    d: np.ndarray  # 0..1 distance from strip center
    x: np.ndarray  # stage X (-2.5..2.5)
    y: np.ndarray  # stage Y (-2.5..2.5)
    z: np.ndarray  # stage Z depth (-2.5..2.5)
    r: np.ndarray  # 2D radial distance from stage center (0, 0)
    r3d: np.ndarray  # 3D spherical distance from stage center (0, 0, 0)
    theta: np.ndarray  # polar angle around stage center (-pi..pi)
    fixture_index: int
    zones: tuple[str, ...] = ("all",)

    def sample_points_preview(self, max_samples: int = 64) -> list[list[float]]:
        """Compact downsampled `[[x, y, z], ...]` list for the web ELM Stage Canvas."""
        n = self.led_count
        if n <= max_samples:
            idx = np.arange(n, dtype=np.int32)
        else:
            idx = np.linspace(0, n - 1, max_samples, dtype=np.int32)
        return [
            [round(float(self.x[i]), 3), round(float(self.y[i]), 3), round(float(self.z[i]), 3)]
            for i in idx
        ]


def _resample_polyline(points: list[list[float]], count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly resample a 2D or 3D polyline by arc length into `count` LED coordinates."""
    pts = np.array(
        [[p[0], p[1], p[2] if len(p) > 2 else 0.0] for p in points if len(p) >= 2],
        dtype=np.float32,
    )
    if len(pts) == 0:
        u = np.linspace(-0.5, 0.5, count, dtype=np.float32)
        return u, np.zeros(count, dtype=np.float32), np.zeros(count, dtype=np.float32)
    if len(pts) == 1:
        return (
            np.full(count, pts[0, 0], dtype=np.float32),
            np.full(count, pts[0, 1], dtype=np.float32),
            np.full(count, pts[0, 2], dtype=np.float32),
        )

    deltas = np.diff(pts, axis=0)
    seg_lens = np.sqrt(np.sum(deltas * deltas, axis=1))
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1])
    if total < 1e-6:
        return (
            np.full(count, pts[0, 0], dtype=np.float32),
            np.full(count, pts[0, 1], dtype=np.float32),
            np.full(count, pts[0, 2], dtype=np.float32),
        )

    samples = np.linspace(0.0, total, count, dtype=np.float32)
    x = np.interp(samples, cum, pts[:, 0]).astype(np.float32)
    y = np.interp(samples, cum, pts[:, 1]).astype(np.float32)
    z = np.interp(samples, cum, pts[:, 2]).astype(np.float32)
    return x, y, z


def build_fixture_geometry(fixture: FixtureConfig, fixture_index: int) -> FixtureGeometry:
    """Project any ELM fixture shape into unified 3D stage space."""
    n = max(1, int(fixture.led_count))
    u = np.linspace(0.0, 1.0, n, dtype=np.float32)
    d = np.abs(2.0 * u - 1.0).astype(np.float32)

    half_len = float(fixture.length) * 0.5
    rad = math.radians(float(fixture.angle))
    pitch_rad = math.radians(float(fixture.pitch))
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cos_p, sin_p = math.cos(pitch_rad), math.sin(pitch_rad)

    if fixture.shape == "custom" and fixture.points:
        # Exact per-LED calibrated coordinates (e.g. camera auto-map)
        raw_pts = [
            [p[0], p[1], p[2] if len(p) > 2 else fixture.z]
            for p in fixture.points
            if len(p) >= 2
        ]
        if len(raw_pts) == n:
            arr = np.asarray(raw_pts, dtype=np.float32)
            x, y, z = arr[:, 0], arr[:, 1], arr[:, 2]
        else:
            x, y, z = _resample_polyline(raw_pts, n)
    elif fixture.shape == "polyline" and len(fixture.points) >= 2:
        lx, ly, lz = _resample_polyline(fixture.points, n)
        x = fixture.x + lx * cos_a - ly * sin_a
        y = fixture.y + lx * sin_a + ly * cos_a
        z = fixture.z + lz
    elif fixture.shape == "matrix":
        w = fixture.matrix_width if fixture.matrix_width > 0 else max(1, int(round(math.sqrt(n))))
        h = fixture.matrix_height if fixture.matrix_height > 0 else max(1, int(math.ceil(n / w)))
        idx = np.arange(n, dtype=np.int32)
        row = idx // w
        col = idx % w
        if fixture.serpentine:
            col = np.where((row % 2) == 1, (w - 1) - col, col)
        gx = ((col / max(1, w - 1)) - 0.5) * float(fixture.length)
        aspect = h / max(1, w)
        gy = (0.5 - (row / max(1, h - 1))) * float(fixture.length) * aspect
        # Apply yaw & pitch in 3D
        rx = gx * cos_a - gy * sin_a
        ry = gx * sin_a + gy * cos_a
        x = (fixture.x + rx).astype(np.float32)
        y = (fixture.y + ry * cos_p).astype(np.float32)
        z = (fixture.z + ry * sin_p).astype(np.float32)
    elif fixture.shape == "ring":
        ang = u * (2.0 * math.pi) + rad
        radius = half_len
        lx = radius * np.cos(ang)
        ly = radius * np.sin(ang)
        x = (fixture.x + lx).astype(np.float32)
        y = (fixture.y + ly * cos_p).astype(np.float32)
        z = (fixture.z + ly * sin_p).astype(np.float32)
    elif fixture.shape == "arc":
        span = math.pi * 0.72
        ang = (u - 0.5) * span + math.pi * 0.5 + rad
        radius = half_len * 1.15
        lx = radius * np.cos(ang)
        ly = -radius * 0.45 + radius * 0.55 * np.sin(ang)
        x = (fixture.x + lx).astype(np.float32)
        y = (fixture.y + ly * cos_p).astype(np.float32)
        z = (fixture.z + ly * sin_p).astype(np.float32)
    else:
        # bar, column, strip
        local = (u - 0.5) * 2.0 * half_len
        lx = local * cos_a
        ly = local * sin_a
        x = (fixture.x + lx).astype(np.float32)
        y = (fixture.y + ly * cos_p).astype(np.float32)
        z = (fixture.z + ly * sin_p).astype(np.float32)

    x = x.astype(np.float32)
    y = y.astype(np.float32)
    z = z.astype(np.float32)
    r = np.sqrt(x * x + y * y).astype(np.float32)
    r3d = np.sqrt(x * x + y * y + z * z).astype(np.float32)
    theta = np.arctan2(y, x).astype(np.float32)
    return FixtureGeometry(
        fixture_id=fixture.id,
        led_count=n,
        u=u,
        d=d,
        x=x,
        y=y,
        z=z,
        r=r,
        r3d=r3d,
        theta=theta,
        fixture_index=fixture_index,
        zones=fixture.effective_zones(),
    )


@dataclass
class PixelLocator:
    """ELM-style live physical wiring locator (pixel chase, orientation marker & exact pixel scrub)."""

    active: bool = False
    fixture_id: str | None = None
    mode: str = "chase"  # "chase" | "pixel" | "rgb_ends"
    pixel_index: int = 0
    _phase: float = 0.0

    def configure(
        self,
        *,
        active: bool,
        fixture_id: str | None = None,
        mode: str = "chase",
        pixel_index: int = 0,
    ) -> dict[str, Any]:
        self.active = bool(active)
        self.fixture_id = fixture_id
        self.mode = mode if mode in ("chase", "pixel", "rgb_ends") else "chase"
        self.pixel_index = max(0, int(pixel_index))
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "fixture_id": self.fixture_id,
            "mode": self.mode,
            "pixel_index": self.pixel_index,
        }

    def apply(self, frames: dict[str, np.ndarray], dt: float) -> dict[str, np.ndarray]:
        """Override rendered frames with crisp locator test patterns when active."""
        if not self.active:
            return frames

        self._phase = (self._phase + dt * 0.45) % 1.0
        out: dict[str, np.ndarray] = {}
        for fid, pix in frames.items():
            n = pix.shape[0]
            buf = np.zeros((n, 3), dtype=np.uint8)
            if self.fixture_id and fid != self.fixture_id:
                # Dim unselected fixtures so the target stands out sharply in a dark venue
                buf[:] = (pix.astype(np.float32) * 0.08).astype(np.uint8)
                out[fid] = buf
                continue

            # Orientation markers: Green = pixel 0 (data in), Blue = pixel N-1 (data out)
            if n >= 1:
                buf[0] = (0, 255, 64)
            if n >= 2:
                buf[-1] = (40, 120, 255)

            if self.mode == "rgb_ends":
                third = max(1, n // 3)
                buf[:third] = (255, 40, 20)
                buf[third : 2 * third] = (30, 255, 80)
                buf[2 * third :] = (40, 110, 255)
            elif self.mode == "pixel":
                idx = min(n - 1, max(0, self.pixel_index))
                lo = max(0, idx - 1)
                hi = min(n, idx + 2)
                buf[lo:hi] = (255, 190, 40)
                buf[idx] = (255, 255, 255)
            else:
                # Smooth high-contrast white/amber comet marching from index 0 -> N-1
                head = int(self._phase * max(1, n - 1))
                for offset in range(min(10, n)):
                    p = head - offset
                    if 0 <= p < n:
                        fade = max(0.0, 1.0 - offset / 10.0)
                        buf[p] = (
                            int(255 * fade),
                            int((225 if offset == 0 else 160) * fade),
                            int((255 if offset == 0 else 45) * fade),
                        )
            out[fid] = buf
        return out


@dataclass
class GrayCodeSession:
    """Structured-light Gray-code camera auto-mapping session for irregular LED props."""

    fixture_id: str
    led_count: int
    bit_count: int
    step_index: int = 0  # 0 = dark ref, 1 = all-on ref, 2..(2+2*bits-1) = normal/inverted bit planes
    observations: dict[int, list[list[float]]] = field(default_factory=dict)  # step -> [[x, y, intensity], ...]
    decoded_points: list[list[float]] = field(default_factory=list)
    completed: bool = False

    @property
    def total_steps(self) -> int:
        # 2 reference frames (dark, bright) + 2 frames (bit=1, bit=0) per Gray-code bit
        return 2 + 2 * self.bit_count

    def frame_for_step(self, step: int | None = None) -> np.ndarray:
        """Generate `(led_count, 3)` uint8 Gray-code structured-light pattern for a step."""
        s = self.step_index if step is None else int(step)
        n = self.led_count
        frame = np.zeros((n, 3), dtype=np.uint8)
        if s == 0:
            return frame  # Ambient dark reference
        if s == 1:
            frame[:] = 255  # All-LEDs-on calibration reference
            return frame

        plane = s - 2
        bit = plane // 2
        inverted = (plane % 2) == 1
        if bit >= self.bit_count:
            return frame

        indices = np.arange(n, dtype=np.int32)
        gray = indices ^ (indices >> 1)
        mask = ((gray >> bit) & 1) == (0 if inverted else 1)
        frame[mask] = 255
        return frame

    def status(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "led_count": self.led_count,
            "bit_count": self.bit_count,
            "step_index": self.step_index,
            "total_steps": self.total_steps,
            "captured_steps": sorted(self.observations.keys()),
            "completed": self.completed,
            "decoded_count": len(self.decoded_points),
        }


class GrayCodeMapper:
    """Manages structured-light Gray-code auto-mapping sessions from phone/browser cameras."""

    def __init__(self) -> None:
        self.session: GrayCodeSession | None = None

    def start(self, fixture_id: str, led_count: int) -> GrayCodeSession:
        n = max(2, int(led_count))
        bits = max(1, int(math.ceil(math.log2(n))))
        self.session = GrayCodeSession(fixture_id=fixture_id, led_count=n, bit_count=bits)
        return self.session

    def stop(self) -> None:
        self.session = None

    def set_step(self, step_index: int) -> GrayCodeSession | None:
        if self.session is None:
            return None
        self.session.step_index = max(0, min(self.session.total_steps - 1, int(step_index)))
        return self.session

    def record_blobs(self, step_index: int, blobs: list[list[float]]) -> dict[str, Any]:
        """Record detected bright LED positions `[[x, y, intensity], ...]` (normalized -1..1) for a step."""
        if self.session is None:
            raise ValueError("No active Gray-code mapping session")
        clean = [
            [float(b[0]), float(b[1]), float(b[2]) if len(b) > 2 else 1.0]
            for b in blobs
            if len(b) >= 2
        ]
        self.session.observations[int(step_index)] = clean
        if self.session.step_index < self.session.total_steps - 1:
            self.session.step_index += 1
        return self.session.status()

    def decode(self, match_radius: float = 0.06) -> list[list[float]]:
        """Decode exact per-LED `(x, y, 0.0)` stage coordinates from captured Gray-code frames.

        For each LED blob seen in the all-on reference frame (step 1), compares positive vs. inverted
        bit-plane responses to recover its Gray code, converts Gray → binary LED index, and linearly
        interpolates any occluded/missed LEDs from their nearest neighbors.
        """
        if self.session is None:
            raise ValueError("No active Gray-code mapping session")

        sess = self.session
        ref_blobs = sess.observations.get(1, [])
        if not ref_blobs:
            raise ValueError("Missing all-on reference frame (step 1)")

        # Collect decoded (x, y) per LED index
        decoded: dict[int, tuple[float, float]] = {}
        r2 = match_radius * match_radius

        def _blob_energy(step: int, x: float, y: float) -> float:
            best = 0.0
            for bx, by, bi in sess.observations.get(step, []):
                dx = bx - x
                dy = by - y
                if (dx * dx + dy * dy) <= r2 and bi > best:
                    best = bi
            return best

        for rx, ry, _ in ref_blobs:
            gray_val = 0
            for bit in range(sess.bit_count):
                pos_step = 2 + bit * 2
                neg_step = pos_step + 1
                pos_e = _blob_energy(pos_step, rx, ry)
                neg_e = _blob_energy(neg_step, rx, ry)
                if pos_e > neg_e:
                    gray_val |= 1 << bit

            # Gray code -> binary index
            led_idx = gray_val
            mask = gray_val >> 1
            while mask:
                led_idx ^= mask
                mask >>= 1

            if 0 <= led_idx < sess.led_count:
                decoded[led_idx] = (rx, ry)

        if not decoded:
            raise ValueError("Could not decode any LED positions from captured bit planes")

        # Interpolate any occluded LEDs smoothly between known indices
        known_idx = np.array(sorted(decoded.keys()), dtype=np.float32)
        known_x = np.array([decoded[int(i)][0] for i in known_idx], dtype=np.float32)
        known_y = np.array([decoded[int(i)][1] for i in known_idx], dtype=np.float32)
        all_idx = np.arange(sess.led_count, dtype=np.float32)
        xs = np.interp(all_idx, known_idx, known_x)
        ys = np.interp(all_idx, known_idx, known_y)

        points = [[round(float(xs[i]), 4), round(float(ys[i]), 4), 0.0] for i in range(sess.led_count)]
        sess.decoded_points = points
        sess.completed = True
        return points

    @property
    def active(self) -> bool:
        return self.session is not None and not self.session.completed

    def apply(self, frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Override output frames with the active Gray-code calibration pattern."""
        if not self.active or self.session is None:
            return frames
        out: dict[str, np.ndarray] = {}
        for fid, pix in frames.items():
            if fid == self.session.fixture_id:
                out[fid] = self.session.frame_for_step()
            else:
                out[fid] = np.zeros_like(pix)
        return out
