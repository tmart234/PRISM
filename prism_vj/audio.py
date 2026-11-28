"""Real-time audio DSP, beat/BPM tracking, and built-in club groove synthesizer.

Supports three seamless input modes:
- ``demo``: Musical phrase-aware club groove synthesizer (Deep Techno, Liquid DnB, Ambient Drift, Festival Drop)
- ``live``: Real-time ALSA/PipeWire/USB mic or line-in capture via ``sounddevice`` (Radxa Zero 3W / Pi 5 / desktop)
- ``browser``: Real-time 32-band FFT & RMS telemetry streamed from the phone's microphone over WebSocket
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import AudioConfig

logger = logging.getLogger(__name__)

DEMO_GROOVES: dict[str, dict[str, Any]] = {
    "deep_techno": {
        "label": "Deep Techno",
        "bpm": 126.0,
        "swing": 0.08,
        "bass_drive": 0.92,
        "hat_sparkle": 0.65,
        "buildup_bars": (13, 16),
    },
    "liquid_dnb": {
        "label": "Liquid DnB",
        "bpm": 172.0,
        "swing": 0.14,
        "bass_drive": 0.85,
        "hat_sparkle": 0.88,
        "buildup_bars": (14, 16),
    },
    "festival_drop": {
        "label": "Festival Drop",
        "bpm": 132.0,
        "swing": 0.04,
        "bass_drive": 1.0,
        "hat_sparkle": 0.78,
        "buildup_bars": (11, 16),
    },
    "ambient_drift": {
        "label": "Ambient Drift",
        "bpm": 96.0,
        "swing": 0.0,
        "bass_drive": 0.45,
        "hat_sparkle": 0.38,
        "buildup_bars": (15, 16),
    },
}


@dataclass
class AudioFrame:
    """Normalized perceptual audio features for a single visual render tick."""

    timestamp: float
    rms: float = 0.0
    sub: float = 0.0
    bass: float = 0.0
    mid: float = 0.0
    high: float = 0.0
    flux: float = 0.0
    centroid: float = 0.5
    beat: bool = False
    beat_pulse: float = 0.0
    bpm: float = 126.0
    beat_phase: float = 0.0
    bar_phase: float = 0.0
    phrase_bar: int = 1
    spectrum: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=np.float32))
    source: str = "demo"

    def to_telemetry(self) -> dict[str, Any]:
        return {
            "rms": round(float(self.rms), 3),
            "sub": round(float(self.sub), 3),
            "bass": round(float(self.bass), 3),
            "mid": round(float(self.mid), 3),
            "high": round(float(self.high), 3),
            "flux": round(float(self.flux), 3),
            "centroid": round(float(self.centroid), 3),
            "beat": bool(self.beat),
            "beat_pulse": round(float(self.beat_pulse), 3),
            "bpm": round(float(self.bpm), 1),
            "beat_phase": round(float(self.beat_phase), 3),
            "bar_phase": round(float(self.bar_phase), 3),
            "phrase_bar": int(self.phrase_bar),
            "spectrum": [round(float(x), 3) for x in self.spectrum],
            "source": self.source,
        }


def list_audio_input_devices() -> list[dict[str, Any]]:
    """Return available system audio input devices if ``sounddevice`` is installed."""
    try:
        import sounddevice as sd  # type: ignore[import-untyped]

        devices = sd.query_devices()
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        out: list[dict[str, Any]] = []
        for idx, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) > 0:
                out.append(
                    {
                        "index": idx,
                        "name": str(dev.get("name", f"Input {idx}")),
                        "channels": int(dev.get("max_input_channels", 1)),
                        "sample_rate": int(dev.get("default_samplerate", 44100)),
                        "is_default": idx == default_in,
                    }
                )
        return out
    except Exception:
        return []


class AudioAnalyzer:
    """Thread-safe real-time audio feature extractor with demo groove synth & live mic fallback."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._fft_size = 1024
        self._window = np.hanning(self._fft_size).astype(np.float32)
        self._ring = np.zeros(self._fft_size, dtype=np.float32)
        self._stream: Any = None
        self._live_error: str | None = None

        # Precompute 32 log-spaced frequency bin edges across 30 Hz .. 15 kHz
        freqs = np.fft.rfftfreq(self._fft_size, d=1.0 / max(8000, config.sample_rate))
        edges = np.geomspace(30.0, min(15000.0, config.sample_rate * 0.46), 33)
        self._bin_slices: list[tuple[int, int]] = []
        for i in range(32):
            lo = int(np.searchsorted(freqs, edges[i]))
            hi = int(np.searchsorted(freqs, edges[i + 1]))
            if hi <= lo:
                hi = min(len(freqs), lo + 1)
            self._bin_slices.append((lo, hi))

        # Smoothed DSP state & Adaptive Gain Control
        self._smooth_spec = np.zeros(32, dtype=np.float32)
        self._prev_spec = np.zeros(32, dtype=np.float32)
        self._agc_peak = 0.25
        self._flux_history: deque[float] = deque(maxlen=48)
        self._beat_times: deque[float] = deque(maxlen=12)
        self._tap_times: deque[float] = deque(maxlen=8)

        self._bpm = float(config.bpm_override or DEMO_GROOVES.get(config.demo_preset, DEMO_GROOVES["deep_techno"])["bpm"])
        self._beat_pulse = 0.0
        self._last_beat_at = 0.0
        self._beat_counter = 0
        self._start_time = time.monotonic()
        self._last_tick = self._start_time
        self._accum_beats = 0.0
        self._last_demo_beat_int = -1

        # Browser-streamed audio fallback buffer
        self._browser_spec = np.zeros(32, dtype=np.float32)
        self._browser_rms = 0.0
        self._browser_updated_at = 0.0

    @property
    def live_error(self) -> str | None:
        return self._live_error

    def start(self) -> None:
        if self.config.source == "live":
            self._start_live_stream()

    def stop(self) -> None:
        self._stop_live_stream()

    def reconfigure(self, config: AudioConfig) -> None:
        prev_source = self.config.source
        prev_device = self.config.device_index
        self.config = config
        if config.bpm_override is not None:
            self._bpm = float(config.bpm_override)
        elif config.source == "demo":
            groove = DEMO_GROOVES.get(config.demo_preset, DEMO_GROOVES["deep_techno"])
            self._bpm = float(groove["bpm"])

        if config.source == "live":
            if prev_source != "live" or prev_device != config.device_index or self._stream is None:
                self._stop_live_stream()
                self._start_live_stream()
        else:
            self._stop_live_stream()

    def _start_live_stream(self) -> None:
        try:
            import sounddevice as sd  # type: ignore[import-untyped]

            def _callback(indata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
                mono = indata[:, 0] if indata.ndim > 1 else indata
                n = len(mono)
                with self._lock:
                    if n >= self._fft_size:
                        self._ring[:] = mono[-self._fft_size :]
                    else:
                        self._ring = np.roll(self._ring, -n)
                        self._ring[-n:] = mono

            self._stream = sd.InputStream(
                device=self.config.device_index,
                channels=1,
                samplerate=self.config.sample_rate,
                blocksize=512,
                dtype="float32",
                callback=_callback,
            )
            self._stream.start()
            self._live_error = None
            logger.info("Started live audio input stream (device=%s)", self.config.device_index)
        except Exception as exc:
            self._live_error = str(exc)
            self._stream = None
            logger.warning("Live audio capture unavailable (%s); falling back to demo synth", exc)

    def _stop_live_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def tap_bpm(self, now: float | None = None) -> float:
        """Register a manual tap-tempo hit from the phone deck or OSC."""
        t = now if now is not None else time.monotonic()
        if self._tap_times and (t - self._tap_times[-1]) > 2.2:
            self._tap_times.clear()
        self._tap_times.append(t)
        self._beat_pulse = 1.0
        self._last_beat_at = t
        if len(self._tap_times) >= 2:
            intervals = [
                self._tap_times[i] - self._tap_times[i - 1]
                for i in range(1, len(self._tap_times))
                if 0.28 <= (self._tap_times[i] - self._tap_times[i - 1]) <= 1.25
            ]
            if intervals:
                avg_dt = float(np.median(intervals))
                self._bpm = float(np.clip(60.0 / avg_dt, 60.0, 200.0))
                self.config.bpm_override = round(self._bpm, 1)
        return round(self._bpm, 1)

    def ingest_browser_audio(self, spectrum: list[float], rms: float) -> None:
        """Accept real-time 32-band FFT + RMS telemetry from a phone/browser mic over WebSocket."""
        arr = np.asarray(spectrum[:32], dtype=np.float32)
        if arr.size < 32:
            arr = np.pad(arr, (0, 32 - arr.size))
        with self._lock:
            self._browser_spec = np.clip(arr, 0.0, 1.0)
            self._browser_rms = float(np.clip(rms, 0.0, 1.0))
            self._browser_updated_at = time.monotonic()

    def sample(self, now: float | None = None) -> AudioFrame:
        """Compute the next normalized AudioFrame for the visual engine."""
        t = now if now is not None else time.monotonic()
        dt = max(1e-4, min(0.1, t - self._last_tick))
        self._last_tick = t

        if self.config.source == "live" and self._stream is not None:
            return self._sample_live(t, dt)

        if self.config.source == "browser" and (t - self._browser_updated_at) < 1.5:
            return self._sample_browser(t, dt)

        return self._sample_demo(t, dt)

    def _sample_live(self, t: float, dt: float) -> AudioFrame:
        with self._lock:
            samples = self._ring.copy()

        samples = samples * float(self.config.gain)
        rms_raw = float(np.sqrt(np.mean(samples * samples) + 1e-12))

        if rms_raw < self.config.noise_floor * 0.25:
            spec_raw = np.zeros(32, dtype=np.float32)
        else:
            mag = np.abs(np.fft.rfft(samples * self._window)) / (self._fft_size * 0.25)
            spec_raw = np.zeros(32, dtype=np.float32)
            for i, (lo, hi) in enumerate(self._bin_slices):
                val = float(np.mean(mag[lo:hi]))
                # Subtle pink-noise tilt compensation so highs sparkle without overpowering sub
                spec_raw[i] = val * (1.0 + 0.06 * i)

        return self._finalize_spectrum(spec_raw, rms_raw, t, dt, source="live")

    def _sample_browser(self, t: float, dt: float) -> AudioFrame:
        with self._lock:
            spec_raw = self._browser_spec.copy() * float(self.config.gain)
            rms_raw = self._browser_rms * float(self.config.gain)
        return self._finalize_spectrum(spec_raw, rms_raw, t, dt, source="browser")

    def _finalize_spectrum(
        self,
        spec_raw: np.ndarray,
        rms_raw: float,
        t: float,
        dt: float,
        *,
        source: str,
    ) -> AudioFrame:
        # Adaptive Gain Control (fast attack, smooth release)
        frame_peak = float(np.max(spec_raw)) if spec_raw.size else 0.0
        self._agc_peak = max(frame_peak, self._agc_peak * (0.992 ** (dt * 60.0)), 0.08)
        spec_norm = np.clip(spec_raw / self._agc_peak, 0.0, 1.0)
        spec_norm = np.where(spec_norm < self.config.noise_floor, 0.0, spec_norm)

        # Asymmetric smoothing (snappy rise, silky release)
        attack = 0.62
        release = 0.20
        alpha = np.where(spec_norm > self._smooth_spec, attack, release)
        self._smooth_spec = self._smooth_spec + alpha * (spec_norm - self._smooth_spec)

        # Positive spectral flux (low-end weighted for punchy beat detection)
        weights = np.linspace(1.6, 0.5, 32, dtype=np.float32)
        diff = np.maximum(0.0, self._smooth_spec - self._prev_spec) * weights
        flux = float(np.clip(np.mean(diff) * 4.5, 0.0, 1.0))
        self._prev_spec = self._smooth_spec.copy()
        self._flux_history.append(flux)

        # Dynamic onset beat detection
        avg_flux = float(np.mean(self._flux_history)) if self._flux_history else 0.1
        std_flux = float(np.std(self._flux_history)) if len(self._flux_history) > 4 else 0.05
        min_gap = 60.0 / 190.0  # Max 190 BPM
        beat = False
        if flux > max(0.14, avg_flux + 1.35 * std_flux) and (t - self._last_beat_at) >= min_gap:
            beat = True
            self._last_beat_at = t
            self._beat_pulse = 1.0
            self._beat_counter += 1
            self._beat_times.append(t)
            if self.config.bpm_override is None and len(self._beat_times) >= 4:
                diffs = [
                    self._beat_times[i] - self._beat_times[i - 1]
                    for i in range(1, len(self._beat_times))
                    if 0.30 <= (self._beat_times[i] - self._beat_times[i - 1]) <= 1.0
                ]
                if diffs:
                    est = 60.0 / float(np.median(diffs))
                    self._bpm = 0.85 * self._bpm + 0.15 * float(np.clip(est, 70.0, 185.0))
        else:
            self._beat_pulse *= math.exp(-dt * 8.5)

        self._accum_beats += dt * (self._bpm / 60.0)
        beat_phase = self._accum_beats % 1.0
        bar_phase = (self._accum_beats / 4.0) % 1.0
        phrase_bar = (int(self._accum_beats // 4) % 16) + 1

        sub = float(np.mean(self._smooth_spec[0:4]))
        bass = float(np.mean(self._smooth_spec[4:9]))
        mid = float(np.mean(self._smooth_spec[9:20]))
        high = float(np.mean(self._smooth_spec[20:32]))
        rms = float(np.clip(max(rms_raw / max(self._agc_peak, 0.15), np.mean(self._smooth_spec) * 1.15), 0.0, 1.0))

        total = float(np.sum(self._smooth_spec)) + 1e-6
        centroid = float(np.sum(self._smooth_spec * np.linspace(0.0, 1.0, 32, dtype=np.float32)) / total)

        return AudioFrame(
            timestamp=t,
            rms=rms,
            sub=sub,
            bass=bass,
            mid=mid,
            high=high,
            flux=flux,
            centroid=centroid,
            beat=beat,
            beat_pulse=float(self._beat_pulse),
            bpm=self._bpm,
            beat_phase=beat_phase,
            bar_phase=bar_phase,
            phrase_bar=phrase_bar,
            spectrum=self._smooth_spec.copy(),
            source=source,
        )

    def _sample_demo(self, t: float, dt: float) -> AudioFrame:
        """Synthesize a rich, musical 16-bar club groove with kicks, basslines, buildups & drops."""
        groove = DEMO_GROOVES.get(self.config.demo_preset, DEMO_GROOVES["deep_techno"])
        bpm = float(self.config.bpm_override or groove["bpm"])
        self._bpm = bpm

        self._accum_beats += dt * (bpm / 60.0)
        beat_int = int(self._accum_beats)
        beat_phase = self._accum_beats % 1.0
        bar_idx = (beat_int // 4) % 16
        phrase_bar = bar_idx + 1
        bar_phase = (self._accum_beats / 4.0) % 1.0
        beat_in_bar = beat_int % 4

        buildup_start, buildup_end = groove["buildup_bars"]
        is_breakdown = phrase_bar in (9, 10)
        is_buildup = buildup_start <= phrase_bar <= buildup_end
        is_drop_bar = phrase_bar in (1, 2, 3, 4)

        # Musical section intensity shaping
        if is_breakdown:
            section_gain = 0.42
        elif is_buildup:
            progress = (phrase_bar - buildup_start + bar_phase) / max(1.0, (buildup_end - buildup_start + 1))
            section_gain = 0.65 + 0.45 * progress
        elif is_drop_bar:
            section_gain = 1.05
        else:
            section_gain = 0.85

        # Kick pattern (double-time snare roll near end of buildup!)
        beat = False
        if beat_int != self._last_demo_beat_int:
            self._last_demo_beat_int = beat_int
            if not is_breakdown or beat_in_bar == 0:
                beat = True
                self._beat_pulse = 1.0
                self._beat_counter += 1

        if is_buildup and phrase_bar == buildup_end and (beat_phase % 0.25) < (dt * bpm / 60.0 * 1.4):
            self._beat_pulse = max(self._beat_pulse, 0.78)
        else:
            self._beat_pulse *= math.exp(-dt * 7.8)

        # Shape 32-band musical spectrum
        bins = np.linspace(0.0, 1.0, 32, dtype=np.float32)
        kick_env = math.exp(-beat_phase * 7.5) * (0.25 if is_breakdown else 1.0)
        offbeat_hat = math.exp(-(((beat_phase + 0.5) % 1.0) * 14.0)) * float(groove["hat_sparkle"])
        snare_env = (
            math.exp(-beat_phase * 10.0)
            if (beat_in_bar in (1, 3) and not is_breakdown)
            else 0.0
        )

        # Rolling synth / bassline harmonic sweep
        bass_wave = 0.5 + 0.5 * math.sin(self._accum_beats * math.pi * 0.5 + 0.7)
        pad_center = 0.42 + 0.26 * math.sin(self._accum_beats * 0.23)
        if is_buildup:
            progress = (phrase_bar - buildup_start + bar_phase) / max(1.0, (buildup_end - buildup_start + 1))
            pad_center = 0.30 + 0.55 * progress

        sub_curve = np.exp(-((bins - 0.07) ** 2) / 0.005) * kick_env * float(groove["bass_drive"])
        bass_curve = np.exp(-((bins - 0.20) ** 2) / 0.012) * (0.35 + 0.65 * bass_wave) * float(groove["bass_drive"])
        mid_curve = np.exp(-((bins - pad_center) ** 2) / 0.032) * (0.45 + 0.55 * snare_env)
        high_curve = np.exp(-((bins - 0.84) ** 2) / 0.025) * (0.20 + 0.80 * offbeat_hat)

        shimmer = 0.06 * np.sin(bins * 19.0 + t * 5.2) + 0.06
        spec = np.clip((sub_curve + 0.78 * bass_curve + 0.72 * mid_curve + 0.75 * high_curve + shimmer) * section_gain * float(self.config.gain), 0.0, 1.0).astype(np.float32)

        # Smooth slightly
        self._smooth_spec = 0.45 * self._smooth_spec + 0.55 * spec
        diff = np.maximum(0.0, self._smooth_spec - self._prev_spec)
        flux = float(np.clip(np.mean(diff) * 6.0 + (0.35 if beat else 0.0), 0.0, 1.0))
        self._prev_spec = self._smooth_spec.copy()

        sub = float(np.mean(self._smooth_spec[0:4]))
        bass = float(np.mean(self._smooth_spec[4:9]))
        mid = float(np.mean(self._smooth_spec[9:20]))
        high = float(np.mean(self._smooth_spec[20:32]))
        rms = float(np.clip(0.32 * sub + 0.28 * bass + 0.24 * mid + 0.16 * high + 0.18 * self._beat_pulse, 0.0, 1.0))
        total = float(np.sum(self._smooth_spec)) + 1e-6
        centroid = float(np.sum(self._smooth_spec * bins) / total)

        return AudioFrame(
            timestamp=t,
            rms=rms,
            sub=sub,
            bass=bass,
            mid=mid,
            high=high,
            flux=flux,
            centroid=centroid,
            beat=beat,
            beat_pulse=float(self._beat_pulse),
            bpm=bpm,
            beat_phase=beat_phase,
            bar_phase=bar_phase,
            phrase_bar=phrase_bar,
            spectrum=self._smooth_spec.copy(),
            source="demo",
        )
