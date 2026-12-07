"""Tier-1 Real-Time Audio DSP Engine: Dual-Window FFT, Per-Band AGC, Real-Time HPSS,
12-Bin Chromagram, Phase-Locked Beat Tracker, External Clock Sync, and Club Groove Synth.

Supports three seamless input modes:
- ``demo``: Musical phrase-aware club groove synthesizer (Deep Techno, Liquid DnB, Festival Drop,
  Ambient Drift, Acid House, Vocal Melodic) with realistic HPSS, chroma, and vocal envelopes.
- ``live``: Real-time ALSA/PipeWire/USB audio interface or mic capture via ``sounddevice``.
- ``browser``: Real-time 32-band FFT & RMS telemetry streamed from the phone's microphone over WebSocket.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .config import AudioConfig, AudioStemKind

logger = logging.getLogger(__name__)

PITCH_CLASSES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

DEMO_GROOVES: dict[str, dict[str, Any]] = {
    "deep_techno": {
        "label": "Deep Techno",
        "bpm": 128.0,
        "swing": 0.06,
        "bass_drive": 0.94,
        "hat_sparkle": 0.68,
        "vocal_prob": 0.14,
        "harmonic_richness": 0.42,
        "buildup_bars": (13, 16),
        "genre_hint": "techno",
        "root_note": 9,  # A minor
    },
    "liquid_dnb": {
        "label": "Liquid DnB",
        "bpm": 172.0,
        "swing": 0.14,
        "bass_drive": 0.86,
        "hat_sparkle": 0.92,
        "vocal_prob": 0.62,
        "harmonic_richness": 0.78,
        "buildup_bars": (14, 16),
        "genre_hint": "dnb",
        "root_note": 5,  # F minor
    },
    "festival_drop": {
        "label": "Festival Drop",
        "bpm": 134.0,
        "swing": 0.04,
        "bass_drive": 1.0,
        "hat_sparkle": 0.80,
        "vocal_prob": 0.35,
        "harmonic_richness": 0.62,
        "buildup_bars": (11, 16),
        "genre_hint": "dubstep",
        "root_note": 2,  # D
    },
    "acid_house": {
        "label": "Acid House",
        "bpm": 124.0,
        "swing": 0.12,
        "bass_drive": 0.88,
        "hat_sparkle": 0.74,
        "vocal_prob": 0.48,
        "harmonic_richness": 0.70,
        "buildup_bars": (13, 16),
        "genre_hint": "house",
        "root_note": 0,  # C
    },
    "vocal_melodic": {
        "label": "Vocal Melodic",
        "bpm": 122.0,
        "swing": 0.05,
        "bass_drive": 0.72,
        "hat_sparkle": 0.56,
        "vocal_prob": 0.88,
        "harmonic_richness": 0.90,
        "buildup_bars": (13, 16),
        "genre_hint": "trance",
        "root_note": 7,  # G
    },
    "ambient_drift": {
        "label": "Ambient Drift",
        "bpm": 92.0,
        "swing": 0.0,
        "bass_drive": 0.42,
        "hat_sparkle": 0.32,
        "vocal_prob": 0.30,
        "harmonic_richness": 0.95,
        "buildup_bars": (15, 16),
        "genre_hint": "ambient",
        "root_note": 4,  # E
    },
}


@dataclass
class AudioFrame:
    """Normalized perceptual + MIR audio features for a single 60 FPS visual render tick."""

    timestamp: float
    rms: float = 0.0
    sub: float = 0.0
    bass: float = 0.0
    mid: float = 0.0
    high: float = 0.0
    flux: float = 0.0
    centroid: float = 0.5
    beat: bool = False
    downbeat: bool = False
    beat_pulse: float = 0.0
    bpm: float = 126.0
    beat_phase: float = 0.0
    bar_phase: float = 0.0
    phrase_bar: int = 1
    spectrum: np.ndarray = field(default_factory=lambda: np.zeros(32, dtype=np.float32))
    source: str = "demo"

    # Tier-1 MIR & HPSS extensions
    percussive: float = 0.0
    harmonic: float = 0.0
    percussive_ratio: float = 0.5
    kick: float = 0.0
    snare: float = 0.0
    hihat: float = 0.0
    vocal_energy: float = 0.0
    flatness: float = 0.0
    chroma: np.ndarray = field(default_factory=lambda: np.zeros(12, dtype=np.float32))
    key_index: int = 0
    key_name: str = "C"
    clock_source: str = "internal"

    def stem_view(self, stem: AudioStemKind) -> AudioFrame:
        """Create a lightweight frequency/HPSS-filtered view of this frame for zone-specific layers."""
        if stem == "full":
            return self
        if stem == "percussive":
            p = float(np.clip(self.percussive * 1.35 + 0.35 * self.kick + 0.35 * self.snare, 0.0, 1.0))
            return replace(
                self,
                rms=p,
                sub=self.kick,
                bass=max(self.kick, self.snare * 0.7),
                mid=self.snare,
                high=self.hihat,
                beat_pulse=self.beat_pulse,
                spectrum=self.spectrum * float(np.clip(0.25 + self.percussive_ratio, 0.0, 1.2)),
            )
        if stem == "harmonic":
            h = float(np.clip(self.harmonic * 1.25, 0.0, 1.0))
            return replace(
                self,
                rms=h,
                sub=self.sub * 0.35,
                bass=self.bass * (1.0 - 0.45 * self.percussive_ratio),
                mid=max(self.mid, h),
                high=self.high * 0.75,
                beat_pulse=self.beat_pulse * 0.25,
                beat=False,
            )
        if stem == "vocals":
            v = float(np.clip(self.vocal_energy * 1.35, 0.0, 1.0))
            return replace(
                self,
                rms=v,
                sub=v * 0.25,
                bass=v * 0.55,
                mid=v,
                high=v * 0.65,
                beat_pulse=v * 0.5,
                beat=False,
            )
        if stem == "sub":
            return replace(self, rms=self.sub, bass=self.sub, mid=self.sub * 0.4, high=0.05)
        if stem == "bass":
            b = float(np.clip(0.55 * self.sub + 0.65 * self.bass, 0.0, 1.0))
            return replace(self, rms=b, sub=self.sub, bass=b, mid=self.mid * 0.25, high=0.05)
        if stem == "mid":
            return replace(self, rms=self.mid, sub=0.05, bass=self.mid * 0.4, high=self.high * 0.3)
        # high
        return replace(self, rms=self.high, sub=0.0, bass=0.05, mid=self.high * 0.5, high=self.high)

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
            "downbeat": bool(self.downbeat),
            "beat_pulse": round(float(self.beat_pulse), 3),
            "bpm": round(float(self.bpm), 1),
            "beat_phase": round(float(self.beat_phase), 3),
            "bar_phase": round(float(self.bar_phase), 3),
            "phrase_bar": int(self.phrase_bar),
            "spectrum": [round(float(x), 3) for x in self.spectrum],
            "source": self.source,
            "percussive": round(float(self.percussive), 3),
            "harmonic": round(float(self.harmonic), 3),
            "percussive_ratio": round(float(self.percussive_ratio), 3),
            "kick": round(float(self.kick), 3),
            "snare": round(float(self.snare), 3),
            "hihat": round(float(self.hihat), 3),
            "vocal_energy": round(float(self.vocal_energy), 3),
            "flatness": round(float(self.flatness), 3),
            "chroma": [round(float(x), 3) for x in self.chroma],
            "key_index": int(self.key_index),
            "key_name": self.key_name,
            "clock_source": self.clock_source,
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


def _build_chroma_matrix(freqs: np.ndarray) -> np.ndarray:
    """Build a `(12, len(freqs))` float32 pitch-class projection matrix across 65 Hz .. 2400 Hz."""
    mat = np.zeros((12, len(freqs)), dtype=np.float32)
    for i, f in enumerate(freqs):
        if 65.0 <= f <= 2400.0:
            midi = 69.0 + 12.0 * math.log2(f / 440.0)
            pc = int(round(midi)) % 12
            # Smooth triangular weighting around exact semitone center
            dist = abs(midi - round(midi))
            weight = max(0.0, 1.0 - 2.0 * dist)
            mat[pc, i] += weight
    row_sums = np.sum(mat, axis=1, keepdims=True)
    mat = np.divide(mat, np.maximum(row_sums, 1.0))
    return mat


def _write_ring(buf: np.ndarray, pos: int, data: np.ndarray) -> int:
    """Write `data` into circular `buf` at `pos` with zero heap allocations; return new write index."""
    n = len(data)
    cap = len(buf)
    if n >= cap:
        buf[:] = data[-cap:]
        return 0
    end = pos + n
    if end <= cap:
        buf[pos:end] = data
        return 0 if end == cap else end
    first = cap - pos
    buf[pos:] = data[:first]
    rem = n - first
    buf[:rem] = data[first:]
    return rem


def _read_ring(buf: np.ndarray, pos: int, count: int) -> np.ndarray:
    """Read the newest `count` samples ending at circular pointer `pos` into a contiguous array."""
    cap = len(buf)
    want = min(cap, count)
    if pos == 0:
        return buf[cap - want :].copy()
    if want <= pos:
        return buf[pos - want : pos].copy()
    out = np.empty(want, dtype=buf.dtype)
    tail = want - pos
    out[:tail] = buf[cap - tail :]
    out[tail:] = buf[:pos]
    return out


class AudioAnalyzer:
    """Thread-safe Tier-1 audio feature extractor with dual-window FFT, per-band AGC, HPSS, and chroma."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._lock = threading.Lock()

        # Dual-window FFT: 4096-pt for crisp low-end separation + 512-pt for fast transient snap
        self._fft_long = 4096
        self._fft_short = 512
        self._win_long = np.hanning(self._fft_long).astype(np.float32)
        self._win_short = np.hanning(self._fft_short).astype(np.float32)
        self._ring = np.zeros(self._fft_long, dtype=np.float32)
        self._ring_pos = 0

        # Rolling 4.5-second mono PCM circular buffer for Tier-2 Music Context AI worker
        self._pcm_sr = max(8000, int(config.sample_rate))
        self._pcm_len = int(self._pcm_sr * 4.5)
        self._pcm_ring = np.zeros(self._pcm_len, dtype=np.float32)
        self._pcm_pos = 0
        self._pcm_has_live = False

        self._stream: Any = None
        self._live_error: str | None = None

        # Precompute 32 log-spaced frequency bin edges and BLAS/NEON band-projection matrices
        sr = max(8000, int(config.sample_rate))
        freqs_long = np.fft.rfftfreq(self._fft_long, d=1.0 / sr)
        freqs_short = np.fft.rfftfreq(self._fft_short, d=1.0 / sr)
        edges = np.geomspace(30.0, min(15000.0, sr * 0.46), 33)

        self._slices_long: list[tuple[int, int]] = []
        self._slices_short: list[tuple[int, int]] = []
        self._band_mat_long = np.zeros((14, len(freqs_long)), dtype=np.float32)
        self._band_mat_short = np.zeros((18, len(freqs_short)), dtype=np.float32)
        for i in range(32):
            tilt = 1.0 + 0.055 * i
            lo_l = int(np.searchsorted(freqs_long, edges[i]))
            hi_l = max(lo_l + 1, min(len(freqs_long), int(np.searchsorted(freqs_long, edges[i + 1]))))
            self._slices_long.append((lo_l, hi_l))
            if i < 14 and hi_l > lo_l:
                self._band_mat_long[i, lo_l:hi_l] = tilt / float(hi_l - lo_l)

            lo_s = int(np.searchsorted(freqs_short, edges[i]))
            hi_s = max(lo_s + 1, min(len(freqs_short), int(np.searchsorted(freqs_short, edges[i + 1]))))
            self._slices_short.append((lo_s, hi_s))
            if i >= 14 and hi_s > lo_s:
                self._band_mat_short[i - 14, lo_s:hi_s] = tilt / float(hi_s - lo_s)

        self._chroma_matrix = _build_chroma_matrix(freqs_long)
        self._live_fft_tick = 0
        self._cached_low_spec = np.zeros(14, dtype=np.float32)
        self._cached_chroma = np.zeros(12, dtype=np.float32)

        # Precomputed static DSP vectors (zero per-frame allocations)
        self._flux_weights = np.linspace(1.6, 0.5, 32, dtype=np.float32)
        self._bin_positions = np.linspace(0.0, 1.0, 32, dtype=np.float32)
        self._hpss_padded = np.empty(36, dtype=np.float32)
        self._hpss_row = 0

        # Smoothed DSP state, Per-Band AGC, and Rolling HPSS Spectrogram Buffer
        self._smooth_spec = np.zeros(32, dtype=np.float32)
        self._prev_spec = np.zeros(32, dtype=np.float32)
        self._agc_peak = 0.25
        self._band_peaks = np.full(32, 0.25, dtype=np.float32)
        self._spec_history = np.zeros((11, 32), dtype=np.float32)
        self._chroma_smooth = np.zeros(12, dtype=np.float32)
        self._flux_history: deque[float] = deque(maxlen=64)
        self._flux_sum: float = 0.0
        self._flux_sum_sq: float = 0.0
        self._beat_times: deque[float] = deque(maxlen=16)
        self._tap_times: deque[float] = deque(maxlen=8)

        # Isolated percussion hit envelopes
        self._kick_env = 0.0
        self._snare_env = 0.0
        self._hihat_env = 0.0
        self._prev_low = 0.0
        self._prev_mid = 0.0
        self._prev_high = 0.0

        self._bpm = float(config.bpm_override or DEMO_GROOVES.get(config.demo_preset, DEMO_GROOVES["deep_techno"])["bpm"])
        self._beat_pulse = 0.0
        self._last_beat_at = 0.0
        self._beat_counter = 0
        self._start_time = time.monotonic()
        self._last_tick = self._start_time
        self._accum_beats = 0.0
        self._last_demo_beat_int = -1
        self._last_bar_int = -1

        # External clock override (Ableton Link / Carabiner / MIDI Clock)
        self._ext_clock_until: float = 0.0
        self._ext_clock_source: str = "internal"
        self._ext_bpm: float = self._bpm
        self._ext_beat_phase: float = 0.0
        self._ext_bar_phase: float = 0.0
        self._ext_phrase_bar: int = 1
        self._ext_last_beat_phase: float = 0.0

        # Browser-streamed audio fallback buffer
        self._browser_spec = np.zeros(32, dtype=np.float32)
        self._browser_rms = 0.0
        self._browser_updated_at = 0.0
        self._last_frame = AudioFrame(timestamp=self._start_time)

    @property
    def live_error(self) -> str | None:
        return self._live_error

    @property
    def last_frame(self) -> AudioFrame:
        return self._last_frame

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
                with self._lock:
                    self._ring_pos = _write_ring(self._ring, self._ring_pos, mono)
                    self._pcm_pos = _write_ring(self._pcm_ring, self._pcm_pos, mono)
                    self._pcm_has_live = True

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
            self._pcm_has_live = False
            logger.warning("Live audio capture unavailable (%s); falling back to demo synth", exc)

    def _stop_live_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
            self._pcm_has_live = False

    def get_pcm_window(self, seconds: float = 2.5, target_sr: int = 16000) -> tuple[np.ndarray, bool]:
        """Return `(mono_float32_audio, is_live_pcm)` resampled to `target_sr` for Tier-2 AI inference."""
        with self._lock:
            has_live = self._pcm_has_live and self.config.source == "live" and self._stream is not None
            if not has_live:
                return np.zeros(int(seconds * target_sr), dtype=np.float32), False
            want = min(self._pcm_len, max(512, int(seconds * self._pcm_sr)))
            raw = _read_ring(self._pcm_ring, self._pcm_pos, want)

        if self._pcm_sr == target_sr:
            return raw, True
        out_len = max(256, int(round(len(raw) * target_sr / self._pcm_sr)))
        x_old = np.linspace(0.0, 1.0, len(raw), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, out_len, dtype=np.float32)
        resampled = np.interp(x_new, x_old, raw).astype(np.float32)
        return resampled, True

    def set_external_clock(
        self,
        *,
        bpm: float,
        beat_phase: float,
        bar_phase: float,
        phrase_bar: int = 1,
        source: str = "link",
        ttl: float = 1.5,
    ) -> None:
        """Lock PRISM's tempo & beat grid to an external source (Ableton Link / Pro DJ Link / MIDI)."""
        now = time.monotonic()
        self._ext_bpm = float(np.clip(bpm, 40.0, 240.0))
        self._ext_beat_phase = float(beat_phase % 1.0)
        self._ext_bar_phase = float(bar_phase % 1.0)
        self._ext_phrase_bar = ((int(phrase_bar) - 1) % 16) + 1
        self._ext_clock_source = source
        self._ext_clock_until = now + ttl
        self._bpm = self._ext_bpm

    def tap_bpm(self, now: float | None = None) -> float:
        """Register a manual tap-tempo hit from the phone deck, MIDI, or OSC."""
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
            frame = self._sample_live(t, dt)
        elif self.config.source == "browser" and (t - self._browser_updated_at) < 1.5:
            frame = self._sample_browser(t, dt)
        else:
            frame = self._sample_demo(t, dt)

        self._last_frame = frame
        return frame

    def _compute_hpss(self, spec: np.ndarray) -> tuple[float, float, float, float]:
        """Ultra-fast rolling median HPSS separating harmonic sustain from percussive hits."""
        self._spec_history[self._hpss_row] = spec
        self._hpss_row = (self._hpss_row + 1) % 11

        if not self.config.hpss_enabled:
            e = float(spec.mean())
            return e * 0.5, e * 0.5, 0.5, float(spec[9:21].mean())

        # Temporal median preserves sustained harmonic partials; frequency median preserves vertical transients
        h_spec = np.median(self._spec_history, axis=0)
        pad = self._hpss_padded
        pad[0] = pad[1] = spec[0]
        pad[2:34] = spec
        pad[34] = pad[35] = spec[31]
        windows = np.lib.stride_tricks.sliding_window_view(pad, 5)
        p_spec = np.median(windows, axis=1)

        h2 = h_spec * h_spec
        p2 = p_spec * p_spec
        denom = h2 + p2 + 1e-6
        h_masked = spec * (h2 / denom)
        p_masked = spec * (p2 / denom)

        harmonic = min(1.0, max(0.0, float(h_masked.mean()) * 1.45))
        percussive = min(1.0, max(0.0, float(p_masked.mean()) * 1.75))
        ratio = min(1.0, max(0.0, percussive / (percussive + harmonic + 1e-5)))
        # Human vocal formants live primarily in bands 9..21 (~300 Hz .. 3.4 kHz) harmonic energy
        vocal_energy = min(1.0, max(0.0, float(h_masked[9:21].mean()) * 1.75))
        return percussive, harmonic, ratio, vocal_energy

    def _sample_live(self, t: float, dt: float) -> AudioFrame:
        run_long = (self._live_fft_tick & 1) == 0
        self._live_fft_tick += 1
        gain = float(self.config.gain)

        with self._lock:
            if run_long:
                samples_long = _read_ring(self._ring, self._ring_pos, self._fft_long)
                samples_short = samples_long[-self._fft_short :]
            else:
                samples_long = None
                samples_short = _read_ring(self._ring, self._ring_pos, self._fft_short)

        if gain != 1.0:
            if samples_long is not None:
                samples_long *= gain
                samples_short = samples_long[-self._fft_short :]
            else:
                samples_short *= gain

        rms_raw = math.sqrt(float(np.dot(samples_short, samples_short)) / self._fft_short + 1e-12)

        if rms_raw < self.config.noise_floor * 0.25:
            spec_raw = np.zeros(32, dtype=np.float32)
            chroma_raw = np.zeros(12, dtype=np.float32)
        else:
            mag_short = np.abs(np.fft.rfft(samples_short * self._win_short)).astype(np.float32) * (1.0 / (self._fft_short * 0.25))
            if samples_long is not None:
                mag_long = np.abs(np.fft.rfft(samples_long * self._win_long)).astype(np.float32) * (1.0 / (self._fft_long * 0.25))
                self._cached_low_spec = self._band_mat_long @ mag_long
                chroma = self._chroma_matrix @ mag_long
                c_max = float(chroma.max())
                self._cached_chroma = (chroma * (1.0 / c_max)) if c_max > 1e-6 else chroma

            spec_raw = np.empty(32, dtype=np.float32)
            spec_raw[:14] = self._cached_low_spec
            spec_raw[14:] = self._band_mat_short @ mag_short
            chroma_raw = self._cached_chroma

        return self._finalize_spectrum(spec_raw, rms_raw, t, dt, source="live", chroma_raw=chroma_raw)

    def _sample_browser(self, t: float, dt: float) -> AudioFrame:
        with self._lock:
            spec_raw = self._browser_spec.copy() * float(self.config.gain)
            rms_raw = self._browser_rms * float(self.config.gain)
        # Approximate pitch-class spread from mid spectrum when browser sends 32-band FFT only
        chroma_raw = np.interp(
            np.linspace(0.0, 1.0, 12),
            np.linspace(0.0, 1.0, 16),
            spec_raw[4:20],
        ).astype(np.float32)
        return self._finalize_spectrum(spec_raw, rms_raw, t, dt, source="browser", chroma_raw=chroma_raw)

    def _finalize_spectrum(
        self,
        spec_raw: np.ndarray,
        rms_raw: float,
        t: float,
        dt: float,
        *,
        source: str,
        chroma_raw: np.ndarray | None = None,
    ) -> AudioFrame:
        # Global + Per-Band Adaptive Gain Control (prevents sub-bass kicks from ducking highs/vocals)
        decay_60 = 0.992 ** (dt * 60.0)
        frame_peak = float(spec_raw.max()) if spec_raw.size else 0.0
        self._agc_peak = max(frame_peak, self._agc_peak * decay_60, 0.08)

        if self.config.per_band_agc:
            self._band_peaks = np.maximum(spec_raw, np.maximum(self._band_peaks * decay_60, 0.06))
            # Blend 55% per-band ceiling + 45% global ceiling so relative dynamics stay musical
            eff_ceil = 0.55 * self._band_peaks + 0.45 * self._agc_peak
            spec_norm = (spec_raw / np.maximum(eff_ceil, 0.06)).clip(0.0, 1.0)
        else:
            spec_norm = (spec_raw / self._agc_peak).clip(0.0, 1.0)

        spec_norm = np.where(spec_norm < self.config.noise_floor, 0.0, spec_norm).astype(np.float32)

        # Asymmetric smoothing (snappy rise, silky release)
        alpha = np.where(spec_norm > self._smooth_spec, 0.65, 0.21)
        self._smooth_spec = (self._smooth_spec + alpha * (spec_norm - self._smooth_spec)).astype(np.float32)

        # Positive spectral flux (low-end weighted for punchy beat detection)
        diff = np.maximum(0.0, self._smooth_spec - self._prev_spec) * self._flux_weights
        flux = min(1.0, max(0.0, float(diff.mean()) * 4.5))
        self._prev_spec[:] = self._smooth_spec

        if len(self._flux_history) == self._flux_history.maxlen:
            old_f = self._flux_history[0]
            self._flux_sum -= old_f
            self._flux_sum_sq -= old_f * old_f
        self._flux_history.append(flux)
        self._flux_sum += flux
        self._flux_sum_sq += flux * flux

        # Real-time HPSS
        percussive, harmonic, perc_ratio, vocal_energy = self._compute_hpss(self._smooth_spec)

        # Isolated percussion band transients (kick / snare / hi-hat)
        s = self._smooth_spec
        low_now = float(s[0:5].mean())
        mid_now = float(s[10:18].mean())
        high_now = float(s[22:32].mean())
        if (low_now - self._prev_low) > 0.07 and low_now > 0.25:
            self._kick_env = 1.0
        else:
            self._kick_env *= math.exp(-dt * 11.0)
        if (mid_now - self._prev_mid) > 0.08 and mid_now > 0.22:
            self._snare_env = 1.0
        else:
            self._snare_env *= math.exp(-dt * 13.0)
        if (high_now - self._prev_high) > 0.06 and high_now > 0.18:
            self._hihat_env = 1.0
        else:
            self._hihat_env *= math.exp(-dt * 18.0)
        self._prev_low, self._prev_mid, self._prev_high = low_now, mid_now, high_now

        # Spectral flatness (geometric mean / arithmetic mean -> 1.0 = noise/cymbals, 0.0 = pure tone)
        eps_spec = s + 1e-4
        geom_mean = math.exp(float(np.log(eps_spec).mean()))
        arith_mean = float(eps_spec.mean())
        flatness = min(1.0, max(0.0, geom_mean / max(arith_mean, 1e-5)))

        # Smooth chromagram + dominant pitch class
        if chroma_raw is not None and chroma_raw.shape == (12,):
            self._chroma_smooth = (0.82 * self._chroma_smooth + 0.18 * chroma_raw).astype(np.float32)
        c_max = float(self._chroma_smooth.max())
        chroma_out = (self._chroma_smooth * (1.0 / c_max)) if c_max > 1e-4 else self._chroma_smooth.copy()
        key_idx = int(np.argmax(chroma_out)) if c_max > 1e-4 else 0

        # Beat & Phase-Locked Tempo Tracking (or External Clock Lock)
        now_mono = time.monotonic()
        downbeat = False
        if now_mono < self._ext_clock_until:
            clock_source = self._ext_clock_source
            self._bpm = self._ext_bpm
            beat_phase = self._ext_beat_phase
            bar_phase = self._ext_bar_phase
            phrase_bar = self._ext_phrase_bar
            beat = beat_phase < self._ext_last_beat_phase
            self._ext_last_beat_phase = beat_phase
            if beat:
                self._beat_pulse = 1.0
                self._beat_counter += 1
                downbeat = bar_phase < 0.25
            else:
                self._beat_pulse *= math.exp(-dt * 8.5)
        else:
            clock_source = "tap" if self.config.bpm_override is not None else "internal"
            n_hist = len(self._flux_history)
            avg_flux = (self._flux_sum / n_hist) if n_hist else 0.1
            if n_hist > 4:
                var = max(0.0, (self._flux_sum_sq / n_hist) - avg_flux * avg_flux)
                std_flux = math.sqrt(var)
            else:
                std_flux = 0.05
            min_gap = 60.0 / 192.0
            beat = False
            if flux > max(0.14, avg_flux + 1.32 * std_flux) and (t - self._last_beat_at) >= min_gap:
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
                        # Soft-lock octave fold into typical 80..175 BPM club window
                        while est < 76.0:
                            est *= 2.0
                        while est > 180.0:
                            est *= 0.5
                        self._bpm = 0.86 * self._bpm + 0.14 * min(185.0, max(70.0, est))
                # Gentle PLL phase nudge toward integer beat
                frac = self._accum_beats % 1.0
                err = frac if frac < 0.5 else frac - 1.0
                self._accum_beats -= 0.22 * err
            else:
                self._beat_pulse *= math.exp(-dt * 8.5)

            self._accum_beats += dt * (self._bpm / 60.0)
            beat_phase = self._accum_beats % 1.0
            bar_int = int(self._accum_beats // 4)
            bar_phase = (self._accum_beats / 4.0) % 1.0
            phrase_bar = (bar_int % 16) + 1
            if bar_int != self._last_bar_int:
                self._last_bar_int = bar_int
                downbeat = True

        sub = float(s[0:4].mean())
        bass = float(s[4:9].mean())
        mid = float(s[9:20].mean())
        high = float(s[20:32].mean())
        rms = min(1.0, max(0.0, max(rms_raw / max(self._agc_peak, 0.15), float(s.mean()) * 1.15)))

        total = float(s.sum()) + 1e-6
        centroid = float(np.dot(s, self._bin_positions) / total)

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
            downbeat=downbeat,
            beat_pulse=float(self._beat_pulse),
            bpm=self._bpm,
            beat_phase=beat_phase,
            bar_phase=bar_phase,
            phrase_bar=phrase_bar,
            spectrum=s.copy(),
            source=source,
            percussive=percussive,
            harmonic=harmonic,
            percussive_ratio=perc_ratio,
            kick=float(self._kick_env),
            snare=float(self._snare_env),
            hihat=float(self._hihat_env),
            vocal_energy=vocal_energy,
            flatness=flatness,
            chroma=chroma_out,
            key_index=key_idx,
            key_name=PITCH_CLASSES[key_idx],
            clock_source=clock_source,
        )

    def _sample_demo(self, t: float, dt: float) -> AudioFrame:
        """Synthesize a rich, musical 16-bar club groove with HPSS, vocals, chords, buildups & drops."""
        groove = DEMO_GROOVES.get(self.config.demo_preset, DEMO_GROOVES["deep_techno"])
        now_mono = time.monotonic()
        if now_mono < self._ext_clock_until:
            bpm = self._ext_bpm
            clock_source = self._ext_clock_source
        else:
            bpm = float(self.config.bpm_override or groove["bpm"])
            clock_source = "tap" if self.config.bpm_override is not None else "internal"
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

        if is_breakdown:
            section_gain = 0.44
        elif is_buildup:
            progress = (phrase_bar - buildup_start + bar_phase) / max(1.0, (buildup_end - buildup_start + 1))
            section_gain = 0.65 + 0.45 * progress
        elif is_drop_bar:
            section_gain = 1.05
        else:
            section_gain = 0.85

        beat = False
        downbeat = False
        if beat_int != self._last_demo_beat_int:
            self._last_demo_beat_int = beat_int
            if not is_breakdown or beat_in_bar == 0:
                beat = True
                self._beat_pulse = 1.0
                self._beat_counter += 1
            if beat_in_bar == 0:
                downbeat = True

        if is_buildup and phrase_bar == buildup_end and (beat_phase % 0.25) < (dt * bpm / 60.0 * 1.4):
            self._beat_pulse = max(self._beat_pulse, 0.78)
        else:
            self._beat_pulse *= math.exp(-dt * 7.8)

        bins = self._bin_positions
        kick_env = math.exp(-beat_phase * 7.5) * (0.20 if is_breakdown else 1.0)
        offbeat_hat = math.exp(-(((beat_phase + 0.5) % 1.0) * 14.0)) * float(groove["hat_sparkle"])
        snare_env = (
            math.exp(-beat_phase * 10.0)
            if (beat_in_bar in (1, 3) and not is_breakdown)
            else (math.exp(-((beat_phase * 4.0) % 1.0) * 9.0) * 0.85 if is_buildup and phrase_bar == buildup_end else 0.0)
        )

        bass_wave = 0.5 + 0.5 * math.sin(self._accum_beats * math.pi * 0.5 + 0.7)
        pad_center = 0.42 + 0.24 * math.sin(self._accum_beats * 0.23)
        if is_buildup:
            progress = (phrase_bar - buildup_start + bar_phase) / max(1.0, (buildup_end - buildup_start + 1))
            pad_center = 0.30 + 0.55 * progress

        # Expressive vocal phrase swell during breakdowns & melodic grooves
        vocal_prob = float(groove.get("vocal_prob", 0.3))
        vocal_phrase = (0.5 + 0.5 * math.sin(self._accum_beats * 0.35 - 0.5)) * (1.25 if is_breakdown else 0.85)
        vocal_energy = float(np.clip(vocal_prob * vocal_phrase, 0.0, 1.0))

        sub_curve = np.exp(-((bins - 0.07) ** 2) / 0.005) * kick_env * float(groove["bass_drive"])
        bass_curve = np.exp(-((bins - 0.20) ** 2) / 0.012) * (0.35 + 0.65 * bass_wave) * float(groove["bass_drive"])
        mid_curve = np.exp(-((bins - pad_center) ** 2) / 0.032) * (0.45 + 0.55 * max(snare_env, vocal_energy))
        high_curve = np.exp(-((bins - 0.84) ** 2) / 0.025) * (0.20 + 0.80 * offbeat_hat)

        shimmer = 0.06 * np.sin(bins * 19.0 + t * 5.2) + 0.06
        spec = np.clip(
            (sub_curve + 0.78 * bass_curve + 0.72 * mid_curve + 0.75 * high_curve + shimmer)
            * section_gain
            * float(self.config.gain),
            0.0,
            1.0,
        ).astype(np.float32)

        self._smooth_spec = (0.45 * self._smooth_spec + 0.55 * spec).astype(np.float32)
        diff = np.maximum(0.0, self._smooth_spec - self._prev_spec)
        flux = float(np.clip(np.mean(diff) * 6.0 + (0.35 if beat else 0.0), 0.0, 1.0))
        self._prev_spec = self._smooth_spec.copy()

        # Synthetic HPSS + chord progression chroma for rich AI VJ testing
        percussive = float(np.clip((0.52 * kick_env + 0.32 * snare_env + 0.28 * offbeat_hat) * section_gain, 0.0, 1.0))
        harm_rich = float(groove.get("harmonic_richness", 0.6))
        harmonic = float(np.clip((0.45 * harm_rich + 0.45 * vocal_energy + 0.25 * bass_wave) * (1.1 if is_breakdown else 0.85), 0.0, 1.0))
        perc_ratio = float(np.clip(percussive / (percussive + harmonic + 1e-5), 0.0, 1.0))

        # 4-bar chord progression (i - VI - III - VII in minor)
        root = int(groove.get("root_note", 9))
        prog_offsets = (0, 8, 3, 10)
        chord_root = (root + prog_offsets[(bar_idx // 2) % 4]) % 12
        chroma = np.full(12, 0.08, dtype=np.float32)
        chroma[chord_root] = 1.0
        chroma[(chord_root + 3) % 12] = 0.72
        chroma[(chord_root + 7) % 12] = 0.84
        chroma[(chord_root + 10) % 12] = 0.35 * harm_rich
        self._chroma_smooth = (0.85 * self._chroma_smooth + 0.15 * chroma).astype(np.float32)

        sub = float(np.mean(self._smooth_spec[0:4]))
        bass = float(np.mean(self._smooth_spec[4:9]))
        mid = float(np.mean(self._smooth_spec[9:20]))
        high = float(np.mean(self._smooth_spec[20:32]))
        rms = float(np.clip(0.32 * sub + 0.28 * bass + 0.24 * mid + 0.16 * high + 0.18 * self._beat_pulse, 0.0, 1.0))
        total = float(np.sum(self._smooth_spec)) + 1e-6
        centroid = float(np.sum(self._smooth_spec * bins) / total)
        flatness = float(np.clip(0.18 + 0.55 * offbeat_hat + (0.35 if is_buildup else 0.0) - 0.15 * harm_rich, 0.05, 0.95))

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
            downbeat=downbeat,
            beat_pulse=float(self._beat_pulse),
            bpm=bpm,
            beat_phase=beat_phase,
            bar_phase=bar_phase,
            phrase_bar=phrase_bar,
            spectrum=self._smooth_spec.copy(),
            source="demo",
            percussive=percussive,
            harmonic=harmonic,
            percussive_ratio=perc_ratio,
            kick=float(np.clip(kick_env * float(groove["bass_drive"]), 0.0, 1.0)),
            snare=float(np.clip(snare_env, 0.0, 1.0)),
            hihat=float(np.clip(offbeat_hat, 0.0, 1.0)),
            vocal_energy=vocal_energy,
            flatness=flatness,
            chroma=self._chroma_smooth.copy(),
            key_index=chord_root,
            key_name=PITCH_CLASSES[chord_root],
            clock_source=clock_source,
        )
