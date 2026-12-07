"""Tier-2 Real-Time Music Context AI Engine (Genre, Instruments, Mood/Vibe, Valence/Arousal, Novelty).

Runs asynchronously in a low-priority background thread (2–4 Hz) reading from ``AudioAnalyzer``
so the 60 FPS LED render & DDP/sACN loop never blocks.

Pluggable inference backends (auto-selected in priority order):
1. ``rknn_npu`` — Rockchip RK3566 / RK3588 NPU via ``rknnlite`` running compiled ``discogs-effnet.rknn``
   (~20–40 ms per hop with near-zero CPU overhead on Radxa Zero 3W 4GB!) + lightweight head models.
2. ``onnx_cpu`` — ``onnxruntime`` running Essentia ``discogs-effnet`` + shared classification heads
   (``genre_discogs400``, ``mtg_jamendo_instrument``, ``mtg_jamendo_moodtheme``, ``voice_instrumental``)
   using a pure-NumPy 96-band log-mel spectrogram frontend (zero TensorFlow/librosa dependency).
3. ``dsp_heuristic`` — Zero-dependency real-time acoustic intelligence synthesizing genre, vibe,
   instruments, valence/arousal, and embedding novelty directly from Tier-1 HPSS, chroma & Mel DSP.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audio import DEMO_GROOVES, AudioAnalyzer, AudioFrame
from .config import AudioAIConfig

logger = logging.getLogger(__name__)

GENRE_ARCHETYPES: tuple[str, ...] = (
    "techno",
    "house",
    "dnb",
    "dubstep",
    "trance",
    "hiphop",
    "funk_disco",
    "rock_live",
    "ambient",
)

INSTRUMENT_CHANNELS: tuple[str, ...] = (
    "drums",
    "bass",
    "synth",
    "vocals",
    "guitar",
    "piano",
    "brass",
    "strings",
)

VIBE_PROFILES: tuple[str, ...] = (
    "dark_hypnotic",
    "euphoric_uplifting",
    "aggressive_kinetic",
    "warm_groovy",
    "ethereal_dreamy",
    "tribal_percussive",
)

# Maps Discogs400 substrings -> PRISM lighting genre archetypes
_DISCOGS_TO_ARCHETYPE: tuple[tuple[str, str], ...] = (
    ("techno", "techno"),
    ("industrial", "techno"),
    ("ebm", "techno"),
    ("minimal", "techno"),
    ("electro", "techno"),
    ("house", "house"),
    ("garage", "house"),
    ("drum n bass", "dnb"),
    ("jungle", "dnb"),
    ("breakbeat", "dnb"),
    ("breaks", "dnb"),
    ("dubstep", "dubstep"),
    ("bass", "dubstep"),
    ("hardstyle", "dubstep"),
    ("gabber", "dubstep"),
    ("trance", "trance"),
    ("psy-trance", "trance"),
    ("progressive", "trance"),
    ("synth-pop", "trance"),
    ("hip hop", "hiphop"),
    ("trap", "hiphop"),
    ("rap", "hiphop"),
    ("rnb", "hiphop"),
    ("funk", "funk_disco"),
    ("disco", "funk_disco"),
    ("soul", "funk_disco"),
    ("jazz", "funk_disco"),
    ("afrobeat", "funk_disco"),
    ("rock", "rock_live"),
    ("metal", "rock_live"),
    ("punk", "rock_live"),
    ("indie", "rock_live"),
    ("ambient", "ambient"),
    ("downtempo", "ambient"),
    ("drone", "ambient"),
    ("new age", "ambient"),
    ("classical", "ambient"),
)

_JAMENDO_TO_INSTRUMENT: dict[str, str] = {
    "drums": "drums",
    "drummachine": "drums",
    "percussion": "drums",
    "bongo": "drums",
    "bass": "bass",
    "doublebass": "bass",
    "synthesizer": "synth",
    "pad": "synth",
    "keyboard": "piano",
    "piano": "piano",
    "electricpiano": "piano",
    "organ": "piano",
    "voice": "vocals",
    "vocal": "vocals",
    "choir": "vocals",
    "guitar": "guitar",
    "electricguitar": "guitar",
    "acousticguitar": "guitar",
    "saxophone": "brass",
    "trumpet": "brass",
    "trombone": "brass",
    "brass": "brass",
    "horn": "brass",
    "violin": "strings",
    "cello": "strings",
    "strings": "strings",
    "viola": "strings",
    "harp": "strings",
}


@dataclass
class MusicContext:
    """High-level real-time musical semantics powering PRISM's AI Lighting Director."""

    timestamp: float = 0.0
    backend: str = "dsp_heuristic"
    inference_ms: float = 0.0
    genre: str = "techno"
    raw_genre: str = "Deep Techno"
    genre_scores: dict[str, float] = field(default_factory=lambda: {"techno": 0.8})
    vibe: str = "dark_hypnotic"
    valence: float = 0.38  # 0 = dark/tense, 1 = bright/euphoric
    arousal: float = 0.65  # 0 = calm/ambient, 1 = explosive/high energy
    danceability: float = 0.78
    vocal_presence: float = 0.12
    instruments: dict[str, float] = field(
        default_factory=lambda: {k: 0.0 for k in INSTRUMENT_CHANNELS}
    )
    active_instruments: list[str] = field(default_factory=lambda: ["drums", "bass", "synth"])
    novelty: float = 0.0  # 0..1 cosine distance spike on real track/section transitions
    confidence: float = 0.65

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["inference_ms"] = round(float(self.inference_ms), 1)
        d["valence"] = round(float(self.valence), 3)
        d["arousal"] = round(float(self.arousal), 3)
        d["danceability"] = round(float(self.danceability), 3)
        d["vocal_presence"] = round(float(self.vocal_presence), 3)
        d["novelty"] = round(float(self.novelty), 3)
        d["confidence"] = round(float(self.confidence), 2)
        d["genre_scores"] = {k: round(float(v), 3) for k, v in self.genre_scores.items()}
        d["instruments"] = {k: round(float(v), 3) for k, v in self.instruments.items()}
        return d


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = 16000,
    n_fft: int = 512,
    n_mels: int = 96,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Pure-NumPy triangular Mel filterbank `(n_mels, n_fft // 2 + 1)` matching Essentia MusiCNN/EffNet."""
    fmax_v = float(fmax if fmax is not None else sr * 0.5)
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr * 0.5, n_freqs, dtype=np.float32)

    mel_pts = np.linspace(
        float(_hz_to_mel(np.array([fmin]))[0]),
        float(_hz_to_mel(np.array([fmax_v]))[0]),
        n_mels + 2,
        dtype=np.float32,
    )
    hz_pts = _mel_to_hz(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        if f_c > f_l:
            up = (fft_freqs - f_l) / (f_c - f_l)
        else:
            up = np.zeros_like(fft_freqs)
        if f_r > f_c:
            down = (f_r - fft_freqs) / (f_r - f_c)
        else:
            down = np.zeros_like(fft_freqs)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
        # Slaney-like area normalization
        enorm = 2.0 / max(1e-6, f_r - f_l)
        fb[m] *= enorm
    return fb


_MEL_FB_96 = build_mel_filterbank(sr=16000, n_fft=512, n_mels=96)
_HANN_512 = np.hanning(512).astype(np.float32)


def compute_effnet_mel_patch(pcm_16k: np.ndarray, patch_frames: int = 128) -> np.ndarray:
    """Extract a `(1, patch_frames, 96)` float32 log-mel patch compatible with Essentia `discogs-effnet`."""
    n_fft = 512
    hop = 256
    min_samples = n_fft + (patch_frames - 1) * hop
    if len(pcm_16k) < min_samples:
        pcm = np.pad(pcm_16k, (min_samples - len(pcm_16k), 0))
    else:
        pcm = pcm_16k[-min_samples:]

    # Strided framing in pure NumPy
    frames = np.lib.stride_tricks.sliding_window_view(pcm, n_fft)[::hop][:patch_frames]
    windowed = frames * _HANN_512[None, :]
    power = np.abs(np.fft.rfft(windowed, axis=1)) ** 2
    mel = power @ _MEL_FB_96.T
    log_mel = np.log10(1.0 + 10000.0 * np.maximum(mel, 0.0)).astype(np.float32)
    return log_mel[None, :, :]


def _classify_vibe(valence: float, arousal: float, perc_ratio: float, vocal: float) -> str:
    """Map continuous (Valence, Arousal, Percussive Ratio, Vocal Presence) into a lighting vibe."""
    if arousal < 0.34:
        return "ethereal_dreamy"
    if arousal > 0.72 and valence < 0.48:
        return "aggressive_kinetic"
    if perc_ratio > 0.64 and valence < 0.52:
        return "tribal_percussive" if arousal > 0.56 else "dark_hypnotic"
    if valence >= 0.58 and (arousal > 0.62 or vocal > 0.48):
        return "euphoric_uplifting"
    if valence >= 0.48:
        return "warm_groovy"
    return "dark_hypnotic"


def _cosine_novelty(prev: np.ndarray | None, curr: np.ndarray) -> float:
    if prev is None or prev.shape != curr.shape:
        return 0.0
    n1 = float(np.linalg.norm(prev))
    n2 = float(np.linalg.norm(curr))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    sim = float(np.dot(prev, curr) / (n1 * n2))
    return float(np.clip((1.0 - sim) * 1.8, 0.0, 1.0))


class _NeuralBackbone:
    """Optional Essentia `discogs-effnet` backbone + multi-head runner (RK3566 NPU RKNN or ONNX CPU)."""

    def __init__(self, models_dir: Path, prefer: str = "auto") -> None:
        self.models_dir = models_dir
        self.backend_name: str | None = None
        self._rknn: Any = None
        self._onnx_backbone: Any = None
        self._backbone_input_name: str = ""
        self._heads: dict[str, tuple[Any, list[str]]] = {}
        self._try_load(prefer)

    @property
    def ready(self) -> bool:
        return self.backend_name is not None

    def _load_labels(self, stem: str) -> list[str]:
        meta = self.models_dir / f"{stem}.json"
        if meta.exists():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                if isinstance(data.get("classes"), list):
                    return [str(c) for c in data["classes"]]
            except Exception:
                pass
        return []

    def _try_load(self, prefer: str) -> None:
        if not self.models_dir.exists():
            return

        # 1. Try Rockchip RK3566 / RK3588 NPU via rknnlite
        rknn_path = self.models_dir / "discogs-effnet-rk3566.rknn"
        if not rknn_path.exists():
            rknn_path = self.models_dir / "discogs-effnet.rknn"
        if prefer in ("auto", "rknn") and rknn_path.exists():
            try:
                from rknnlite.api import RKNNLite  # type: ignore[import-untyped]

                rknn = RKNNLite()
                if rknn.load_rknn(str(rknn_path)) == 0 and rknn.init_runtime() == 0:
                    self._rknn = rknn
                    self.backend_name = "rknn_npu"
                    logger.info("Loaded RK3566 NPU audio backbone: %s", rknn_path)
            except Exception as exc:
                logger.info("RKNN NPU unavailable (%s); checking ONNX CPU", exc)

        # 2. Try ONNX Runtime (works on Pi 5, Radxa CPU, Linux/Mac/x86)
        onnx_path = self.models_dir / "discogs-effnet-bs64-1.onnx"
        if not onnx_path.exists():
            onnx_path = self.models_dir / "discogs-effnet.onnx"
        if self.backend_name is None and prefer in ("auto", "onnx") and onnx_path.exists():
            try:
                import onnxruntime as ort  # type: ignore[import-untyped]

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
                self._onnx_backbone = sess
                self._backbone_input_name = sess.get_inputs()[0].name
                self.backend_name = "onnx_cpu"
                logger.info("Loaded ONNX audio backbone: %s", onnx_path)
            except Exception as exc:
                logger.warning("Failed to load ONNX backbone %s: %s", onnx_path, exc)

        if self.backend_name is None:
            return

        # 3. Load lightweight shared classification heads (each <1 MB, ~1 ms on CPU)
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]

            head_specs = (
                ("genre", "genre_discogs400-discogs-effnet-1"),
                ("instrument", "mtg_jamendo_instrument-discogs-effnet-1"),
                ("mood", "mtg_jamendo_moodtheme-discogs-effnet-1"),
                ("voice", "voice_instrumental-discogs-effnet-1"),
                ("danceability", "danceability-discogs-effnet-1"),
                ("valence_arousal", "deam-msd-musicnn-2"),
            )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            for key, stem in head_specs:
                hpath = self.models_dir / f"{stem}.onnx"
                if hpath.exists():
                    sess = ort.InferenceSession(str(hpath), sess_options=opts, providers=["CPUExecutionProvider"])
                    self._heads[key] = (sess, self._load_labels(stem))
                    logger.info("Loaded audio AI head '%s' (%d classes)", key, len(self._heads[key][1]))
        except Exception as exc:
            logger.debug("Optional ONNX head load skipped: %s", exc)

    def infer(self, pcm_16k: np.ndarray) -> dict[str, Any] | None:
        if not self.ready:
            return None

        patch = compute_effnet_mel_patch(pcm_16k, patch_frames=128)
        embedding: np.ndarray | None = None

        if self._rknn is not None:
            outputs = self._rknn.inference(inputs=[patch])
            if outputs:
                # Pick the 1280-dim embedding tensor if multiple outputs exist
                embedding = max(outputs, key=lambda a: a.size).reshape(1, -1).astype(np.float32)
        elif self._onnx_backbone is not None:
            outputs = self._onnx_backbone.run(None, {self._backbone_input_name: patch})
            if outputs:
                # Essentia discogs-effnet outputs (activations, embeddings[1280])
                embedding = outputs[-1].reshape(1, -1).astype(np.float32)

        if embedding is None:
            return None

        result: dict[str, Any] = {"embedding": embedding[0], "backend": self.backend_name}
        for key, (sess, labels) in self._heads.items():
            try:
                inp = sess.get_inputs()[0].name
                probs = np.asarray(sess.run(None, {inp: embedding})[0]).reshape(-1)
                result[key] = (probs, labels)
            except Exception:
                continue
        return result

    def close(self) -> None:
        if self._rknn is not None:
            try:
                self._rknn.release()
            except Exception:
                pass
            self._rknn = None


class MusicContextAnalyzer:
    """Asynchronous Tier-2 music semantics engine feeding PRISM's AI Lighting Director."""

    def __init__(self, analyzer: AudioAnalyzer, config: AudioAIConfig) -> None:
        self.analyzer = analyzer
        self.config = config
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._history: deque[AudioFrame] = deque(maxlen=48)
        self._prev_embedding: np.ndarray | None = None
        self._context = MusicContext(timestamp=time.monotonic())

        repo_root = Path(__file__).resolve().parent.parent
        models_path = Path(config.models_dir)
        if not models_path.is_absolute():
            models_path = repo_root / models_path

        self._neural = _NeuralBackbone(models_path, prefer=config.backend) if config.backend != "dsp" else None
        if self._neural and self._neural.ready:
            self._context.backend = str(self._neural.backend_name)
        self._context_dict: dict[str, Any] = self._context.to_dict()

    @property
    def context(self) -> MusicContext:
        with self._lock:
            return self._context

    @property
    def context_dict(self) -> dict[str, Any]:
        with self._lock:
            return self._context_dict

    @property
    def backend_name(self) -> str:
        if self._neural and self._neural.ready:
            return str(self._neural.backend_name)
        return "dsp_heuristic"

    def observe_frame(self, frame: AudioFrame) -> None:
        """Record Tier-1 DSP frames (non-blocking O(1) ring append from 60 FPS loop)."""
        self._history.append(frame)

    def start(self) -> None:
        if not self.config.enabled or self._thread is not None:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="prism-audio-ai", daemon=True)
        self._thread.start()
        logger.info("Music Context AI started (backend=%s, hop=%.2fs)", self.backend_name, self.config.hop_seconds)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._neural is not None:
            self._neural.close()

    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            try:
                self.step_once(now=t0)
            except Exception as exc:
                logger.debug("MusicContextAnalyzer step error: %s", exc)
            elapsed = time.monotonic() - t0
            wait = max(0.08, self.config.hop_seconds - elapsed)
            self._stop_evt.wait(wait)

    def step_once(self, now: float | None = None) -> MusicContext:
        """Run one synchronous analysis hop (safe for tests and background worker)."""
        t0 = time.monotonic()
        ts = now if now is not None else t0
        frames = list(self._history)
        if not frames:
            frames = [self.analyzer.last_frame]

        # Try neural RKNN/ONNX path first when live PCM & models are active
        neural_out: dict[str, Any] | None = None
        if self._neural and self._neural.ready:
            pcm, is_live = self.analyzer.get_pcm_window(seconds=self.config.window_seconds, target_sr=16000)
            if is_live:
                neural_out = self._neural.infer(pcm)

        if neural_out is not None:
            raw_ctx = self._from_neural(neural_out, frames, ts, (time.monotonic() - t0) * 1000.0)
        else:
            raw_ctx = self._from_dsp_heuristics(frames, ts, (time.monotonic() - t0) * 1000.0)

        # Smooth continuous vibe signals via EWMA so lighting transitions stay silky
        alpha = float(np.clip(self.config.smoothing, 0.05, 0.95))
        with self._lock:
            prev = self._context
            blended_inst = {
                k: prev.instruments.get(k, 0.0) * (1.0 - alpha) + raw_ctx.instruments.get(k, 0.0) * alpha
                for k in INSTRUMENT_CHANNELS
            }
            blended_genres = {
                k: prev.genre_scores.get(k, 0.0) * (1.0 - alpha) + raw_ctx.genre_scores.get(k, 0.0) * alpha
                for k in GENRE_ARCHETYPES
            }
            top_genre = max(blended_genres, key=lambda g: blended_genres[g])
            active_inst = [
                k for k, v in sorted(blended_inst.items(), key=lambda kv: kv[1], reverse=True) if v >= 0.34
            ][:4]
            if not active_inst:
                active_inst = [max(blended_inst, key=lambda k: blended_inst[k])]

            valence = prev.valence * (1.0 - alpha) + raw_ctx.valence * alpha
            arousal = prev.arousal * (1.0 - alpha) + raw_ctx.arousal * alpha
            vocal = prev.vocal_presence * (1.0 - alpha) + raw_ctx.vocal_presence * alpha
            dance = prev.danceability * (1.0 - alpha) + raw_ctx.danceability * alpha
            perc_avg = float(np.mean([f.percussive_ratio for f in frames]))

            self._context = MusicContext(
                timestamp=ts,
                backend=raw_ctx.backend,
                inference_ms=raw_ctx.inference_ms,
                genre=top_genre,
                raw_genre=raw_ctx.raw_genre,
                genre_scores=blended_genres,
                vibe=_classify_vibe(valence, arousal, perc_ratio=perc_avg, vocal=vocal),
                valence=valence,
                arousal=arousal,
                danceability=dance,
                vocal_presence=vocal,
                instruments=blended_inst,
                active_instruments=active_inst,
                novelty=raw_ctx.novelty,
                confidence=raw_ctx.confidence,
            )
            self._context_dict = self._context.to_dict()
            return self._context

    def _from_neural(
        self,
        out: dict[str, Any],
        frames: list[AudioFrame],
        ts: float,
        elapsed_ms: float,
    ) -> MusicContext:
        emb = out["embedding"]
        novelty = _cosine_novelty(self._prev_embedding, emb)
        self._prev_embedding = emb.copy()

        # Start from DSP baseline, then override with neural head probabilities where loaded
        base = self._from_dsp_heuristics(frames, ts, elapsed_ms)
        base.backend = str(out.get("backend", "onnx_cpu"))
        base.novelty = novelty
        base.confidence = 0.88

        if "genre" in out:
            probs, labels = out["genre"]
            scores = {g: 0.02 for g in GENRE_ARCHETYPES}
            if labels and len(labels) == len(probs):
                top_idx = int(np.argmax(probs))
                base.raw_genre = labels[top_idx]
                for lbl, p in zip(labels, probs):
                    low = lbl.lower()
                    for needle, arch in _DISCOGS_TO_ARCHETYPE:
                        if needle in low:
                            scores[arch] = max(scores[arch], float(p))
                            break
                total = sum(scores.values()) + 1e-6
                base.genre_scores = {k: v / total for k, v in scores.items()}
                base.genre = max(base.genre_scores, key=lambda g: base.genre_scores[g])

        if "instrument" in out:
            probs, labels = out["instrument"]
            inst = {k: 0.05 for k in INSTRUMENT_CHANNELS}
            for lbl, p in zip(labels, probs):
                mapped = _JAMENDO_TO_INSTRUMENT.get(lbl.lower().strip())
                if mapped:
                    inst[mapped] = max(inst[mapped], float(p))
            base.instruments = inst

        if "voice" in out:
            probs, labels = out["voice"]
            for lbl, p in zip(labels, probs):
                if "voice" in lbl.lower():
                    base.vocal_presence = float(np.clip(p, 0.0, 1.0))
                    base.instruments["vocals"] = max(base.instruments.get("vocals", 0.0), base.vocal_presence)

        if "danceability" in out:
            probs, labels = out["danceability"]
            for lbl, p in zip(labels, probs):
                if "danceable" in lbl.lower() and "not" not in lbl.lower():
                    base.danceability = float(np.clip(p, 0.0, 1.0))

        if "mood" in out:
            probs, labels = out["mood"]
            bright_tags = ("happy", "uplifting", "party", "energetic", "summer", "fun", "groovy", "positive")
            dark_tags = ("dark", "heavy", "dramatic", "melancholic", "sad", "deep", "horror")
            bright = sum(float(p) for l, p in zip(labels, probs) if any(t in l.lower() for t in bright_tags))
            dark = sum(float(p) for l, p in zip(labels, probs) if any(t in l.lower() for t in dark_tags))
            if (bright + dark) > 0.05:
                base.valence = float(np.clip(bright / (bright + dark), 0.05, 0.95))

        return base

    def _from_dsp_heuristics(self, frames: list[AudioFrame], ts: float, elapsed_ms: float) -> MusicContext:
        """Fast real-time acoustic intelligence derived from Tier-1 HPSS, Mel bands, chroma & BPM."""
        rms = float(np.mean([f.rms for f in frames]))
        sub = float(np.mean([f.sub for f in frames]))
        bass = float(np.mean([f.bass for f in frames]))
        mid = float(np.mean([f.mid for f in frames]))
        high = float(np.mean([f.high for f in frames]))
        flux = float(np.mean([f.flux for f in frames]))
        centroid = float(np.mean([f.centroid for f in frames]))
        perc = float(np.mean([f.percussive for f in frames]))
        harm = float(np.mean([f.harmonic for f in frames]))
        perc_ratio = float(np.mean([f.percussive_ratio for f in frames]))
        kick = float(np.mean([f.kick for f in frames]))
        snare = float(np.mean([f.snare for f in frames]))
        hihat = float(np.mean([f.hihat for f in frames]))
        vocal_e = float(np.mean([f.vocal_energy for f in frames]))
        flatness = float(np.mean([f.flatness for f in frames]))
        bpm = float(frames[-1].bpm)
        chroma_avg = np.mean([f.chroma for f in frames], axis=0)

        # 16-dim acoustic descriptor embedding for genuine novelty detection
        emb = np.array(
            [rms, sub, bass, mid, high, flux, centroid, perc, harm, vocal_e, flatness, bpm / 180.0, *chroma_avg[:4]],
            dtype=np.float32,
        )
        novelty = _cosine_novelty(self._prev_embedding, emb)
        self._prev_embedding = emb

        # Estimate instrument activation probabilities
        drums_p = float(np.clip(0.55 * perc + 0.35 * kick + 0.30 * snare + 0.25 * hihat, 0.0, 1.0))
        bass_p = float(np.clip(0.65 * sub + 0.55 * bass, 0.0, 1.0))
        synth_p = float(np.clip(0.55 * harm + 0.35 * mid + 0.25 * (1.0 - flatness), 0.0, 1.0))
        vocals_p = float(np.clip(vocal_e * 1.15 * (1.0 - 0.35 * flatness), 0.0, 1.0))
        # Guitar/piano/brass/strings separated by harmonic density, centroid & chroma spread
        chroma_spread = float(np.std(chroma_avg))
        guitar_p = float(np.clip(mid * 0.65 * (0.4 + flatness) * (1.0 - 0.4 * sub), 0.0, 0.85))
        piano_p = float(np.clip(harm * 0.72 * (1.0 - flatness) * (0.5 + chroma_spread), 0.0, 0.85))
        brass_p = float(np.clip(mid * 0.45 * centroid * (1.0 - perc_ratio * 0.5), 0.0, 0.75))
        strings_p = float(np.clip(harm * 0.78 * (1.0 - perc_ratio) * (0.5 + 0.5 * high), 0.0, 0.85))

        instruments = {
            "drums": drums_p,
            "bass": bass_p,
            "synth": synth_p,
            "vocals": vocals_p,
            "guitar": guitar_p,
            "piano": piano_p,
            "brass": brass_p,
            "strings": strings_p,
        }

        # Estimate genre probability distribution from BPM + spectral/rhythmic profile
        def _gauss(x: float, mu: float, sigma: float) -> float:
            return math.exp(-((x - mu) ** 2) / (2.0 * sigma * sigma))

        scores = {
            "techno": _gauss(bpm, 130.0, 10.0) * (0.5 + 0.6 * sub + 0.4 * perc_ratio) * (1.1 - 0.5 * vocals_p),
            "house": _gauss(bpm, 123.0, 8.0) * (0.45 + 0.45 * vocals_p + 0.4 * harm),
            "dnb": _gauss(bpm, 172.0, 14.0) * (0.55 + 0.6 * hihat + 0.4 * perc),
            "dubstep": _gauss(bpm, 140.0, 12.0) * (0.55 + 0.75 * sub + 0.5 * flatness),
            "trance": _gauss(bpm, 134.0, 14.0) * (0.45 + 0.65 * harm + 0.55 * vocals_p),
            "hiphop": _gauss(bpm, 94.0, 14.0) * (0.45 + 0.65 * sub + 0.55 * vocals_p),
            "funk_disco": _gauss(bpm, 115.0, 12.0) * (0.4 + 0.5 * mid + 0.45 * snare),
            "rock_live": _gauss(bpm, 125.0, 25.0) * (0.35 + 0.6 * guitar_p + 0.4 * flatness) * (1.0 - 0.5 * sub),
            "ambient": (1.0 - rms * 0.75) * (0.5 + 0.75 * harm) * (1.0 - 0.65 * perc_ratio),
        }

        # If running built-in demo synth, bias softly toward the active groove's musical character
        raw_genre = "Live Acoustic Analysis"
        if frames[-1].source == "demo":
            groove = DEMO_GROOVES.get(self.analyzer.config.demo_preset, {})
            hint = groove.get("genre_hint")
            if hint in scores:
                scores[str(hint)] += 0.55
            raw_genre = str(groove.get("label", "Club Synth"))

        total = sum(scores.values()) + 1e-6
        norm_scores = {k: float(v / total) for k, v in scores.items()}
        top_genre = max(norm_scores, key=lambda g: norm_scores[g])

        arousal = float(np.clip(0.42 * rms + 0.32 * perc + 0.20 * flux + 0.16 * (bpm / 175.0), 0.05, 0.99))
        valence = float(
            np.clip(0.32 + 0.42 * centroid + 0.28 * harm + 0.22 * vocals_p - 0.34 * sub - 0.18 * flatness, 0.05, 0.95)
        )
        danceability = float(np.clip(0.35 + 0.45 * perc_ratio + 0.30 * _gauss(bpm, 126.0, 22.0), 0.1, 0.98))

        active_inst = [k for k, v in sorted(instruments.items(), key=lambda kv: kv[1], reverse=True) if v >= 0.35][:4]
        return MusicContext(
            timestamp=ts,
            backend="dsp_heuristic",
            inference_ms=elapsed_ms,
            genre=top_genre,
            raw_genre=raw_genre,
            genre_scores=norm_scores,
            vibe=_classify_vibe(valence, arousal, perc_ratio, vocals_p),
            valence=valence,
            arousal=arousal,
            danceability=danceability,
            vocal_presence=vocals_p,
            instruments=instruments,
            active_instruments=active_inst or ["drums"],
            novelty=novelty,
            confidence=0.68,
        )
