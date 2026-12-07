"""Tier-3 Semantic Auto-VJ Musical Director (AI Lighting Conductor).

Combines Tier-1 Reflex DSP (RMS, HPSS, flux, phrase bars, chromagram) with Tier-2 Real-Time
Music Context AI (Genre, Vibe, Valence/Arousal, Instruments, Embedding Novelty) to choreograph:
- Downbeat & drop-quantized program/palette transitions
- Vibe-steered color palette and motion-style selection
- Automatic multi-layer ELM zone orchestration (e.g., blooming vocal halo & percussive wings)
- Novelty-aware track/section transition sensing without chaotic mid-bar twitching
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .audio import AudioFrame
from .audio_ai import MusicContext

DROP_PROGRAMS = ("plasma_cathedral", "solar_corona", "kinetic_embers", "velvet_strobe")
GROOVE_PROGRAMS = ("neural_pulse", "sub_horizon", "kinetic_embers", "prism_pendulum")
CALM_PROGRAMS = ("abyssal_aurora", "prism_pendulum", "sub_horizon")

DROP_PALETTES = ("solar_flare", "infrared", "ultraviolet", "acid_citrus")
CALM_PALETTES = ("biolume", "glacier", "dune_gold", "monolith")

# Curated vibe -> lighting aesthetic mappings
VIBE_PALETTES: dict[str, tuple[str, ...]] = {
    "dark_hypnotic": ("infrared", "monolith", "ultraviolet"),
    "euphoric_uplifting": ("solar_flare", "biolume", "glacier"),
    "aggressive_kinetic": ("infrared", "acid_citrus", "solar_flare"),
    "warm_groovy": ("dune_gold", "solar_flare", "ultraviolet"),
    "ethereal_dreamy": ("biolume", "glacier", "monolith"),
    "tribal_percussive": ("dune_gold", "acid_citrus", "solar_flare"),
}

GENRE_PROGRAMS: dict[str, tuple[str, ...]] = {
    "techno": ("velvet_strobe", "sub_horizon", "neural_pulse", "plasma_cathedral"),
    "house": ("prism_pendulum", "kinetic_embers", "solar_corona", "abyssal_aurora"),
    "dnb": ("neural_pulse", "plasma_cathedral", "velvet_strobe", "solar_corona"),
    "dubstep": ("sub_horizon", "plasma_cathedral", "solar_corona", "velvet_strobe"),
    "trance": ("abyssal_aurora", "solar_corona", "prism_pendulum", "plasma_cathedral"),
    "hiphop": ("sub_horizon", "kinetic_embers", "velvet_strobe", "prism_pendulum"),
    "funk_disco": ("kinetic_embers", "prism_pendulum", "solar_corona", "neural_pulse"),
    "rock_live": ("kinetic_embers", "plasma_cathedral", "velvet_strobe", "solar_corona"),
    "ambient": ("abyssal_aurora", "prism_pendulum", "sub_horizon"),
}


@dataclass
class ConductorCue:
    """Actionable transition & continuous layer-steering cue emitted by the AI Lighting Director."""

    energy_state: str
    new_program: str | None = None
    new_palette: str | None = None
    trigger_drop_hit: bool = False
    snap_transition: bool = False
    reason: str | None = None
    layer_opacities: dict[str, float] = field(default_factory=dict)
    suggested_hue_shift: float | None = None


class AutoVJConductor:
    """Phrase-aligned & AI-context-steered autonomous lighting director."""

    def __init__(self) -> None:
        self.energy_state: str = "GROOVE"
        self._short_rms: deque[float] = deque(maxlen=45)
        self._long_rms: deque[float] = deque(maxlen=360)
        self._short_sum: float = 0.0
        self._long_sum: float = 0.0
        self._last_change_at: float = 0.0
        self._last_phrase_bar: int = 0
        self._drop_index: int = 0
        self._groove_index: int = 0
        self._calm_index: int = 0
        self._palette_index: int = 0
        self._last_genre: str = "techno"
        self._last_vibe: str = "dark_hypnotic"
        self._vocal_layer_op: float = 0.0
        self._perc_layer_op: float = 0.0
        self.last_cue_reason: str = "Tracking live set"

    def _pick_palette(self, context: MusicContext | None, *, calm: bool) -> str:
        if context is not None and context.vibe in VIBE_PALETTES:
            pool = VIBE_PALETTES[context.vibe]
        else:
            pool = CALM_PALETTES if calm else DROP_PALETTES
        pal = pool[self._palette_index % len(pool)]
        self._palette_index += 1
        return pal

    def _pick_program(
        self,
        pool: tuple[str, ...],
        idx_attr: str,
        current_program: str,
        context: MusicContext | None,
    ) -> str:
        effective_pool = pool
        if context is not None and context.genre in GENRE_PROGRAMS and pool is GROOVE_PROGRAMS:
            effective_pool = GENRE_PROGRAMS[context.genre]
        idx = getattr(self, idx_attr)
        chosen = effective_pool[idx % len(effective_pool)]
        if chosen == current_program:
            idx += 1
            chosen = effective_pool[idx % len(effective_pool)]
        setattr(self, idx_attr, idx + 1)
        return chosen

    def evaluate(
        self,
        audio: AudioFrame,
        *,
        enabled: bool,
        aggression: float,
        current_program: str,
        now: float,
        context: MusicContext | None = None,
        vibe_steering: bool = True,
        key_hue_shift: bool = False,
    ) -> ConductorCue:
        rms_v = float(audio.rms)
        if len(self._short_rms) == self._short_rms.maxlen:
            self._short_sum -= self._short_rms[0]
        self._short_rms.append(rms_v)
        self._short_sum += rms_v

        if len(self._long_rms) == self._long_rms.maxlen:
            self._long_sum -= self._long_rms[0]
        self._long_rms.append(rms_v)
        self._long_sum += rms_v

        short_avg = self._short_sum / len(self._short_rms)
        long_avg = self._long_sum / len(self._long_rms) if self._long_rms else max(0.2, rms_v)
        ratio = short_avg / max(0.08, long_avg)

        arousal = context.arousal if context is not None else short_avg
        novelty = context.novelty if context is not None else 0.0

        prev_state = self.energy_state
        # Musical energy state classification (enhanced with HPSS + AI arousal)
        if short_avg < 0.22 and arousal < 0.34:
            self.energy_state = "AMBIENT"
        elif (ratio < 0.72 and audio.sub < 0.30) or (context is not None and context.vocal_presence > 0.68 and audio.kick < 0.25 and ratio < 0.88):
            self.energy_state = "BREAKDOWN"
        elif (ratio > 1.18 and max(audio.sub, audio.kick) > 0.45 and audio.beat) or (
            prev_state == "BUILDUP" and audio.phrase_bar == 1 and audio.beat
        ):
            self.energy_state = "DROP"
        elif (audio.phrase_bar >= 13 and (audio.centroid > 0.45 or audio.snare > 0.35)) or (
            audio.flux > 0.48 and ratio > 1.06
        ):
            self.energy_state = "BUILDUP"
        elif prev_state == "DROP" and (now - self._last_change_at) < 6.0:
            self.energy_state = "DROP"
        else:
            self.energy_state = "GROOVE"

        cue = ConductorCue(energy_state=self.energy_state)

        # Smooth continuous layer-steering (Vocal Halo + Percussive Wing Accent) when Auto-VJ + vibe_steering enabled
        if enabled and vibe_steering:
            vocal_sig = max(audio.vocal_energy, context.vocal_presence if context is not None else 0.0)
            target_vocal = float(np.clip((vocal_sig - 0.32) * 1.45, 0.0, 0.82))
            if self.energy_state in ("BREAKDOWN", "AMBIENT"):
                target_vocal = max(target_vocal, float(np.clip(audio.harmonic * 0.75, 0.0, 0.72)))

            perc_sig = max(audio.percussive, (context.instruments.get("drums", 0.0) if context else 0.0))
            if self.energy_state in ("DROP", "BUILDUP"):
                target_perc = float(np.clip((perc_sig - 0.28) * 1.35, 0.0, 0.85))
            elif self.energy_state == "GROOVE":
                target_perc = float(np.clip((perc_sig - 0.45) * 1.1, 0.0, 0.48))
            else:
                target_perc = 0.0

            self._vocal_layer_op = 0.90 * self._vocal_layer_op + 0.10 * target_vocal
            self._perc_layer_op = 0.86 * self._perc_layer_op + 0.14 * target_perc
            cue.layer_opacities["layer-harmonic"] = round(self._vocal_layer_op, 3)
            cue.layer_opacities["layer-percussive"] = round(self._perc_layer_op, 3)

            if key_hue_shift:
                # Subtle +/- 28 deg harmonic synesthesia linked to dominant pitch class
                cue.suggested_hue_shift = round(((audio.key_index / 12.0) - 0.5) * 56.0, 1)

        if not enabled:
            self._last_phrase_bar = audio.phrase_bar
            return cue

        min_cooldown = max(5.5, 22.0 - 15.0 * float(np.clip(aggression, 0.0, 1.0)))
        phrase_downbeat = audio.phrase_bar == 1 and self._last_phrase_bar != 1
        self._last_phrase_bar = audio.phrase_bar

        # 1. Explosive DROP transition
        if self.energy_state == "DROP" and prev_state in ("BUILDUP", "BREAKDOWN") and (now - self._last_change_at) >= 4.0:
            next_prog = self._pick_program(DROP_PROGRAMS, "_drop_index", current_program, context)
            next_pal = self._pick_palette(context, calm=False)
            self._last_change_at = now
            vibe_tag = f" [{context.genre}/{context.vibe}]" if context else ""
            self.last_cue_reason = f"Drop impact{vibe_tag} → {next_prog}"
            cue.new_program = next_prog
            cue.new_palette = next_pal
            cue.trigger_drop_hit = True
            cue.snap_transition = True
            cue.reason = self.last_cue_reason
            return cue

        # 2. Breakdown / Ambient atmospheric shift
        if self.energy_state in ("BREAKDOWN", "AMBIENT") and prev_state not in ("BREAKDOWN", "AMBIENT"):
            if (now - self._last_change_at) >= min_cooldown * 0.7:
                next_prog = self._pick_program(CALM_PROGRAMS, "_calm_index", current_program, context)
                next_pal = self._pick_palette(context, calm=True)
                self._last_change_at = now
                label = "Vocal breakdown" if (context and context.vocal_presence > 0.55) else "Breakdown drift"
                self.last_cue_reason = f"{label} → {next_prog}"
                cue.new_program = next_prog
                cue.new_palette = next_pal
                cue.reason = self.last_cue_reason
                return cue

        # 3. Real track/vibe change detected by AI embedding novelty on a downbeat
        if (
            context is not None
            and vibe_steering
            and (audio.downbeat or phrase_downbeat)
            and (now - self._last_change_at) >= min_cooldown * 0.85
            and (novelty > 0.52 or context.genre != self._last_genre or context.vibe != self._last_vibe)
        ):
            self._last_genre = context.genre
            self._last_vibe = context.vibe
            next_prog = self._pick_program(GROOVE_PROGRAMS, "_groove_index", current_program, context)
            next_pal = self._pick_palette(context, calm=(self.energy_state in ("AMBIENT", "BREAKDOWN")))
            self._last_change_at = now
            self.last_cue_reason = f"AI vibe shift ({context.genre} · {context.vibe}) → {next_prog}"
            cue.new_program = next_prog
            cue.new_palette = next_pal
            cue.reason = self.last_cue_reason
            return cue

        # 4. Phrase-aligned gentle evolution on bar 1
        if phrase_downbeat and (now - self._last_change_at) >= min_cooldown:
            pool = DROP_PROGRAMS if self.energy_state == "DROP" else GROOVE_PROGRAMS
            next_prog = self._pick_program(pool, "_groove_index", current_program, context)
            self._last_change_at = now
            self.last_cue_reason = f"16-bar phrase shift → {next_prog}"
            cue.new_program = next_prog
            if self._groove_index % 2 == 0:
                cue.new_palette = self._pick_palette(context, calm=False)
            cue.reason = self.last_cue_reason
            return cue

        return cue

    def status(self) -> dict[str, Any]:
        return {
            "energy_state": self.energy_state,
            "last_cue_reason": self.last_cue_reason,
            "vocal_layer_gain": round(self._vocal_layer_op, 2),
            "perc_layer_gain": round(self._perc_layer_op, 2),
        }
