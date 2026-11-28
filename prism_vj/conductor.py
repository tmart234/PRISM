"""Auto-VJ Musical Director (AI Set Conductor).

Continuously tracks rolling audio energy, spectral flux acceleration, and musical phrase bars
to classify the set into ``AMBIENT``, ``GROOVE``, ``BUILDUP``, ``DROP``, or ``BREAKDOWN``,
and choreographs seamless Native + LedFx transitions right on downbeats & drops.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .audio import AudioFrame

DROP_PROGRAMS = ("plasma_cathedral", "solar_corona", "kinetic_embers", "velvet_strobe")
GROOVE_PROGRAMS = ("neural_pulse", "sub_horizon", "kinetic_embers", "prism_pendulum")
CALM_PROGRAMS = ("abyssal_aurora", "prism_pendulum", "sub_horizon")

DROP_PALETTES = ("solar_flare", "infrared", "ultraviolet", "acid_citrus")
CALM_PALETTES = ("biolume", "glacier", "dune_gold", "monolith")


@dataclass
class ConductorCue:
    """Actionable transition cue emitted by the Auto-VJ Director."""

    energy_state: str
    new_program: str | None = None
    new_palette: str | None = None
    trigger_drop_hit: bool = False
    snap_transition: bool = False
    reason: str | None = None


class AutoVJConductor:
    """Phrase-aligned autonomous lighting director."""

    def __init__(self) -> None:
        self.energy_state: str = "GROOVE"
        self._short_rms: deque[float] = deque(maxlen=45)
        self._long_rms: deque[float] = deque(maxlen=360)
        self._last_change_at: float = 0.0
        self._last_phrase_bar: int = 0
        self._drop_index: int = 0
        self._groove_index: int = 0
        self._calm_index: int = 0
        self._palette_index: int = 0
        self.last_cue_reason: str = "Tracking live set"

    def evaluate(
        self,
        audio: AudioFrame,
        *,
        enabled: bool,
        aggression: float,
        current_program: str,
        now: float,
    ) -> ConductorCue:
        self._short_rms.append(audio.rms)
        self._long_rms.append(audio.rms)

        short_avg = float(np.mean(self._short_rms)) if self._short_rms else audio.rms
        long_avg = float(np.mean(self._long_rms)) if self._long_rms else max(0.2, audio.rms)
        ratio = short_avg / max(0.08, long_avg)

        prev_state = self.energy_state
        # Musical energy state classification
        if short_avg < 0.22:
            self.energy_state = "AMBIENT"
        elif ratio < 0.72 and audio.sub < 0.30:
            self.energy_state = "BREAKDOWN"
        elif (ratio > 1.18 and audio.sub > 0.45 and audio.beat) or (
            prev_state == "BUILDUP" and audio.phrase_bar == 1 and audio.beat
        ):
            self.energy_state = "DROP"
        elif (audio.phrase_bar >= 13 and audio.centroid > 0.45) or (audio.flux > 0.48 and ratio > 1.06):
            self.energy_state = "BUILDUP"
        elif prev_state == "DROP" and (now - self._last_change_at) < 6.0:
            self.energy_state = "DROP"
        else:
            self.energy_state = "GROOVE"

        cue = ConductorCue(energy_state=self.energy_state)
        if not enabled:
            self._last_phrase_bar = audio.phrase_bar
            return cue

        # Cooldown scales inversely with aggression (aggression 0.5 -> ~14s, 1.0 -> ~7s)
        min_cooldown = max(5.5, 22.0 - 15.0 * float(np.clip(aggression, 0.0, 1.0)))
        phrase_downbeat = audio.phrase_bar == 1 and self._last_phrase_bar != 1
        self._last_phrase_bar = audio.phrase_bar

        # 1. Explosive DROP transition (bypasses normal phrase cooldown if coming from buildup/breakdown)
        if self.energy_state == "DROP" and prev_state in ("BUILDUP", "BREAKDOWN") and (now - self._last_change_at) >= 4.0:
            next_prog = DROP_PROGRAMS[self._drop_index % len(DROP_PROGRAMS)]
            if next_prog == current_program:
                self._drop_index += 1
                next_prog = DROP_PROGRAMS[self._drop_index % len(DROP_PROGRAMS)]
            self._drop_index += 1
            next_pal = DROP_PALETTES[self._palette_index % len(DROP_PALETTES)]
            self._palette_index += 1
            self._last_change_at = now
            self.last_cue_reason = f"Drop impact → {next_prog}"
            cue.new_program = next_prog
            cue.new_palette = next_pal
            cue.trigger_drop_hit = True
            cue.snap_transition = True
            cue.reason = self.last_cue_reason
            return cue

        # 2. Breakdown / Ambient atmospheric shift
        if self.energy_state in ("BREAKDOWN", "AMBIENT") and prev_state not in ("BREAKDOWN", "AMBIENT"):
            if (now - self._last_change_at) >= min_cooldown * 0.7:
                next_prog = CALM_PROGRAMS[self._calm_index % len(CALM_PROGRAMS)]
                self._calm_index += 1
                next_pal = CALM_PALETTES[self._palette_index % len(CALM_PALETTES)]
                self._palette_index += 1
                self._last_change_at = now
                self.last_cue_reason = f"Breakdown drift → {next_prog}"
                cue.new_program = next_prog
                cue.new_palette = next_pal
                cue.reason = self.last_cue_reason
                return cue

        # 3. Phrase-aligned gentle evolution on bar 1
        if phrase_downbeat and (now - self._last_change_at) >= min_cooldown:
            pool = DROP_PROGRAMS if self.energy_state == "DROP" else GROOVE_PROGRAMS
            next_prog = pool[self._groove_index % len(pool)]
            self._groove_index += 1
            if next_prog == current_program:
                next_prog = pool[self._groove_index % len(pool)]
                self._groove_index += 1
            self._last_change_at = now
            self.last_cue_reason = f"16-bar phrase shift → {next_prog}"
            cue.new_program = next_prog
            if self._groove_index % 2 == 0:
                all_pals = DROP_PALETTES + CALM_PALETTES
                cue.new_palette = all_pals[self._palette_index % len(all_pals)]
                self._palette_index += 1
            cue.reason = self.last_cue_reason
            return cue

        return cue

    def status(self) -> dict[str, Any]:
        return {
            "energy_state": self.energy_state,
            "last_cue_reason": self.last_cue_reason,
        }
