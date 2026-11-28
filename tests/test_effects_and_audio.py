"""Tests for audio DSP analyzer, palettes, generative visual engines, and Auto-VJ conductor."""

from __future__ import annotations

import numpy as np

from prism_vj.audio import DEMO_GROOVES, AudioAnalyzer
from prism_vj.conductor import AutoVJConductor
from prism_vj.config import AudioConfig, default_demo_fixtures
from prism_vj.effects import PROGRAMS, PerformanceState, VisualRenderer
from prism_vj.palettes import PALETTE_LIST, PaletteBlender


def test_audio_demo_grooves_and_tap_bpm() -> None:
    for groove_id in DEMO_GROOVES:
        analyzer = AudioAnalyzer(AudioConfig(source="demo", demo_preset=groove_id))
        frame = analyzer.sample(now=100.0)
        assert frame.spectrum.shape == (32,)
        assert 0.0 <= frame.rms <= 1.0
        assert 0.0 <= frame.sub <= 1.0
        assert 1 <= frame.phrase_bar <= 16

    # Tap tempo at exact 120 BPM (0.5s intervals)
    analyzer = AudioAnalyzer(AudioConfig(source="demo"))
    for step in range(4):
        bpm = analyzer.tap_bpm(now=10.0 + step * 0.5)
    assert abs(bpm - 120.0) < 0.5


def test_browser_audio_ingestion() -> None:
    analyzer = AudioAnalyzer(AudioConfig(source="browser"))
    spec = [0.8 if i < 6 else 0.1 for i in range(32)]
    analyzer.ingest_browser_audio(spec, rms=0.65)
    frame = analyzer.sample()
    assert frame.source == "browser"
    assert frame.sub > frame.high


def test_palette_blender_smooth_crossfade() -> None:
    blender = PaletteBlender("solar_flare", blend_seconds=1.0)
    lut0 = blender.step(0.0).copy()
    assert blender.set_palette("biolume")
    lut_mid = blender.step(0.5).copy()
    lut_end = blender.step(0.6).copy()
    assert not np.allclose(lut0, lut_mid)
    assert not np.allclose(lut_mid, lut_end)
    assert len(PALETTE_LIST) == 8


def test_all_eight_programs_and_live_fx_overlays() -> None:
    fixtures = default_demo_fixtures()
    state = PerformanceState()
    renderer = VisualRenderer(fixtures, state)
    analyzer = AudioAnalyzer(AudioConfig(source="demo", demo_preset="festival_drop"))

    t = 1.0
    for prog in PROGRAMS:
        assert renderer.set_program(prog.id, snap=True)
        audio = analyzer.sample(now=t)
        t += 1.0 / 60.0
        frames = renderer.render(audio, 1.0 / 60.0)
        assert set(frames.keys()) == {f.id for f in fixtures}
        for fx in fixtures:
            pix = frames[fx.id]
            assert pix.shape == (fx.led_count, 3)
            assert pix.dtype == np.uint8

    # Test Blackout zeroes every LED
    state.blackout = True
    dark = renderer.render(analyzer.sample(now=t), 1.0 / 60.0)
    for pix in dark.values():
        assert int(np.max(pix)) == 0

    # Test Blinder elevates brightness cleanly
    state.blackout = False
    state.blinder = True
    for _ in range(10):
        t += 1.0 / 60.0
        bright = renderer.render(analyzer.sample(now=t), 1.0 / 60.0)
    assert any(float(np.mean(p)) > 120.0 for p in bright.values())


def test_conductor_tracks_energy_states_and_emits_drop_cues() -> None:
    conductor = AutoVJConductor()
    analyzer = AudioAnalyzer(AudioConfig(source="demo", demo_preset="festival_drop"))

    seen_states: set[str] = set()
    emitted_cues = 0
    t = 0.0
    # Simulate ~35 seconds of musical phrases (buildups, drops, breakdowns)
    for _ in range(35 * 30):
        t += 1.0 / 30.0
        audio = analyzer.sample(now=t)
        cue = conductor.evaluate(
            audio,
            enabled=True,
            aggression=0.8,
            current_program="abyssal_aurora",
            now=t,
        )
        seen_states.add(cue.energy_state)
        if cue.new_program or cue.trigger_drop_hit:
            emitted_cues += 1

    assert len(seen_states) >= 2
    assert emitted_cues >= 1
