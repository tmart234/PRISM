"""Tests for Phase-2 Audio DSP (HPSS, chromagram, per-band AGC), Tier-2 Music Context AI,
Tier-3 Semantic Conductor, Phase-3 Show Control (Link/Carabiner, MIDI, DMX-In), and v3 REST APIs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from prism_vj.audio import AudioAnalyzer
from prism_vj.audio_ai import MusicContextAnalyzer, compute_effnet_mel_patch
from prism_vj.conductor import AutoVJConductor
from prism_vj.config import AudioAIConfig, AudioConfig, ShowControlConfig
from prism_vj.engine import PrismEngine
from prism_vj.protocols import build_artnet_dmx_packet, build_sacn_packet
from prism_vj.server import create_app
from prism_vj.show_control import DmxControlInput, LinkClockClient, MidiControllerBridge


def test_tier1_audio_hpss_chroma_and_stem_views() -> None:
    analyzer = AudioAnalyzer(AudioConfig(source="demo", demo_preset="vocal_melodic"))
    frame = analyzer.sample(now=50.0)
    assert frame.chroma.shape == (12,)
    assert 0.0 <= frame.percussive <= 1.0
    assert 0.0 <= frame.harmonic <= 1.0
    assert frame.vocal_energy > 0.0
    assert frame.key_name in ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

    # Verify stem views produce distinct reactive profiles
    perc_view = frame.stem_view("percussive")
    vocal_view = frame.stem_view("vocals")
    assert vocal_view.beat is False
    assert perc_view.mid == frame.snare

    # External clock override (Ableton Link / Pro DJ Link)
    analyzer.set_external_clock(bpm=140.0, beat_phase=0.25, bar_phase=0.5, phrase_bar=4, source="link", ttl=5.0)
    synced = analyzer.sample(now=50.02)
    assert abs(synced.bpm - 140.0) < 1e-3
    assert synced.clock_source == "link"


def test_tier2_effnet_mel_patch_and_music_context_ai() -> None:
    # Pure-NumPy Mel spectrogram frontend matches Essentia discogs-effnet (1, 128, 96)
    sr = 16000
    t = np.linspace(0.0, 2.5, int(sr * 2.5), dtype=np.float32)
    pcm = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    patch = compute_effnet_mel_patch(pcm, patch_frames=128)
    assert patch.shape == (1, 128, 96)
    assert patch.dtype == np.float32
    assert float(np.max(patch)) > 0.5

    # Verify context analyzer detects distinct genre & vocal signatures across grooves
    analyzer = AudioAnalyzer(AudioConfig(source="demo", demo_preset="deep_techno"))
    ai = MusicContextAnalyzer(analyzer, AudioAIConfig(backend="dsp", smoothing=0.9))
    for i in range(15):
        ai.observe_frame(analyzer.sample(now=1.0 + i * 0.04))
    ctx_tech = ai.step_once(now=2.0)
    assert ctx_tech.genre == "techno"
    assert ctx_tech.backend == "dsp_heuristic"
    assert "drums" in ctx_tech.instruments and "vocals" in ctx_tech.instruments

    # Switch to Vocal Melodic groove -> vocal_presence rises & genre shifts cleanly
    analyzer.reconfigure(AudioConfig(source="demo", demo_preset="vocal_melodic"))
    for i in range(30):
        ai.observe_frame(analyzer.sample(now=3.0 + i * 0.04))
    ctx_voc = ai.step_once(now=4.5)
    assert ctx_voc.vocal_presence > ctx_tech.vocal_presence
    assert ctx_voc.genre in ("trance", "house", "ambient")


def test_tier3_semantic_conductor_layer_steering() -> None:
    analyzer = AudioAnalyzer(AudioConfig(source="demo", demo_preset="vocal_melodic"))
    ai = MusicContextAnalyzer(analyzer, AudioAIConfig(backend="dsp", smoothing=0.8))
    conductor = AutoVJConductor()

    last_cue = None
    for i in range(60):
        f = analyzer.sample(now=i * 0.05)
        ai.observe_frame(f)
        if i % 10 == 0:
            ai.step_once(now=i * 0.05)
        last_cue = conductor.evaluate(
            f,
            enabled=True,
            aggression=0.7,
            current_program="abyssal_aurora",
            now=i * 0.05,
            context=ai.context,
            vibe_steering=True,
            key_hue_shift=True,
        )

    assert last_cue is not None
    assert "layer-harmonic" in last_cue.layer_opacities
    assert "layer-percussive" in last_cue.layer_opacities
    assert last_cue.suggested_hue_shift is not None


def test_phase3_show_control_link_midi_and_dmx_in(tmp_path: Path) -> None:
    engine = PrismEngine(config_path=tmp_path / "rig.yaml", enable_osc=False, enable_show_control=False)

    # 1. Ableton Link / Carabiner parser
    link = LinkClockClient(engine)
    link._parse_carabiner_status("status { :peers 2 :bpm 135.5 :start 0 :beat 17.25 }")
    assert link.peers == 2
    assert link.bpm == 135.5
    assert abs(engine.audio._ext_bpm - 135.5) < 1e-4

    # 2. USB MIDI faders & pads
    midi = MidiControllerBridge(engine)
    midi.handle_midi_event("control_change", 1, 64)  # Master brightness ~50%
    assert 0.48 <= engine.state.brightness <= 0.52
    midi.handle_midi_event("note_on", 1, 127)  # Program #1 = plasma_cathedral
    assert engine.state.program == "plasma_cathedral"
    midi.handle_midi_event("note_on", 37, 127)  # Blinder hold ON
    assert engine.state.blinder is True
    midi.handle_midi_event("note_off", 37, 0)  # Blinder release
    assert engine.state.blinder is False

    # 3. DMX-In (both Art-Net and sACN console packets)
    dmx = DmxControlInput(
        engine,
        ShowControlConfig(dmx_in_enabled=True, dmx_in_protocol="sacn", dmx_in_universe=99, dmx_in_start_channel=1),
    )
    slots = bytes([204, 0, 128, 190, 150, 100, 180, 120, 255, 0, 250, 255])  # 12 channels
    sacn_pkt = build_sacn_packet(slots, universe=99, sequence=1, cid=b"\x02" * 16)
    assert dmx.ingest_packet(sacn_pkt, "10.0.0.5") is True
    assert abs(engine.state.brightness - 204 / 255.0) < 1e-3
    assert engine.state.strobe is True
    assert engine.renderer.layers[1].opacity > 0.65

    art_pkt = build_artnet_dmx_packet(bytes([128, 40, 20, 100, 100, 50, 0, 0, 0, 0, 0, 0]), universe=99, sequence=2)
    assert dmx.ingest_packet(art_pkt, "10.0.0.6") is True
    assert engine.state.strobe is False
    assert engine.state.auto_vj is False
    engine.output.close()


def test_v3_elm_and_ai_rest_api_endpoints(tmp_path: Path) -> None:
    app = create_app(config_path=tmp_path / "rig.yaml", enable_osc=False, enable_show_control=False)
    with TestClient(app) as client:
        snap = client.get("/api/state").json()
        assert snap["version"] == "3.0.0"
        assert len(snap["controllers"]) == 3
        assert len(snap["layers"]) == 3
        assert len(snap["canvas_shaders"]) == 6
        assert "music_context" in snap
        assert "geometries" in snap

        # Controller CRUD
        ctrl_res = client.post(
            "/api/controllers",
            json={
                "id": "ctrl-octa-1",
                "name": "Stage Dig-Octa",
                "host": "192.168.4.50",
                "protocol": "sacn",
                "hardware": "dig-octa",
                "led_count": 600,
                "pixel_format": "rgbw",
                "simulated": True,
            },
        )
        assert ctrl_res.status_code == 200
        assert client.delete("/api/controllers/ctrl-octa-1").status_code == 200

        # Layer patch & create/delete
        lp = client.patch("/api/layers/layer-harmonic", json={"opacity": 0.72, "blend_mode": "add"})
        assert lp.status_code == 200
        assert abs(lp.json()["layer"]["opacity"] - 0.72) < 1e-4

        # Fixture 3D transform patch
        tr = client.patch(
            "/api/fixtures/booth-dig2go/transform",
            json={"x": 0.15, "y": -0.35, "z": 0.4, "zones": ["booth", "bass", "front"]},
        )
        assert tr.status_code == 200
        assert abs(tr.json()["fixture"]["z"] - 0.4) < 1e-4

        # Pixel Locator toggle
        loc = client.post("/api/locator", json={"active": True, "fixture_id": "booth-dig2go", "mode": "chase"})
        assert loc.status_code == 200
        assert loc.json()["locator"]["active"] is True
        client.post("/api/locator", json={"active": False})

        # Audio AI & Show Control config endpoints
        ai_res = client.put("/api/audio-ai", json={"vibe_steering": True, "key_hue_shift": True})
        assert ai_res.status_code == 200
        assert ai_res.json()["config"]["key_hue_shift"] is True
        assert client.get("/api/show-control").status_code == 200
