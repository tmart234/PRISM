"""Tests for zero-dependency OSC-In server, circular audio ring buffers, and batched zone rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from prism_vj.audio import AudioAnalyzer, _read_ring, _write_ring
from prism_vj.config import AudioConfig, LayerConfig, default_demo_fixtures
from prism_vj.effects import PerformanceState, VisualRenderer
from prism_vj.engine import PrismEngine
from prism_vj.osc_out import encode_osc_bundle, encode_osc_message


def test_circular_ring_buffer_matches_roll_across_wraparound() -> None:
    rng = np.random.default_rng(123)
    cap = 1000
    ref = np.zeros(cap, dtype=np.float32)
    ring = np.zeros(cap, dtype=np.float32)
    pos = 0

    for chunk_size in (137, 256, 512, 333, 199, 600, 1200):
        chunk = rng.normal(0.0, 1.0, size=chunk_size).astype(np.float32)
        if chunk_size >= cap:
            ref[:] = chunk[-cap:]
        else:
            ref = np.roll(ref, -chunk_size)
            ref[-chunk_size:] = chunk
        pos = _write_ring(ring, pos, chunk)
        np.testing.assert_allclose(_read_ring(ring, pos, cap), ref, atol=1e-7)
        np.testing.assert_allclose(_read_ring(ring, pos, 250), ref[-250:], atol=1e-7)


def test_zero_dep_osc_server_dispatch_and_bundles(tmp_path: Path) -> None:
    engine = PrismEngine(config_path=tmp_path / "osc_rig.yaml", enable_osc=False, enable_show_control=False)
    try:
        # Exact route + legacy /ledfx route + wildcard routes + atomic bundle
        bundle = encode_osc_bundle(
            [
                encode_osc_message("/prism/brightness", 0.62),
                encode_osc_message("/prism/program/solar_corona", 1.0),
                encode_osc_message("/prism/layer/1/opacity", 0.45),
                encode_osc_message("/prism/fx/strobe", 1.0),
            ]
        )
        engine.osc.handle_datagram(bundle)
        assert abs(engine.state.brightness - 0.62) < 1e-4
        assert engine.state.program == "solar_corona"
        assert abs(engine.renderer.layers[1].opacity - 0.45) < 1e-4
        assert engine.state.strobe is True

        # Legacy TouchOSC route
        engine.osc.handle_datagram(encode_osc_message("/ledfx/master/brightness", 0.80))
        assert abs(engine.state.brightness - 0.80) < 1e-4
    finally:
        engine.osc_out.close()
        engine.output.close()


def test_batched_zone_subbatch_isolates_zones_and_fast_opacity() -> None:
    fxs = default_demo_fixtures()
    # Base black/off, second layer strictly on "halo" zone
    layers = [
        LayerConfig(
            id="l-halo",
            name="Halo Only",
            source_type="program",
            program="solar_corona",
            zones=["halo"],
            blend_mode="normal",
            opacity=1.0,
            enabled=True,
        ),
    ]
    st = PerformanceState(brightness=1.0, trail=0.0, gamma=1.0)
    rend = VisualRenderer(fxs, st, layers=layers)
    audio = AudioAnalyzer(AudioConfig(source="demo")).sample()

    frames = rend.render(audio, 1.0 / 60.0)
    # Halo fixture is lit; non-halo fixtures remain completely dark!
    assert int(frames["crown-halo"].max()) > 20
    assert int(frames["booth-dig2go"].max()) == 0
    assert int(frames["wing-left-dignext2"].max()) == 0

    # Zero-Pydantic fast opacity setter
    assert rend.set_layer_opacity_fast("l-halo", 0.25) is True
    assert abs(rend.layers[0].opacity - 0.25) < 1e-6
    assert rend.set_layer_opacity_fast("missing-layer", 0.5) is False
