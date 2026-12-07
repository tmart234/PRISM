"""Tests for ELM multi-layer blend modes, zone routing, 2D procedural shaders, and GIF/image media mapping."""

from __future__ import annotations

import base64
import io

import numpy as np

from prism_vj.audio import AudioAnalyzer
from prism_vj.config import AudioConfig, LayerConfig, default_demo_fixtures
from prism_vj.effects import PerformanceState, VisualRenderer, blend_rgb
from prism_vj.media import CANVAS_SHADERS, MediaCanvasEngine


def test_all_elm_blend_modes() -> None:
    base = np.array([[100.0, 50.0, 20.0]], dtype=np.float32)
    top = np.array([[50.0, 100.0, 200.0]], dtype=np.float32)

    assert np.allclose(blend_rgb(base, top, "add", 1.0), [[150.0, 150.0, 220.0]])
    assert np.allclose(blend_rgb(base, top, "max", 1.0), [[100.0, 100.0, 200.0]])
    assert np.allclose(blend_rgb(base, top, "normal", 0.5), [[75.0, 75.0, 110.0]])
    scr = blend_rgb(base, top, "screen", 1.0)
    assert scr[0, 0] > base[0, 0] and scr[0, 2] > top[0, 2]
    mul = blend_rgb(base, top, "multiply", 1.0)
    assert mul[0, 0] < base[0, 0]
    masked = blend_rgb(base, np.zeros_like(top), "mask", 1.0)
    assert np.allclose(masked, [[0.0, 0.0, 0.0]])


def test_multilayer_zone_routing_and_all_2d_shaders() -> None:
    fixtures = default_demo_fixtures()
    layers = [
        LayerConfig(id="l-base", name="Base", source_type="program", program="abyssal_aurora", zones=["all"], opacity=0.0),
        LayerConfig(
            id="l-halo-only",
            name="Halo Shader",
            source_type="canvas",
            canvas_shader="shader_tunnel",
            zones=["halo"],
            blend_mode="add",
            opacity=1.0,
            audio_stem="vocals",
        ),
    ]
    renderer = VisualRenderer(fixtures, PerformanceState(trail=0.0, gamma=1.0), layers=layers)
    audio = AudioAnalyzer(AudioConfig(source="demo", demo_preset="vocal_melodic")).sample(now=10.0)

    frames = renderer.render(audio, 1.0 / 60.0)
    # Halo fixture receives light; non-halo fixtures stay dark because base layer opacity is 0
    assert int(np.max(frames["crown-halo"])) > 20
    assert int(np.max(frames["wing-left-dignext2"])) == 0
    assert int(np.max(frames["booth-dig2go"])) == 0

    # Verify every 2D procedural shader renders cleanly across all fixtures
    for sh in CANVAS_SHADERS:
        renderer.update_layer("l-halo-only", {"canvas_shader": sh.id, "zones": ["all"]})
        out = renderer.render(audio, 1.0 / 60.0)
        assert all(p.dtype == np.uint8 and p.shape[1] == 3 for p in out.values())


def test_media_canvas_animated_gif_upload_and_sampling() -> None:
    from PIL import Image  # type: ignore[import-untyped]

    # Create a tiny 2-frame animated GIF in memory (Frame 0 = Red, Frame 1 = Blue)
    f0 = Image.new("RGB", (16, 16), (255, 0, 0))
    f1 = Image.new("RGB", (16, 16), (0, 0, 255))
    buf = io.BytesIO()
    f0.save(buf, format="GIF", save_all=True, append_images=[f1], duration=50, loop=0)
    b64 = "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    fixtures = default_demo_fixtures()
    layers = [
        LayerConfig(id="l-gif", name="GIF", source_type="media", media_id="test-gif", zones=["all"], opacity=1.0),
    ]
    renderer = VisualRenderer(fixtures, PerformanceState(trail=0.0, gamma=1.0), layers=layers)
    clip = renderer.media.load_base64_media("test-gif", "Test GIF", b64)
    assert len(clip.frames) == 2

    audio = AudioAnalyzer(AudioConfig(source="demo")).sample(now=1.0)
    out_r = renderer.render(audio, 0.01)
    assert float(np.mean(out_r["booth-dig2go"][:, 0])) > float(np.mean(out_r["booth-dig2go"][:, 2]))

    # Advance past frame 0 duration (50 ms) -> switches cleanly to Blue frame 1
    out_b = renderer.render(audio, 0.06)
    assert float(np.mean(out_b["booth-dig2go"][:, 2])) > float(np.mean(out_b["booth-dig2go"][:, 0]))
    assert isinstance(renderer.media, MediaCanvasEngine)
