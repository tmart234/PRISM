#!/usr/bin/env python3
"""Download Essentia `discogs-effnet` ONNX music-context models & optionally export to RK3566 RKNN NPU.

Usage:
  # On Radxa Zero 3W / Raspberry Pi 5 / Laptop (downloads ~24 MB of ONNX models + labels):
  .venv/bin/python scripts/setup_audio_ai.py

  # On an x86-64 Linux PC with `rknn-toolkit2` installed (compiles backbone for Radxa Zero 3W RK3566 NPU):
  python3 scripts/setup_audio_ai.py --export-rknn --target rk3566
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT / "models" / "audio_ai"

ESSENTIA_BASE = "https://essentia.upf.edu/models"

MODEL_MANIFEST: tuple[tuple[str, str], ...] = (
    # Core 2D CNN audio embedding backbone (~18 MB ONNX, runs on CPU or converts cleanly to RK3566 RKNN FP16)
    (
        "discogs-effnet-bs64-1.onnx",
        f"{ESSENTIA_BASE}/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.onnx",
    ),
    # 400 Discogs Genres head + class labels
    (
        "genre_discogs400-discogs-effnet-1.onnx",
        f"{ESSENTIA_BASE}/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.onnx",
    ),
    (
        "genre_discogs400-discogs-effnet-1.json",
        f"{ESSENTIA_BASE}/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json",
    ),
    # 40 Instruments head + class labels (drums, bass, synth, voice, guitar, piano, sax, strings...)
    (
        "mtg_jamendo_instrument-discogs-effnet-1.onnx",
        f"{ESSENTIA_BASE}/classification-heads/mtg_jamendo_instrument/mtg_jamendo_instrument-discogs-effnet-1.onnx",
    ),
    (
        "mtg_jamendo_instrument-discogs-effnet-1.json",
        f"{ESSENTIA_BASE}/classification-heads/mtg_jamendo_instrument/mtg_jamendo_instrument-discogs-effnet-1.json",
    ),
    # 56 Moods / Themes head + class labels (dark, euphoric, energetic, dreamy, groovy...)
    (
        "mtg_jamendo_moodtheme-discogs-effnet-1.onnx",
        f"{ESSENTIA_BASE}/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.onnx",
    ),
    (
        "mtg_jamendo_moodtheme-discogs-effnet-1.json",
        f"{ESSENTIA_BASE}/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.json",
    ),
    # Voice vs Instrumental head + labels
    (
        "voice_instrumental-discogs-effnet-1.onnx",
        f"{ESSENTIA_BASE}/classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.onnx",
    ),
    (
        "voice_instrumental-discogs-effnet-1.json",
        f"{ESSENTIA_BASE}/classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.json",
    ),
    # Danceability head + labels
    (
        "danceability-discogs-effnet-1.onnx",
        f"{ESSENTIA_BASE}/classification-heads/danceability/danceability-discogs-effnet-1.onnx",
    ),
    (
        "danceability-discogs-effnet-1.json",
        f"{ESSENTIA_BASE}/classification-heads/danceability/danceability-discogs-effnet-1.json",
    ),
)


def download_models(dest_dir: Path, *, force: bool = False) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in MODEL_MANIFEST:
        target = dest_dir / filename
        if target.exists() and not force:
            print(f"  [skip] {filename} (already downloaded)")
            continue
        print(f"  [get ] {filename} <- {url}")
        try:
            urllib.request.urlretrieve(url, target)
        except Exception as exc:
            print(f"  [WARN] Could not download {filename}: {exc}")


def export_rknn(dest_dir: Path, target_platform: str = "rk3566") -> int:
    """Compile `discogs-effnet-bs64-1.onnx` to a Rockchip NPU `.rknn` FP16 model (run on x86-64 Linux)."""
    onnx_file = dest_dir / "discogs-effnet-bs64-1.onnx"
    if not onnx_file.exists():
        print(f"ERROR: Backbone ONNX file not found at {onnx_file}. Run without --skip-download first.")
        return 1

    try:
        from rknn.api import RKNN  # type: ignore[import-untyped]
    except ImportError:
        print(
            "ERROR: `rknn-toolkit2` is not installed on this machine.\n"
            "       Note: Rockchip RKNN compilation runs on an x86-64 Linux host, then you copy\n"
            f"       `discogs-effnet-{target_platform}.rknn` into `{dest_dir}` on your Radxa Zero 3W."
        )
        return 2

    out_path = dest_dir / f"discogs-effnet-{target_platform}.rknn"
    print(f"Compiling {onnx_file.name} -> {out_path.name} (FP16 for {target_platform} NPU)...")
    rknn = RKNN(verbose=False)
    try:
        rknn.config(target_platform=target_platform, optimization_level=3)
        ret = rknn.load_onnx(model=str(onnx_file), input_size_list=[[1, 128, 96]])
        if ret != 0:
            print(f"ERROR: rknn.load_onnx failed with code {ret}")
            return ret
        ret = rknn.build(do_quantization=False)  # FP16 needs no calibration dataset & preserves embedding accuracy
        if ret != 0:
            print(f"ERROR: rknn.build failed with code {ret}")
            return ret
        ret = rknn.export_rknn(str(out_path))
        if ret != 0:
            print(f"ERROR: rknn.export_rknn failed with code {ret}")
            return ret
        print(f"SUCCESS: Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
        return 0
    finally:
        rknn.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Essentia ONNX audio AI models & export RK3566 RKNN")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Output models directory")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading ONNX files")
    parser.add_argument("--export-rknn", action="store_true", help="Compile backbone to Rockchip NPU .rknn")
    parser.add_argument("--target", default="rk3566", choices=["rk3566", "rk3568", "rk3588", "rk3576"])
    args = parser.parse_args()

    print(f"=== PRISM VJ Audio AI Model Setup ({args.models_dir}) ===")
    if not args.skip_download:
        download_models(args.models_dir, force=args.force)

    if args.export_rknn:
        rc = export_rknn(args.models_dir, target_platform=args.target)
        sys.exit(rc)

    print("\nDone! PRISM VJ will automatically detect and load these models on startup:")
    print("  - Radxa Zero 3W NPU: install `rknn-toolkit-lite2` + copy `discogs-effnet-rk3566.rknn` here")
    print("  - CPU / Pi 5 / Dev:  install `pip install -e '.[ai]'` (onnxruntime)")


if __name__ == "__main__":
    main()
