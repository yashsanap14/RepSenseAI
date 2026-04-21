#!/usr/bin/env python3
"""
Download all Google MoveNet single-pose TFLite variants from Kaggle Hub into
app/src/main/assets for A/B testing (alongside movenet_lightning.tflite / movenet_thunder.tflite).

Requires:
  python3 -m pip install kagglehub

Run from repo root:
  python3 scripts/download_kaggle_movenet_singlepose_all.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

try:
    import kagglehub
except ImportError:
    print("Install kagglehub: python3 -m pip install kagglehub", file=sys.stderr)
    sys.exit(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets"

# (kaggle slug, destination filename in assets/)
MODELS: list[tuple[str, str]] = [
    (
        "google/movenet/tfLite/singlepose-lightning-tflite-float16",
        "movenet_singlepose_lightning_fp16.tflite",
    ),
    (
        "google/movenet/tfLite/singlepose-lightning-tflite-int8",
        "movenet_singlepose_lightning_int8.tflite",
    ),
    (
        "google/movenet/tfLite/singlepose-thunder-tflite-float16",
        "movenet_singlepose_thunder_fp16.tflite",
    ),
    (
        "google/movenet/tfLite/singlepose-thunder-tflite-int8",
        "movenet_singlepose_thunder_int8.tflite",
    ),
]


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for slug, dest_name in MODELS:
        path = kagglehub.model_download(slug)
        src_dir = Path(path)
        candidates = list(src_dir.rglob("*.tflite"))
        if not candidates:
            print(f"No .tflite under {src_dir} for {slug}", file=sys.stderr)
            sys.exit(1)
        src = candidates[0]
        dest = ASSETS_DIR / dest_name
        shutil.copy2(src, dest)
        print(f"OK {slug}\n  -> {dest}\n  (from {src})")


if __name__ == "__main__":
    main()
