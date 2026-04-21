#!/usr/bin/env python3
"""
Download Google's MoveNet Multipose Lightning (float16) TFLite from Kaggle Hub
and copy it into app/src/main/assets next to the existing single-pose models.

Usage (from repo root):
  python3 -m pip install kagglehub
  python3 scripts/download_kaggle_movenet_multipose.py

Note: This multipose model has a different tensor layout than the single-pose
Lightning/Thunder assets used by MoveNet.kt today. The file is bundled for
experiments / future multipose integration; do not point MoveNet.create() at
it until you implement multipose-specific preprocessing and output parsing.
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
DEST_NAME = "movenet_multipose_lightning_fp16.tflite"
KAGGLE_MODEL = "google/movenet/tfLite/multipose-lightning-tflite-float16"


def main() -> None:
    path = kagglehub.model_download(KAGGLE_MODEL)
    src_dir = Path(path)
    # Kaggle Hub layout: .../<version>/1.tflite
    candidates = list(src_dir.rglob("*.tflite"))
    if not candidates:
        print(f"No .tflite under {src_dir}", file=sys.stderr)
        sys.exit(1)
    src = candidates[0]
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    dest = ASSETS_DIR / DEST_NAME
    shutil.copy2(src, dest)
    print(f"Copied: {src} -> {dest}")


if __name__ == "__main__":
    main()
