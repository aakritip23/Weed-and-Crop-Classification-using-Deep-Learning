"""Classify one image or every image in a folder as crop or weed.

Usage:
    python -m weedcrop.predict path/to/image.jpg
    python -m weedcrop.predict path/to/folder --model mobilenet_v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras

from .config import load_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_threshold(reports: Path, model_name: str) -> float:
    f = reports / f"metrics_{model_name}.json"
    if f.exists():
        return float(json.loads(f.read_text())["threshold_from_val"])
    return 0.5


def prepare(img: Image.Image, size: int) -> np.ndarray:
    return np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype="float32")


def classify(model, images: list[Image.Image], size: int, threshold: float) -> list[dict]:
    batch = np.stack([prepare(im, size) for im in images])
    probs = model.predict(batch, verbose=0).ravel()
    return [{"label": "weed" if pw >= threshold else "crop", "p_weed": round(float(pw), 4)} for pw in probs]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--model", default="custom_cnn")
    args = parser.parse_args()

    cfg = load_config()
    size = cfg["data"]["image_size"]
    model = keras.models.load_model(cfg["paths"]["models"] / f"{args.model}.keras")
    thr = load_threshold(cfg["paths"]["reports"], args.model)

    files = ([args.path] if args.path.is_file()
             else sorted(f for f in args.path.rglob("*") if f.suffix.lower() in IMAGE_EXTS))
    for f, r in zip(files, classify(model, [Image.open(f) for f in files], size, thr)):
        print(f"{r['label']:>4}  p(weed)={r['p_weed']:.3f}  {f}")


if __name__ == "__main__":
    main()
