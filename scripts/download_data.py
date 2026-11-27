"""Download the Kaggle "Crop and weed detection data with bounding boxes" dataset into data/raw/.

Authentication: set the KAGGLE_API_TOKEN environment variable (new-style Kaggle token),
or place a legacy kaggle.json in ~/.kaggle/. The token is never written to this repo.

Usage:
    python scripts/download_data.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DATASET = "ravirajsinh45/crop-and-weed-detection-data-with-bounding-boxes"
ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--force", action="store_true", help="re-download even if data exists")
    args = parser.parse_args()

    out: Path = args.out
    if out.exists() and any(out.rglob("*.jpeg")) and not args.force:
        print(f"Data already present in {out} (use --force to re-download).")
        return 0
    out.mkdir(parents=True, exist_ok=True)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("The 'kaggle' package is missing: pip install -r requirements.txt", file=sys.stderr)
        return 1

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {DATASET} -> {out}")
    api.dataset_download_files(DATASET, path=str(out), unzip=True, quiet=False)

    images = [p for p in out.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    labels = list(out.rglob("*.txt"))
    print(f"Done: {len(images)} images, {len(labels)} label files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
