"""Turn the raw YOLO-labelled field photos into a leak-free patch classification dataset.

Steps
1. Read every photo and its YOLO labels (class cx cy w h, normalised; 0 = crop, 1 = weed).
2. Group near-duplicate photos. The Kaggle set contains several flipped / rotated / re-cropped copies
   of each scene (1,300 photos come from ~300 scenes). A difference hash is compared under all eight
   flips/rotations and matches are merged with union-find.
3. Split the *groups* 70/15/15 (stratified by each group's majority class), so copies of one scene
   never appear in both train and test.
4. Cut out each labelled box with a small margin, resize to image_size, and save to
   data/processed/{train,val,test}/{crop,weed}/.

Usage:
    python -m weedcrop.prepare
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from .config import load_config

TRANSFORMS = [None, Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_90,
              Image.ROTATE_180, Image.ROTATE_270, Image.TRANSPOSE, Image.TRANSVERSE]


@dataclass
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float


def read_labels(path: Path) -> list[Box]:
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            boxes.append(Box(int(parts[0]), *map(float, parts[1:])))
    return boxes


def dhash(img: Image.Image, n: int = 16) -> np.ndarray:
    a = np.asarray(img.resize((n + 1, n), Image.BILINEAR), dtype=float)
    return (a[:, 1:] > a[:, :-1]).ravel()


def duplicate_groups(images: list[Path], max_distance: int = 20) -> list[int]:
    """Return a group id per image; images within `max_distance` bits (of 256) under any flip/rotation share a group."""
    grays = [Image.open(p).convert("L") for p in images]
    base = np.array([dhash(g) for g in grays])
    parent = list(range(len(images)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, g in enumerate(grays):
        best = np.full(len(images), 10**6)
        for t in TRANSFORMS:
            v = dhash(g if t is None else g.transpose(t))
            best = np.minimum(best, (base != v).sum(1))
        for j in np.where(best <= max_distance)[0]:
            if j != i:
                parent[find(i)] = find(int(j))
    roots = [find(i) for i in range(len(images))]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [remap[r] for r in roots]


def split_groups(group_ids: list[int], group_label: dict[int, int], fractions, seed: int) -> dict[int, str]:
    groups = sorted(set(group_ids))
    labels = [group_label[g] for g in groups]
    train, rest, _, rest_y = train_test_split(groups, labels, train_size=fractions[0], stratify=labels,
                                              random_state=seed)
    val_share = fractions[1] / (fractions[1] + fractions[2])
    val, test = train_test_split(rest, train_size=val_share, stratify=rest_y, random_state=seed)
    return {**{g: "train" for g in train}, **{g: "val" for g in val}, **{g: "test" for g in test}}


def crop_patch(img: Image.Image, b: Box, margin: float, size: int) -> Image.Image | None:
    W, H = img.size
    bw, bh = b.w * W, b.h * H
    x0 = max(0, (b.cx * W) - bw / 2 - margin * bw)
    y0 = max(0, (b.cy * H) - bh / 2 - margin * bh)
    x1 = min(W, (b.cx * W) + bw / 2 + margin * bw)
    y1 = min(H, (b.cy * H) + bh / 2 + margin * bh)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return img.crop((int(x0), int(y0), int(x1), int(y1))).resize((size, size), Image.BILINEAR)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    d, p, seed = cfg["data"], cfg["paths"], cfg["train"]["seed"]

    images = sorted(p["raw"].rglob("*.jpeg"))
    labels = {im: read_labels(im.with_suffix(".txt")) for im in images}
    images = [im for im in images if labels[im]]
    print(f"{len(images)} labelled photos")

    groups = duplicate_groups(images)
    by_group: dict[int, list[int]] = defaultdict(list)
    for im, g in zip(images, groups):
        by_group[g].extend(b.cls for b in labels[im])
    group_label = {g: Counter(c).most_common(1)[0][0] for g, c in by_group.items()}
    print(f"{len(by_group)} distinct scenes after grouping near-duplicates")

    split_of = split_groups(groups, group_label, d["split"], seed)

    out = p["processed"]
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val", "test"):
        for c in d["classes"]:
            (out / s / c).mkdir(parents=True, exist_ok=True)

    counts: Counter = Counter()
    skipped = 0
    manifest = []
    for im, g in zip(images, groups):
        split = split_of[g]
        img = Image.open(im).convert("RGB")
        for k, b in enumerate(labels[im]):
            if min(b.w * img.width, b.h * img.height) < d["min_box_px"]:
                skipped += 1
                continue
            patch = crop_patch(img, b, d["patch_margin"], d["image_size"])
            if patch is None:
                skipped += 1
                continue
            cls = d["classes"][b.cls]
            name = f"{im.stem}_{k}.png"
            patch.save(out / split / cls / name)
            counts[(split, cls)] += 1
            manifest.append({"patch": f"{split}/{cls}/{name}", "photo": im.name, "group": g, "split": split})

    summary = {
        "photos": len(images),
        "scenes": len(by_group),
        "scenes_per_split": dict(Counter(split_of.values())),
        "patches": {f"{s}/{c}": counts[(s, c)] for s in ("train", "val", "test") for c in d["classes"]},
        "skipped_small_boxes": skipped,
    }
    (out / "manifest.json").write_text(json.dumps(manifest))
    p["reports"].mkdir(parents=True, exist_ok=True)
    (p["reports"] / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
