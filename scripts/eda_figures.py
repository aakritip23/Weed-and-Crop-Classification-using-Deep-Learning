"""Save data-overview figures for the README: a sample photo with boxes, sample patches, class counts.

Usage (after `python -m weedcrop.prepare`):
    python scripts/eda_figures.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from weedcrop.config import load_config  # noqa: E402
from weedcrop.prepare import read_labels  # noqa: E402

COLORS = {0: "#2e7d32", 1: "#e53935"}


def main() -> None:
    cfg = load_config()
    p, classes = cfg["paths"], cfg["data"]["classes"]
    figs = p["reports"] / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    random.seed(7)

    # 1. Raw photos with their labelled boxes
    photos = sorted(p["raw"].rglob("*.jpeg"))
    with_both = [im for im in photos if len({b.cls for b in read_labels(im.with_suffix('.txt'))}) == 2]
    picks = (with_both[:1] + random.sample(photos, 3))[:4]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for ax, im in zip(axes, picks):
        img = Image.open(im)
        ax.imshow(img)
        for b in read_labels(im.with_suffix(".txt")):
            W, H = img.size
            ax.add_patch(mpatches.Rectangle(((b.cx - b.w / 2) * W, (b.cy - b.h / 2) * H), b.w * W, b.h * H,
                                            fill=False, lw=2, ec=COLORS[b.cls]))
        ax.axis("off")
    fig.legend(handles=[mpatches.Patch(color=COLORS[i], label=c) for i, c in enumerate(classes)],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Raw field photos with labelled boxes", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(figs / "raw_photos.png", dpi=110); plt.close(fig)

    # 2. Sample training patches per class
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
    for r, c in enumerate(classes):
        files = random.sample(sorted((p["processed"] / "train" / c).glob("*.png")), 8)
        for ax, f in zip(axes[r], files):
            ax.imshow(Image.open(f)); ax.axis("off")
        axes[r][0].set_title(c, loc="left", fontsize=10, color=COLORS[r])
    fig.suptitle("Training patches (cut from the boxes above, resized to 128×128)", fontsize=11)
    fig.tight_layout(); fig.savefig(figs / "sample_patches.png", dpi=110); plt.close(fig)

    # 3. Patch counts per split and class
    summary = json.loads((p["reports"] / "data_summary.json").read_text())
    splits = ["train", "val", "test"]
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    width = 0.38
    for i, c in enumerate(classes):
        vals = [summary["patches"][f"{s}/{c}"] for s in splits]
        bars = ax.bar([x + (i - 0.5) * width for x in range(3)], vals, width, label=c, color=COLORS[i])
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(range(3), [f"{s}\n({summary['scenes_per_split'][s]} scenes)" for s in splits])
    ax.set_ylabel("Patches"); ax.set_title("Patches per split (split by scene)")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(figs / "class_counts.png", dpi=110); plt.close(fig)
    print(f"Saved figures to {figs}")


if __name__ == "__main__":
    main()
