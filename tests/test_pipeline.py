"""Basic checks: label parsing, patch cropping, duplicate grouping, leak-free split, model shapes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from weedcrop.config import load_config
from weedcrop.prepare import Box, crop_patch, duplicate_groups, read_labels


def test_read_labels(tmp_path: Path):
    f = tmp_path / "a.txt"
    f.write_text("1 0.5 0.5 0.2 0.4\n0 0.1 0.1 0.05 0.05\nbad line\n")
    boxes = read_labels(f)
    assert [b.cls for b in boxes] == [1, 0]
    assert boxes[0].w == pytest.approx(0.2)


def test_crop_patch_size_and_bounds():
    img = Image.new("RGB", (512, 512), "green")
    patch = crop_patch(img, Box(0, 0.98, 0.98, 0.2, 0.2), margin=0.1, size=128)
    assert patch is not None and patch.size == (128, 128)


def test_duplicate_groups_catches_flips(tmp_path: Path):
    rng = np.random.default_rng(0)
    a = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))
    b = a.transpose(Image.FLIP_LEFT_RIGHT)
    c = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))
    paths = []
    for name, im in [("a", a), ("b", b), ("c", c)]:
        p = tmp_path / f"{name}.png"
        im.save(p)
        paths.append(p)
    g = duplicate_groups(paths)
    assert g[0] == g[1] and g[0] != g[2]


MANIFEST = load_config()["paths"]["processed"] / "manifest.json"


@pytest.mark.skipif(not MANIFEST.exists(), reason="run `python -m weedcrop.prepare` first")
def test_no_scene_appears_in_two_splits():
    rows = json.loads(MANIFEST.read_text())
    splits_per_group: dict[int, set[str]] = {}
    for r in rows:
        splits_per_group.setdefault(r["group"], set()).add(r["split"])
    leaking = {g: s for g, s in splits_per_group.items() if len(s) > 1}
    assert not leaking, f"scenes split across sets: {leaking}"


def test_models_output_probability():
    from weedcrop.model import build_custom_cnn

    model = build_custom_cnn(image_size=64)
    out = model(np.zeros((2, 64, 64, 3), "float32"), training=False).numpy()
    assert out.shape == (2, 1)
    assert np.all((out >= 0) & (out <= 1))
