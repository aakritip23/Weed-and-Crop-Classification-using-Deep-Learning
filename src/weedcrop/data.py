"""tf.data pipelines over data/processed/{train,val,test}/{crop,weed}/*.png."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def load_split(processed: Path, split: str, classes: list[str], image_size: int,
               batch_size: int, shuffle: bool, seed: int) -> tf.data.Dataset:
    """Labels follow the order of `classes` (crop=0, weed=1)."""
    return tf.keras.utils.image_dataset_from_directory(
        processed / split,
        labels="inferred",
        label_mode="binary",
        class_names=classes,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    ).prefetch(AUTOTUNE)


def labels_of(ds: tf.data.Dataset) -> np.ndarray:
    return np.concatenate([y.numpy().ravel() for _, y in ds]).astype(int)


def class_weights(processed: Path, classes: list[str]) -> dict[int, float]:
    """Inverse-frequency weights from the training folder, so the minority class counts more."""
    counts = np.array([len(list((processed / "train" / c).glob("*.png"))) for c in classes], float)
    weights = counts.sum() / (len(classes) * np.maximum(counts, 1))
    return {i: float(w) for i, w in enumerate(weights)}
