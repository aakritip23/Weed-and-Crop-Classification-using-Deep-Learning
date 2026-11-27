"""Model definitions: a compact custom CNN and a MobileNetV2 transfer-learning baseline.

Both take uint8-range RGB images (0-255) and output P(weed) through a sigmoid.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Keras defaults to 0.99. With only ~43 steps per epoch the moving averages then lag far behind
# the weights, and inference-mode predictions drift (good ranking, badly calibrated probabilities).
BN_MOMENTUM = 0.9


def augmentation(seed: int = 42) -> keras.Sequential:
    """Light, label-preserving augmentation for top-down field photos."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(0.25, seed=seed),
            layers.RandomZoom(0.15, seed=seed),
            layers.RandomContrast(0.2, seed=seed),
            layers.RandomBrightness(0.15, value_range=(0, 255), seed=seed),
        ],
        name="augment",
    )


def _conv_block(x, filters: int, name: str):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f"{name}_bn2")(x)
    x = layers.Activation("relu", name=f"{name}_relu2")(x)
    return layers.MaxPooling2D(name=f"{name}_pool")(x)


def build_custom_cnn(image_size: int = 128, seed: int = 42) -> keras.Model:
    """Four conv blocks (32-64-128-256) -> global average pooling -> dropout -> dense -> sigmoid."""
    inputs = keras.Input((image_size, image_size, 3), name="image")
    x = augmentation(seed)(inputs)
    x = layers.Rescaling(1.0 / 255, name="rescale")(x)
    for i, f in enumerate([32, 64, 128, 256], start=1):
        x = _conv_block(x, f, name=f"block{i}")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.4, name="dropout")(x)
    x = layers.Dense(128, activation="relu", name="fc")(x)
    x = layers.Dropout(0.3, name="dropout2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_weed")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


def build_mobilenet(image_size: int = 128, seed: int = 42, trainable_base: bool = False) -> keras.Model:
    """MobileNetV2 (ImageNet weights) as a frozen feature extractor with a small head."""
    inputs = keras.Input((image_size, image_size, 3), name="image")
    x = augmentation(seed)(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    base = keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3), include_top=False, weights="imagenet"
    )
    base.trainable = trainable_base
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_weed")(x)
    return keras.Model(inputs, outputs, name="mobilenet_v2")


def compile_model(model: keras.Model, learning_rate: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


BUILDERS = {"custom_cnn": build_custom_cnn, "mobilenet_v2": build_mobilenet}


def set_seed(seed: int) -> None:
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:  # not available on every build
        pass
