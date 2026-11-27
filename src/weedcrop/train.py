"""Train a model on data/processed and save it plus its training history.

Usage:
    python -m weedcrop.train --model custom_cnn
    python -m weedcrop.train --model mobilenet_v2
"""
from __future__ import annotations

import argparse
import json
import time

from tensorflow import keras

from .config import load_config
from .data import class_weights, load_split
from .model import BUILDERS, compile_model, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(BUILDERS), default="custom_cnn")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    d, t, p = cfg["data"], cfg["train"], cfg["paths"]
    set_seed(t["seed"])

    train_ds = load_split(p["processed"], "train", d["classes"], d["image_size"], t["batch_size"], True, t["seed"])
    val_ds = load_split(p["processed"], "val", d["classes"], d["image_size"], t["batch_size"], False, t["seed"])
    cw = class_weights(p["processed"], d["classes"])
    print("class weights:", cw)

    model = compile_model(BUILDERS[args.model](d["image_size"], t["seed"]), t["learning_rate"])
    model.summary(line_length=100)

    out_dir = p["models"]
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{args.model}.keras"
    log = p["reports"] / f"history_{args.model}.csv"
    log.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=t["early_stopping_patience"],
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
        keras.callbacks.CSVLogger(log),
    ]

    start = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs or t["epochs"],
                        class_weight=cw, callbacks=callbacks, verbose=2)
    minutes = (time.time() - start) / 60

    meta = {"model": args.model, "epochs_run": len(history.history["loss"]), "train_minutes": round(minutes, 1),
            "params": int(model.count_params()), "class_weights": cw}
    (p["reports"] / f"train_meta_{args.model}.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved best model to {ckpt} ({minutes:.1f} min)")


if __name__ == "__main__":
    main()
