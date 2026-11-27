"""Evaluate a trained model on the held-out test split and write metrics + figures.

The decision threshold is chosen on the VALIDATION split (max F1), then applied unchanged to test.

Usage:
    python -m weedcrop.evaluate --model custom_cnn
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from tensorflow import keras

from .config import load_config
from .data import load_split

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


def predict(model, ds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    images, ys, ps = [], [], []
    for x, y in ds:
        ps.append(model.predict_on_batch(x).ravel())
        ys.append(y.numpy().ravel())
        images.append(x.numpy().astype("uint8"))
    return np.concatenate(ys).astype(int), np.concatenate(ps), np.concatenate(images)


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, p, thr) -> dict[str, float]:
    yhat = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision_weed": precision_score(y, yhat, zero_division=0),
        "recall_weed": recall_score(y, yhat, zero_division=0),
        "f1_weed": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
    }


def figures(name, y, p, thr, images, classes, history_csv: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    yhat = (p >= thr).astype(int)

    cm = confusion_matrix(y, yhat)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"Confusion matrix ({name})")
    fig.tight_layout(); fig.savefig(fig_dir / f"{name}_confusion_matrix.png"); plt.close(fig)

    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot(fpr, tpr, color="#2e7d32", label=f"AUC = {roc_auc_score(y, p):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate (weed)", title=f"ROC curve ({name})")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(fig_dir / f"{name}_roc.png"); plt.close(fig)

    prec, rec, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot(rec, prec, color="#2e7d32", label=f"AP = {average_precision_score(y, p):.3f}")
    ax.axhline(y.mean(), ls="--", color="#999", lw=1, label=f"baseline = {y.mean():.2f}")
    ax.set(xlabel="Recall (weed)", ylabel="Precision (weed)", title=f"Precision–recall ({name})", ylim=(0, 1.02))
    ax.legend(loc="lower left"); fig.tight_layout(); fig.savefig(fig_dir / f"{name}_pr.png"); plt.close(fig)

    if history_csv.exists():
        h = pd.read_csv(history_csv)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, m in zip(axes, ["loss", "accuracy"]):
            ax.plot(h["epoch"] + 1, h[m], label="train", color="#2e7d32")
            ax.plot(h["epoch"] + 1, h[f"val_{m}"], label="validation", color="#f9a825")
            ax.set(xlabel="Epoch", ylabel=m.capitalize(), title=f"{m.capitalize()} ({name})")
            ax.legend()
        fig.tight_layout(); fig.savefig(fig_dir / f"{name}_learning_curves.png"); plt.close(fig)

    wrong = np.where(yhat != y)[0][:16]
    if len(wrong):
        cols = 8
        rows = int(np.ceil(len(wrong) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9))
        for ax in np.atleast_1d(axes).ravel():
            ax.axis("off")
        for ax, i in zip(np.atleast_1d(axes).ravel(), wrong):
            ax.imshow(images[i])
            ax.set_title(f"true {classes[y[i]]}\np(weed)={p[i]:.2f}", fontsize=7)
        fig.suptitle(f"Misclassified test patches ({name})", fontsize=10)
        fig.tight_layout(); fig.savefig(fig_dir / f"{name}_mistakes.png"); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="custom_cnn")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    d, t, p = cfg["data"], cfg["train"], cfg["paths"]
    model = keras.models.load_model(p["models"] / f"{args.model}.keras")

    val = load_split(p["processed"], "val", d["classes"], d["image_size"], t["batch_size"], False, t["seed"])
    test = load_split(p["processed"], "test", d["classes"], d["image_size"], t["batch_size"], False, t["seed"])

    yv, pv, _ = predict(model, val)
    thr = best_threshold(yv, pv)
    y, prob, images = predict(model, test)

    result = {"model": args.model, "threshold_from_val": thr, "n_test": int(len(y)),
              "test": {k: round(float(v), 4) for k, v in metrics(y, prob, thr).items()},
              "test_at_0.5": {k: round(float(v), 4) for k, v in metrics(y, prob, 0.5).items()}}
    print(json.dumps(result, indent=2))
    print(classification_report(y, (prob >= thr).astype(int), target_names=d["classes"], digits=3))

    out = p["reports"] / f"metrics_{args.model}.json"
    out.write_text(json.dumps(result, indent=2))
    figures(args.model, y, prob, thr, images, d["classes"], p["reports"] / f"history_{args.model}.csv",
            p["reports"] / "figures")
    print(f"Wrote {out} and figures to {p['reports'] / 'figures'}")


if __name__ == "__main__":
    main()
