# Weed and Crop Classification using Deep Learning

A convolutional neural network (TensorFlow/Keras) that classifies plants in top-down field photos as **crop** or **weed**.
It was built for the EE708 course project (IIT Kanpur, Prof. Rajesh M. Hegde).

The motivation is **precision spraying**: if a sprayer can tell weeds from crops plant by plant, it can treat only the
weeds and use far less herbicide.

![Sample crop and weed patches](reports/figures/sample_patches.png)

## Results

Custom CNN on the held-out test set: **337 plant patches from 47 field scenes the model never saw in training**.
Weed is the positive class.

| Metric | Score |
|---|---|
| Accuracy | **97.0%** |
| Precision (weed) | **96.0%** |
| Recall (weed) | **97.3%** |
| F1 (weed) | 96.6% |
| ROC-AUC | 0.977 |
| PR-AUC (average precision) | 0.967 |

Per-class:

| Class | Precision | Recall | Support |
|---|---|---|---|
| crop | 0.979 | 0.968 | 189 |
| weed | 0.960 | 0.973 | 148 |

The decision threshold is chosen on the **validation** set (max F1) and then applied unchanged to the test set.
Full numbers are in [reports/metrics_custom_cnn.json](reports/metrics_custom_cnn.json).

| Confusion matrix | ROC curve | Precision–recall |
|---|---|---|
| ![Confusion matrix](reports/figures/custom_cnn_confusion_matrix.png) | ![ROC](reports/figures/custom_cnn_roc.png) | ![PR](reports/figures/custom_cnn_pr.png) |

**Learning curves**

![Learning curves](reports/figures/custom_cnn_learning_curves.png)

Validation loss and accuracy swing a lot in the first ~12 epochs. This comes from BatchNorm statistics catching up on
a small dataset (about 43 steps per epoch). It settles once `ReduceLROnPlateau` lowers the learning rate. The saved
model is the checkpoint with the best validation AUC.

**Misclassified test patches**

![Mistakes](reports/figures/custom_cnn_mistakes.png)

## Dataset

[Crop and Weed Detection Data with Bounding Boxes](https://www.kaggle.com/datasets/ravirajsinh45/crop-and-weed-detection-data-with-bounding-boxes)
(Kaggle, `ravirajsinh45`). It contains 1,300 top-down photos of a sesame field with YOLO-format boxes for
two classes: `crop` (sesame) and `weed`.

![Raw photos with boxes](reports/figures/raw_photos.png)

### Preprocessing and leak-free split

The Kaggle set contains many flipped, rotated and re-cropped copies of the same scene. A random split would put copies
of one scene in both train and test and overstate accuracy. [`prepare.py`](src/weedcrop/prepare.py) handles this:

1. Compute a difference hash for every photo under all 8 flips/rotations, and merge near-duplicates with union-find.
   **1,300 photos → 309 distinct scenes.**
2. Split the **scenes** 70/15/15 into train/val/test, stratified by each scene's majority class (seed 42).
3. Cut out every labelled box with 10% margin, drop boxes under 24 px, and resize to 128×128.

| Split | Scenes | Crop | Weed | Total |
|---|---|---|---|---|
| Train | 216 | 773 | 576 | 1,349 |
| Val | 46 | 230 | 136 | 366 |
| Test | 47 | 189 | 148 | 337 |
| **Total** | **309** | **1,192** | **860** | **2,052** |

A test ([tests/test_pipeline.py](tests/test_pipeline.py)) checks that no scene appears in more than one split.

![Class counts](reports/figures/class_counts.png)

## Model

[`model.py`](src/weedcrop/model.py), about 1.2M parameters:

```
Input 128×128×3
→ Augmentation (flips, rotation, zoom, contrast, brightness; training only)
→ Rescale 1/255
→ 4 × [Conv3×3 → BN → ReLU → Conv3×3 → BN → ReLU → MaxPool]   filters 32, 64, 128, 256
→ GlobalAveragePooling → Dropout 0.4 → Dense 128 (ReLU) → Dropout 0.3
→ Dense 1 (sigmoid) = P(weed)
```

Training ([`train.py`](src/weedcrop/train.py)): Adam (lr 1e-3), binary cross-entropy, inverse-frequency class weights,
`EarlyStopping` and `ModelCheckpoint` on validation AUC, `ReduceLROnPlateau` on validation loss, batch size 32, fixed
seeds. It trains in about 35 minutes on a laptop CPU.

A MobileNetV2 transfer-learning baseline is also defined (`--model mobilenet_v2`) but has not been trained or reported yet.

## Project structure

```
├── app/streamlit_app.py      Web demo: upload a plant photo, get crop/weed + confidence
├── configs/default.yaml      Image size, split, seed, epochs, paths
├── scripts/
│   ├── download_data.py      Downloads the Kaggle dataset into data/raw/
│   └── eda_figures.py        Data-overview figures for this README
├── src/weedcrop/
│   ├── prepare.py            Duplicate grouping, leak-free split, patch extraction
│   ├── data.py               tf.data pipelines and class weights
│   ├── model.py              Custom CNN and MobileNetV2 baseline
│   ├── train.py              Training loop with callbacks and CSV history
│   ├── evaluate.py           Test metrics and figures (confusion matrix, ROC, PR, learning curves)
│   └── predict.py            Command-line prediction for an image or folder
├── tests/test_pipeline.py    Label parsing, cropping, duplicate grouping, no-leak split, model output
└── reports/                  Metrics, training history and figures
```

`data/` and `models/` are created by the scripts and are not stored in git.

## How to run

Needs Python 3.10–3.12 (TensorFlow does not support newer versions yet).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

**1. Download the data.** You need a Kaggle API token, either in `~/.kaggle/kaggle.json` or the `KAGGLE_API_TOKEN`
environment variable.

```bash
python scripts/download_data.py
```

**2. Prepare, train and evaluate.**

```bash
python -m weedcrop.prepare                    # patches into data/processed/
python -m weedcrop.train --model custom_cnn   # best model saved to models/custom_cnn.keras
python -m weedcrop.evaluate --model custom_cnn
```

**3. Predict.**

```bash
python -m weedcrop.predict path/to/image_or_folder
streamlit run app/streamlit_app.py
```

**Tests**

```bash
pytest
```

## Limitations

- **One crop and one field.** The data is sesame photographed in a single field. The model has not been tested on other
  crops, growth stages, soils or lighting.
- **Patch classification, not detection.** The model classifies plant cut-outs from the labelled boxes. A real sprayer
  would also need a detector (e.g. YOLO) to find the plants first.
- **Small test set.** 337 patches from 47 scenes, so each percentage point is about 3 patches. Treat the scores as
  approximate.
- Training on CPU is slow and validation metrics are noisy early in training (see the learning curves).

## License

Code: [MIT](LICENSE). Dataset: see its [Kaggle page](https://www.kaggle.com/datasets/ravirajsinh45/crop-and-weed-detection-data-with-bounding-boxes) for terms.
