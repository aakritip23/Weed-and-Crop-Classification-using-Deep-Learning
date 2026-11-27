"""Streamlit demo: upload a close-up photo of a plant and get crop vs weed.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from weedcrop.config import load_config  # noqa: E402
from weedcrop.predict import classify, load_threshold  # noqa: E402

st.set_page_config(page_title="Crop or weed?", page_icon="🌱", layout="centered")
cfg = load_config()
MODELS = sorted(p.stem for p in cfg["paths"]["models"].glob("*.keras"))


@st.cache_resource
def get_model(name: str):
    from tensorflow import keras

    return keras.models.load_model(cfg["paths"]["models"] / f"{name}.keras")


st.title("Crop or weed?")
st.write(
    "Upload a close-up of a single plant, like the cut-outs this model was trained on: "
    "sesame crops and weeds photographed from above."
)

if not MODELS:
    st.error("No trained model found in models/. Run `python -m weedcrop.train` first.")
    st.stop()

name = st.selectbox("Model", MODELS)
files = st.file_uploader("Images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if files:
    model = get_model(name)
    thr = load_threshold(cfg["paths"]["reports"], name)
    images = [Image.open(f) for f in files]
    results = classify(model, images, cfg["data"]["image_size"], thr)
    cols = st.columns(min(3, len(images)))
    for i, (img, r) in enumerate(zip(images, results)):
        with cols[i % len(cols)]:
            st.image(img, use_container_width=True)
            conf = r["p_weed"] if r["label"] == "weed" else 1 - r["p_weed"]
            st.markdown(f"**{r['label'].capitalize()}** · {conf:.0%} confident")
    st.caption(f"Decision threshold {thr:.2f} on P(weed), chosen on the validation set.")
