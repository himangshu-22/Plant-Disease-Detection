"""Leaf screening demo, adapted from the Hia Kalita classifier in the repository history."""
from io import BytesIO
import json
import os
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

MODEL_REPO = "himangshu-22/Plant-Disease-Detection-Model"
MODEL_FILE = "plant_hybrid_stacking.pkl"
BASE_DIR = Path(__file__).resolve().parent
st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="wide")


class ModelUnavailable(Exception):
    pass


def model_file():
    local = BASE_DIR / MODEL_FILE
    if local.is_file():
        return local
    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            token = st.secrets["HF_TOKEN"]
        except (KeyError, FileNotFoundError):
            token = False
    try:
        return hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, token=token)
    except Exception:
        # Never put HTTP headers or access tokens into the public UI.
        raise ModelUnavailable() from None


@st.cache_resource(show_spinner=False)
def load_all():
    import joblib
    path = model_file()
    from tensorflow.keras.applications import ResNet50, DenseNet121, MobileNetV2
    model = joblib.load(path)
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    encoder = joblib.load(BASE_DIR / "label_encoder.pkl")
    nets = [build(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
            for build in (ResNet50, DenseNet121, MobileNetV2)]
    return model, scaler, encoder, nets, Lock()


def is_leaf(image):
    red, green, blue = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
    return np.mean((green > red) & (green > blue)) > 0.1


def extract_features(image, nets):
    from tensorflow.keras.applications.resnet50 import preprocess_input as resnet
    from tensorflow.keras.applications.densenet import preprocess_input as dense
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobile
    pixels = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)[None, ...]
    features = [net.predict(transform(pixels.copy()), verbose=0)
                for net, transform in zip(nets, (resnet, dense, mobile))]
    return np.concatenate(features, axis=1)


def rank_scores(model, encoder, x):
    labels = encoder.inverse_transform(np.asarray(model.classes_, dtype=int))
    scores = model.predict_proba(x)[0]
    if len(labels) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid class scores")
    return sorted([(str(k), float(v)) for k, v in zip(labels, scores)],
                  key=lambda pair: pair[1], reverse=True)


def analyse(photo):
    model, scaler, encoder, nets, lock = load_all()
    with lock:
        x = scaler.transform(extract_features(photo, nets))
        prediction = encoder.inverse_transform(np.asarray(model.predict(x), dtype=int))[0]
        return str(prediction), rank_scores(model, encoder, x)


SAMPLE_DIR = BASE_DIR / "sample_images"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


def pick_image():
    """Read a bundled sample or a visitor's upload as bytes, without saving uploads."""
    try:
        files = sorted(
            p.name for p in SAMPLE_DIR.glob("*")
            if p.is_file() and not p.is_symlink()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    except OSError:
        files = []

    if files:
        mode = st.radio(
            "Image source", ["Try a sample", "Upload my own"], horizontal=True
        )
        if mode == "Try a sample":
            name = st.selectbox(
                "Choose a sample", files,
                format_func=lambda n: Path(n).stem.replace("_", " "),
            )
            st.caption("Sample names come from the files. The model uses only the photo.")
            try:
                with (SAMPLE_DIR / name).open("rb") as f:
                    return f.read(MAX_BYTES + 1)
            except OSError:
                st.error("Could not read this sample. Choose another or upload a photo.")
                return None

    upload = st.file_uploader("Choose a JPG or PNG", type=["png", "jpg", "jpeg"])
    if upload is None:
        return None
    if upload.size > MAX_BYTES:
        st.error("Choose a photo up to 10 MB.")
        return None
    return upload.getvalue()


def read_photo(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Empty or oversized image")
    with Image.open(BytesIO(data)) as source:
        if source.format not in ("PNG", "JPEG") or source.width * source.height > MAX_PIXELS:
            raise ValueError("Unsupported image")
        return ImageOps.exif_transpose(source).convert("RGB")


st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width:1060px;padding-top:3rem}
.banner {background:linear-gradient(110deg,#103e34,#24624e);color:white;
padding:2rem;border-radius:18px;margin-bottom:1rem}
.banner small {letter-spacing:.18em;color:#d5ec9a}
.banner h1 {color:white;font: 500 2.6rem Georgia;padding:.5rem 0}
div.stButton>button[kind="primary"] {background:#176348;border:0}
</style>
<div class="banner"><small>FIELD NOTES &nbsp; / &nbsp; LEAF ANALYSIS</small>
<h1>Plant disease screening</h1>Compare possible matches for a single leaf photograph.</div>
""", unsafe_allow_html=True)
history = st.session_state.setdefault("scans", [])
left, right = st.columns([1, 1.12], gap="large")
photo = None
with left:
    st.subheader("Leaf photograph")
    data = pick_image()
    if data is not None:
        try:
            photo = read_photo(data)
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
            st.error("Choose a readable JPEG or PNG up to 10 MB and 20 megapixels.")
    if photo is not None:
        key = sha256(data).hexdigest()
        preview = photo.copy()
        preview.thumbnail((600, 420))
        st.image(preview, caption=f"{photo.width} × {photo.height} pixels")
        if min(photo.size) < 224:
            st.warning("Small image. A higher resolution photo may show more detail.")
        if not is_leaf(preview):
            st.warning("Little green detected. Check the subject. Discoloured leaves can trigger this warning.")
    run = st.button("Analyse leaf", type="primary", disabled=photo is None, use_container_width=True)

with right:
    st.subheader("Screening result")
    if run and photo is not None:
        try:
            with st.spinner("Extracting features and comparing classes…"):
                label, ranked = analyse(photo)
            history[:] = [dict(id=key, prediction=label, scores=ranked)] + [
                entry for entry in history if entry["id"] != key][:9]
        except ModelUnavailable:
            st.error("Unable to download the classifier. Check the model filename, network connection and HF_TOKEN read access in Streamlit Secrets.")
        except Exception as exc:
            st.error(f"Analysis failed ({type(exc).__name__}). Check the model files, dependencies and network connection.")
    result = next((r for r in history if photo is not None and r["id"] == key), None)
    if result:
        st.caption("CLASSIFIER PREDICTION")
        st.text(result["prediction"].replace("_", " "))
        st.markdown("**Highest model scores**")
        for name, score in result["scores"][:3]:
            st.progress(min(1., max(0., score)), text=f"{' '.join(name.replace('_', ' ').split())} · {score:.1%}")
        st.caption("Scores compare known classes. Even a high score can be wrong for an unfamiliar plant.")
        with st.expander("All classes"):
            st.table([{"Class": " ".join(n.replace("_", " ").split()), "Score": f"{p:.3%}"} for n,p in result["scores"]])
        st.download_button("Save result · JSON", json.dumps(result, indent=2), "leaf-result.json", "application/json")
    else:
        st.info("Select Analyse leaf to see the three highest scores.")
        st.markdown("**For a clearer photo**\n\n- Use even daylight.\n- Fill the frame with one leaf.\n- Keep spots and edges in focus.")
st.divider()
st.subheader("Recent results")
st.caption("Last 10 distinct photos in this session. Short IDs identify the image content.")
if history:
    st.table([{"Image ID": h["id"][:8], "Prediction": " ".join(h["prediction"].replace("_", " ").split()),
               "Highest score": f"{h['scores'][0][1]:.1%}"} for h in history])
    if st.button("Clear results"):
        history.clear()
        st.rerun()
else:
    st.caption("No photos analysed yet.")
st.caption("Academic screening only. Confirm suspected disease with an agricultural specialist.")
st.markdown("[Project repository](https://github.com/himangshu-22/Plant-Disease-Detection)"
            f" · [Model](https://huggingface.co/{MODEL_REPO})")

