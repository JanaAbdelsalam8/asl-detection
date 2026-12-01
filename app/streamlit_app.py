"""ASL letter detection + text writer (Streamlit)."""
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "asl_best.pt"

st.set_page_config(page_title="ASL Letter Detector", page_icon="🤟", layout="wide")

# ---------------- state ----------------
if "text" not in st.session_state:
    st.session_state.text = ""
if "last_letter" not in st.session_state:
    st.session_state.last_letter = None


@st.cache_resource
def load_model(path: str):
    return YOLO(path)


def add_letter(letter):
    st.session_state.text += letter


def add_space():
    st.session_state.text += " "


def backspace():
    st.session_state.text = st.session_state.text[:-1]


def clear_text():
    st.session_state.text = ""


def detect(model, image: Image.Image, conf: float):
    result = model.predict(image, conf=conf, verbose=False)[0]
    annotated = Image.fromarray(result.plot()[..., ::-1])  # BGR -> RGB
    detections = []
    for b in result.boxes:
        detections.append((result.names[int(b.cls)], float(b.conf)))
    detections.sort(key=lambda x: x[1], reverse=True)
    return annotated, detections


# ---------------- sidebar ----------------
st.sidebar.title("Settings")
model_path = st.sidebar.text_input("Model path", str(DEFAULT_MODEL))
conf = st.sidebar.slider("Confidence threshold", 0.1, 0.95, 0.5, 0.05)

if not Path(model_path).exists():
    st.error(f"Model not found: {model_path}. Train first: `python training/train.py`")
    st.stop()
model = load_model(model_path)

# ---------------- main ----------------
st.title("🤟 ASL Letter Detection")
st.caption("Show a hand sign, detect the letter, then add it to your text.")

left, right = st.columns([3, 2])

with left:
    source = st.radio("Input", ["Camera", "Upload image"], horizontal=True)
    img_file = st.camera_input("Take a photo of your sign") if source == "Camera" \
        else st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    st.session_state.last_letter = None
    if img_file is not None:
        image = Image.open(img_file).convert("RGB")
        annotated, dets = detect(model, image, conf)
        st.image(annotated, caption="Detection result", use_container_width=True)
        if dets:
            st.session_state.last_letter = dets[0][0]
            st.success(f"Detected: **{dets[0][0]}**  (confidence {dets[0][1]:.0%})")
            if len(dets) > 1:
                st.caption("Other detections: " + ", ".join(f"{n} ({c:.0%})" for n, c in dets[1:]))
        else:
            st.warning("No sign detected. Try better lighting or lower the threshold.")

with right:
    st.subheader("Written text")
    st.text_area("Output", value=st.session_state.text, height=150, disabled=True,
                 label_visibility="collapsed")

    letter = st.session_state.last_letter
    c1, c2, c3, c4 = st.columns(4)
    c1.button(f"➕ Add {letter}" if letter else "➕ Add", disabled=letter is None,
              on_click=add_letter, args=(letter,), use_container_width=True)
    c2.button("␣ Space", on_click=add_space, use_container_width=True)
    c3.button("⌫ Delete", on_click=backspace, use_container_width=True)
    c4.button("🗑 Clear", on_click=clear_text, use_container_width=True)
