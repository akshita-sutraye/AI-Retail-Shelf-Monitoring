import tempfile
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Shelf Monitor", layout="wide")
st.title("AI Retail Shelf Monitoring")

MODELS = {
    "Transfer learning": "models/transfer_best.pt",
    "From scratch": "models/scratch_best.pt",
}

@st.cache_resource          # load each model only once
def load_model(path):
    return YOLO(path)

# Sidebar controls
choice = st.sidebar.selectbox("Model", list(MODELS))
conf = st.sidebar.slider("Confidence", 0.05, 0.95, 0.45, 0.05)
mode = st.sidebar.radio("Input", ["Image", "Video", "Webcam"])
model = load_model(MODELS[choice])

def detect(frame):
    start = time.time()
    result = model.predict(frame, conf=conf, verbose=False)[0]
    fps = 1 / (time.time() - start)
    result.names = {i: "Empty Shelf" for i in result.names}
    output = result.plot()          # draws boxes, labels, confidence
    cv2.putText(output, f"FPS: {fps:.1f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return output, len(result.boxes)

def show_alert(box, count):
    if count:
        box.warning(f"Restock alert: {count} empty space(s) detected")
    else:
        box.success("No empty spaces detected")

def play(source):
    alert = st.empty()
    screen = st.empty()
    cap = cv2.VideoCapture(source)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            output, count = detect(frame)
            show_alert(alert, count)
            screen.image(output, channels="BGR")
    finally:
        cap.release()

if mode == "Image":
    file = st.file_uploader("Upload a shelf image", type=["jpg", "jpeg", "png"])
    if file:
        image = np.array(Image.open(file).convert("RGB"))
        output, count = detect(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        show_alert(st.empty(), count)
        st.image(output, channels="BGR")

elif mode == "Video":
    file = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])
    if file:
        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp.write(file.read())
        temp.close()
        play(temp.name)

else:
    if st.checkbox("Start webcam"):
        play(0)                     # 0 = your default camera