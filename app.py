"""
Streamlit Live Test App — Gender Detection Model
--------------------------------------------------
Loads the gender.keras model trained in the notebook and lets you
upload an image or use your webcam to get a live Male/Female prediction.

Run with:
     streamlit run app.py --server.port 8080
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from sklearn import preprocessing

import utils.transport
import utils.session
# ============================================================
# CONFIG — must match the training notebook exactly
# ============================================================
IMG_SIZE = 128
MODEL_PATH = "gender.keras"
CLASS_NAMES = {0: "Female", 1: "Male"}

st.set_page_config(page_title="Gender Detection", page_icon="🧑‍🤝‍🧑", layout="centered")


# ============================================================
# LOAD MODEL (cached so it only loads once per session)
# ============================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)


# ============================================================
# PREPROCESSING — replicates the training pipeline exactly:
#   1. Grayscale
#   2. Resize to 128x128
#   3. Flatten to (1, 16384)
#   4. L2-normalize with sklearn.preprocessing.normalize
# ============================================================
def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    img = np.array(pil_image.convert("L"))
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.reshape(1, IMG_SIZE * IMG_SIZE).astype("float64")
    img = preprocessing.normalize(img)
    return img


def show_prediction(pil_image: Image.Image):
    col1, col2 = st.columns(2)

    with col1:
        st.image(pil_image, caption="Input Image", use_container_width=True)

    with col2:
        with st.spinner("Predicting..."):
            processed = preprocess_image(pil_image)
            prediction = model.predict(processed, verbose=0)[0]
            predicted_class = int(np.argmax(prediction))
            confidence = float(prediction[predicted_class]) * 100

        st.subheader("Prediction")
        label = CLASS_NAMES[predicted_class]
        color = "🔵" if label == "Male" else "🔴"
        st.metric(label="Predicted Gender", value=f"{color} {label}")
        st.write(f"Confidence: **{confidence:.2f}%**")

        st.write("---")
        st.write("**Class Probabilities**")
        st.write(f"Female: {prediction[0] * 100:.2f}%")
        st.progress(float(prediction[0]))
        st.write(f"Male: {prediction[1] * 100:.2f}%")
        st.progress(float(prediction[1]))


# ============================================================
# UI
# ============================================================
st.title("🧑‍🤝‍🧑 Gender Detection — Live Test")
st.write("Choose an input method below to get a **Male** or **Female** prediction.")

if not model_loaded:
    st.error(
        f"Could not load the model from `{MODEL_PATH}`.\n\n"
        f"Error: {load_error}\n\n"
        "Make sure `gender.keras` is in the same folder as this app, "
        "or update `MODEL_PATH` at the top of the script."
    )
    st.stop()

# ── Input method selector ────────────────────────────────────
tab_upload, tab_webcam = st.tabs(["📁 Upload Image", "📷 Live Webcam"])

with tab_upload:
    st.write("Upload a face image (JPG, JPEG, or PNG).")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        pil_image = Image.open(uploaded_file)
        show_prediction(pil_image)
    else:
        st.info("👆 Upload an image to get started.")

with tab_webcam:
    st.write("Click **Take Photo** to capture a frame from your webcam.")
    camera_image = st.camera_input("Take a photo")

    if camera_image is not None:
        pil_image = Image.open(camera_image)
        show_prediction(pil_image)
    else:
        st.info("📷 Allow camera access and take a photo to get a prediction.")

st.write("---")
with st.expander("ℹ️ About this app"):
    st.write(
        "- Model: Dense(128, relu) → Dense(64, relu) → Dense(2, softmax)\n"
        "- Input: grayscale, resized to 128×128, flattened, L2-normalized\n"
        "- Trained on a labeled men/women image dataset"
    )
