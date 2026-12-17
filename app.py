import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download
import cv2

st.title("Oil Detection App")
st.write("Upload a seismic image to check for oil")

model_path = hf_hub_download(
    repo_id="aryan-iit-kgp/OIL-DETECTION-MODEL",
    filename="oil_model_v2.h5"
)
model = tf.keras.models.load_model(model_path)
h, w, c = model.input_shape[1], model.input_shape[2], model.input_shape[3]

def is_seismic(img_pil):
    # 1. Colour check - Seismic mostly grey hota hai
    img_np = np.array(img_pil.convert('RGB'))
    # Saturation check
    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].mean()
    # 2. Sharp text / face jaisa edge bahut zyada ho toh non-seismic
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150).mean()
    # Seismic: saturation low (<40), edges medium
    # Aadhar / Selfie: saturation high ya edges bahut high
    if saturation > 45:
        return False, f"Colour bahut zyada hai (Saturation: {saturation:.1f}) - Seismic grey hota hai"
    if edges > 25:
        return False, f"Text / Photo jaisa sharp edge hai (Edge: {edges:.1f}) - Seismic me layer hoti hai"
    return True, "Seismic lag rahi hai"

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    orig = Image.open(uploaded_file).convert('RGB')
    st.image(orig, caption="Uploaded Image")

    # STEP 1: Seismic hai ya nahi?
    seismic, reason = is_seismic(orig)
    st.write(f"Check: {reason}")

    if not seismic:
        st.warning("⛔ YE SEISMIC IMAGE NAHI HAI! Oil check nahi hoga. Sirf seismic section upload karo.")
        st.stop()

    # STEP 2: Agar seismic hai, tabhi Oil check
    st.success("✅ Seismic Image Confirmed. Ab Oil Check ho raha hai...")
    if c == 1:
        image = orig.convert('L').resize((w, h))
    else:
        image = orig.convert('RGB').resize((w, h))
    img_array = np.array(image) / 255.0
    if c == 1:
        img_array = np.expand_dims(img_array, axis=-1)
    img_array = np.expand_dims(img_array, axis=0)
    pred = model.predict(img_array)[0]
    prediction = pred[1] if len(pred) > 1 else pred[0]
    if prediction > 0.5:
        st.success(f"OIL FOUND! Confidence: {prediction*100:.1f}%")
    else:
        st.error(f"NO OIL FOUND! Confidence: {(1-prediction)*100:.1f}%")
