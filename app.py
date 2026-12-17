import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download

st.title("Oil Detection App")
st.write("Upload a seismic image to check for oil")

model_path = hf_hub_download(
    repo_id="aryan-iit-kgp/OIL-DETECTION-MODEL",
    filename="oil_model_v2.h5"
)
model = tf.keras.models.load_model(model_path)

# Model ko kya size chahiye, khud pata karo
h, w, c = model.input_shape[1], model.input_shape[2], model.input_shape[3]
st.write(f"Model expects: {w}x{h}, Channels: {c}")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    if c == 1:
        image = Image.open(uploaded_file).convert('L').resize((w, h))
    else:
        image = Image.open(uploaded_file).convert('RGB').resize((w, h))
    st.image(image, caption="Uploaded Image")
    img_array = np.array(image) / 255.0
    if c == 1:
        img_array = np.expand_dims(img_array, axis=-1)
    img_array = np.expand_dims(img_array, axis=0)
    pred = model.predict(img_array)[0]
    # Agar 2 outputs hai to dusra wala oil hai
    prediction = pred[1] if len(pred) > 1 else pred[0]
    if prediction > 0.5:
        st.success(f"OIL FOUND! Confidence: {prediction*100:.1f}%")
    else:
        st.error(f"NO OIL FOUND! Confidence: {(1-prediction)*100:.1f}%")
