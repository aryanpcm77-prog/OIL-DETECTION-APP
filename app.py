
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download

st.title("Oil Detection App")
st.write("Upload a seismic image to check for oil")

# Download model from Hugging Face
model_path = hf_hub_download(
    repo_id="aryan-iit-kgp/OIL-DETECTION-MODEL",
    filename="oil_model_v2.h5"
)
model = tf.keras.models.load_model(model_path)

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB').resize((224, 224))
    st.image(image, caption="Uploaded Image")

    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        st.success(f"OIL FOUND! Confidence: {prediction*100:.1f}%")
    else:
        st.error(f"NO OIL FOUND! Confidence: {(1-prediction)*100:.1f}%")
