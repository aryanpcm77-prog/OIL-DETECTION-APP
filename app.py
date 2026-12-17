import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download
import torch
from transformers import CLIPProcessor, CLIPModel

st.title("Oil Detection App")
st.write("Upload a seismic image to check for oil")

@st.cache_resource
def load_gate():
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return m, p

clip_model, clip_proc = load_gate()

model_path = hf_hub_download(repo_id="aryan-iit-kgp/OIL-DETECTION-MODEL", filename="oil_model_v2.h5")
model = tf.keras.models.load_model(model_path)
h, w, c = model.input_shape[1], model.input_shape[2], model.input_shape[3]

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    orig = Image.open(uploaded_file).convert('RGB')
    st.image(orig, caption="Uploaded Image")

    # STEP 1: Seismic hai ya nahi? - Colour nahi, Pattern dekhega
    labels = [
        "a seismic reflection section with horizontal geological layers, wiggles, faults",
        "a colored seismic image with rainbow colors showing underground layers",
        "a photo of a document, ID card, paper, person, selfie, everyday object, text"
    ]
    inputs = clip_proc(text=labels, images=orig, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = clip_model(**inputs)
        probs = out.logits_per_image.softmax(dim=1)[0]
    seismic_score = (probs[0].item() + probs[1].item()) * 100
    st.write(f"Seismic Score: {seismic_score:.1f}%")

    if seismic_score < 70:
        st.warning("⛔ YE SEISMIC IMAGE NAHI HAI! Oil check nahi hoga.")
        st.stop()

    # STEP 2: Oil Check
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
