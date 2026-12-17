import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download, InferenceClient
import io

st.title("Oil Detection App")
st.write("Upload a seismic image to check for oil")

# Gate ke liye HF API - torch ki jarurat nahi
client = InferenceClient(model="openai/clip-vit-base-patch32")

model_path = hf_hub_download(repo_id="aryan-iit-kgp/OIL-DETECTION-MODEL", filename="oil_model_v2.h5")
model = tf.keras.models.load_model(model_path)
h, w, c = model.input_shape[1], model.input_shape[2], model.input_shape[3]

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    orig = Image.open(uploaded_file).convert('RGB')
    st.image(orig, caption="Uploaded Image")

    # STEP 1: Seismic hai ya nahi? - Pattern se, Colour se nahi
    buf = io.BytesIO()
    orig.save(buf, format="JPEG")
    try:
        res = client.image_classification(buf.getvalue(), candidate_labels=[
            "seismic reflection section with horizontal geological layers",
            "colored seismic image with rainbow colors showing underground layers",
            "photo of a document, ID card, paper, person, selfie, everyday object"
        ])
        # res = list of dict with label, score
        seismic_score = sum([r['score'] for r in res if 'seismic' in r['label']]) * 100
        st.write(f"Seismic Score: {seismic_score:.1f}%")
    except Exception as e:
        st.write(f"Gate me error, direct Oil check kar rahe hain: {e}")
        seismic_score = 100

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
