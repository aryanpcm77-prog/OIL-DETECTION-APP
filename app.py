
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

model = tf.keras.models.load_model('oil_model_v2.h5')

st.title("🛢️ Oil Detection App")
st.write("Seismic image upload karo")

uploaded = st.file_uploader("Image choose karo", type=["jpg","png","jpeg"])

if uploaded:
    img = Image.open(uploaded).convert('RGB').resize((224,224))
    st.image(img, caption="Uploaded Image")
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    pred = model.predict(arr)[0][0]
    
    if pred > 0.5:
        st.success(f"✅ OIL MILA! Confidence: {pred*100:.1f}%")
    else:
        st.error(f"❌ OIL NAHI MILA! Confidence: {(1-pred)*100:.1f}%")
