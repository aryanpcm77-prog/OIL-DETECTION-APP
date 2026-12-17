# STEP 1: CLIP Gate
labels = [
    "a seismic reflection section with horizontal geological layers, wiggles, faults",
    "a colored seismic image with rainbow colors showing underground layers",
    "a photo of a document, ID card, paper, person, selfie, everyday object, text"
]
inputs = clip_proc(text=labels, images=orig, return_tensors="pt", padding=True)
with torch.no_grad():
    out = clip_model(**inputs)
    probs = out.logits_per_image.softmax(dim=1)[0]
# Pehle 2 seismic hai, teesra non-seismic hai
seismic_score = (probs[0].item() + probs[1].item()) * 100
st.write(f"Seismic Score: {seismic_score:.1f}%")
if seismic_score < 70:
    st.warning("⛔ YE SEISMIC IMAGE NAHI HAI!")
    st.stop()
