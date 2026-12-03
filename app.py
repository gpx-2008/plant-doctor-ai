
import streamlit as st
from transformers import pipeline
from PIL import Image

st.set_page_config(
    page_title="Plant Doctor AI",
    page_icon="🌿",
    layout="wide"
)

@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model="neghani/plantvillage-mobilenetv2",
        revision="v1.0"
    )

st.title("🌿 Plant Doctor AI")
st.subheader("AI-powered Plant Disease Detection")
st.write("Upload a leaf image to identify its likely category.")

uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Leaf", width=350)

    if st.button("🔍 Analyse Plant"):
        with st.spinner("AI is analysing your image..."):

            classifier = load_model()
            predictions = classifier(image, top_k=3)

        st.success("Analysis completed!")

        best = predictions[0]

        st.markdown("### 🌱 Prediction")
        st.write("**Category:**", best["label"])
        st.write(
            "**Confidence:**",
            f"{best['score'] * 100:.2f}%"
        )

        st.markdown("### Top 3 Predictions")

        for item in predictions:
            label = item["label"].replace("___", " - ").replace("_", " ")
            st.write(label)
            st.progress(float(item["score"]))

        st.warning(
            "This is an AI-generated estimate, "
            "not a confirmed plant disease diagnosis."
        )

st.markdown("---")
st.caption("Built using Python, MobileNetV2, Hugging Face and Streamlit.")
