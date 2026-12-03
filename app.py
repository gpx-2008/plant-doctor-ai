
import gradio as gr
from transformers import pipeline

MODEL_NAME = "neghani/plantvillage-mobilenetv2"

print("Loading Plant Doctor AI...")

classifier = pipeline(
    "image-classification",
    model=MODEL_NAME,
    revision="v1.0"
)

disease_info = {
    "healthy": "The model classified this leaf as healthy.",
    "early blight": "A fungal disease associated with leaf spots.",
    "late blight": "A disease that can affect leaves and other plant parts.",
    "bacterial spot": "A bacterial disease that can cause leaf spots.",
    "powdery mildew": "A fungal disease associated with powder-like growth.",
    "black rot": "A fungal disease that can affect leaves and fruit.",
    "leaf mold": "A fungal disease associated with leaf discoloration."
}

def predict_disease(image):

    if image is None:
        return {}, "Please upload an image."

    image = image.convert("RGB")
    predictions = classifier(image, top_k=3)

    results = {
        p["label"].replace("___", " - ").replace("_", " "):
        float(p["score"])
        for p in predictions
    }

    best = predictions[0]
    label = best["label"].replace("___", " - ").replace("_", " ")
    confidence = best["score"] * 100

    info = "No additional information available."

    for disease, description in disease_info.items():
        if disease in label.lower():
            info = description
            break

    if confidence < 50:
        report = f"""
### ⚠️ Uncertain result

Predicted category: **{label}**

Confidence: **{confidence:.2f}%**

Please try a clearer image.
"""
    else:
        report = f"""
### 🌱 Plant Doctor Report

**Predicted category:** {label}

**Confidence:** {confidence:.2f}%

**Information:** {info}

This is an AI estimate, not a confirmed diagnosis.
Consult an agricultural expert before making treatment decisions.
"""

    return results, report


with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🌿 Plant Doctor AI
    ### AI-powered plant disease detection

    Upload a plant leaf image to get started.
    """)

    with gr.Row():

        with gr.Column():
            image = gr.Image(
                type="pil",
                label="Upload a leaf image"
            )

            button = gr.Button(
                "Analyse Plant",
                variant="primary"
            )

        with gr.Column():
            output = gr.Label(
                label="Top predictions",
                num_top_classes=3
            )

            report = gr.Markdown()

    button.click(
        predict_disease,
        inputs=image,
        outputs=[output, report]
    )

    gr.Markdown("""
    ---
    Built using MobileNetV2, Hugging Face,
    Transformers, Python and Gradio.

    Educational use only. Not a professional diagnosis.
    """)

demo.launch()
