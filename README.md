
# 🌿 Plant Doctor AI

An AI-powered plant disease detection application
using computer vision and deep learning.

## Features

- Upload plant leaf images
- Predict plant disease categories
- Display top 3 AI predictions
- Show confidence scores
- Provide basic disease information
- Interactive Gradio interface

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- MobileNetV2
- Gradio
- PIL

## AI Model

neghani/plantvillage-mobilenetv2

The model classifies images into 38 plant
health and disease categories.

## How to Run

Install dependencies:

pip install -r requirements.txt

Run the application:

python app.py

## How It Works

1. User uploads a leaf image.
2. Image is converted into RGB format.
3. MobileNetV2 processes the image.
4. The model predicts the most likely categories.
5. The application displays predictions and scores.

## Limitations

- Performance depends on image quality.
- Real-world field images may produce less reliable results.
- The model supports only its trained categories.
- Predictions are not professional diagnoses.

## Disclaimer

This project is for educational purposes only.
Consult an agricultural expert for actual plant
disease identification and treatment decisions.

## Author

Gopika Sathish
