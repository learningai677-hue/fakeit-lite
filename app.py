# app.py
import streamlit as st
from PIL import Image
import torch
from torchvision import models, transforms
import torch.nn as nn

# Load model
@st.cache_resource
def load_model():
    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    model.load_state_dict(torch.load('fakeit_lite_model.pth', map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()
class_names = ['Fake', 'Real']

# Image transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict_image(image, model):
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(image)
        probs = torch.nn.functional.softmax(output[0], dim=0)
        confidence, pred = torch.max(probs, 0)
        return class_names[pred], confidence.item()

# Streamlit app
st.set_page_config(page_title="FakeIt Lite", layout="centered")
st.title("🧠 FakeIt Lite – Deepfake Detector")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image', use_column_width=True)

    label, conf = predict_image(image, model)
    st.markdown(f"### 🧪 Prediction: **{label}**")
    st.markdown(f"### 📊 Confidence: **{conf * 100:.2f}%**")
