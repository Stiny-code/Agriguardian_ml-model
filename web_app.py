import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import json
import os

MODEL_PATH = "elachi_cnn.pth"
LABEL_MAP_PATH = "dataset_1/train_label_map.json"
IMG_SIZE = 128

device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# CLEAN, PROFESSIONAL LABEL NAMES
# -----------------------------
clean_labels = {
    "Blight1000": "Blight Disease",
    "Healthy_1000": "Healthy Leaf",
    "Phylosticta_LS_1000": "Phyllosticta Leaf Spot"
}

# -----------------------------
# LOAD CLASS NAMES
# -----------------------------
with open(LABEL_MAP_PATH, "r") as f:
    raw_map = json.load(f)

# Convert dataset folder names → clean names
class_names = [clean_labels[raw_map[str(i)]] for i in sorted(map(int, raw_map.keys()))]

# -----------------------------
# DEFINE CNN MODEL (same as training)
# -----------------------------
model = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(128 * 16 * 16, 256), nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, len(class_names))
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# -----------------------------
# TRANSFORM
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("🌿 Elachi Leaf Disease Predictor")
st.write("Upload a leaf image to detect its disease category.")

uploaded = st.file_uploader("Upload a leaf image", type=["jpg","jpeg","png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded Leaf Image", use_container_width=True)

    t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(t)
        p = torch.softmax(out, dim=1)[0]
        idx = torch.argmax(p).item()

    pred_class = class_names[idx]
    confidence = p[idx].item() * 100

    st.subheader(f"🟢 Prediction: **{pred_class}**")
    st.subheader(f"📊 Confidence: {confidence:.2f}%")