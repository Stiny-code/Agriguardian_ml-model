from flask import Flask, request, jsonify
from PIL import Image
import io
import torch
import torch.nn as nn
from torchvision import transforms
import json
import os
from flask_cors import CORS   # IMPORT CORS

app = Flask(__name__)
CORS(app)    # ENABLE CORS FOR WEBSITE

# -------------------------------------
# CONFIG
# -------------------------------------
MODEL_PATH = "elachi_cnn.pth"
LABEL_MAP_PATH = "dataset_1/train_label_map.json"
IMG_SIZE = 128

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------
# CLEAN LABEL NAMES
# -------------------------------------
clean_labels = {
    "Blight1000": "Blight Disease",
    "Healthy_1000": "Healthy Leaf",
    "Phylosticta_LS_1000": "Phyllosticta Leaf Spot"
}

# -------------------------------------
# LOAD CLASS NAMES
# -------------------------------------
with open(LABEL_MAP_PATH, "r") as f:
    raw_map = json.load(f)

class_names = [clean_labels[raw_map[str(i)]] for i in sorted(map(int, raw_map.keys()))]

# -------------------------------------
# LOAD SOLUTIONS FILE
# -------------------------------------
with open("disease_solutions.json", "r") as f:
    solution_map = json.load(f)

# -------------------------------------
# LOAD MODEL
# -------------------------------------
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

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# -------------------------------------
# PREDICT ENDPOINT (Browser + ESP32)
# -------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    img_bytes = None

    # ---- CASE 1: Browser Upload (FormData: file=) ----
    if "file" in request.files:
        img_bytes = request.files["file"].read()

    # ---- CASE 2: ESP32 raw JPEG ----
    elif request.data:
        img_bytes = request.data

    else:
        return jsonify({"error": "No image data received"}), 400

    # Convert to PIL
    try:
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        return jsonify({"error": "Invalid image data"}), 400

    # Transform
    tensor = transform(image).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0]
        idx = torch.argmax(probs).item()

    prediction = class_names[idx]
    confidence = float(probs[idx] * 100)
    solution = solution_map.get(prediction, "No solution found.")

    return jsonify({
        "prediction": prediction,
        "confidence": confidence,
        "solution": solution
    })


# -------------------------------------
# RUN FLASK FOR LAN (ESP32 requires this)
# -------------------------------------
if __name__ == "__main__":
    # host=0.0.0.0 → ESP32 can connect
    app.run(host="0.0.0.0", port=5000, debug=True)
