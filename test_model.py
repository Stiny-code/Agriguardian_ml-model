import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import json
import os

MODEL_PATH = "elachi_cnn.pth"
LABEL_MAP_PATH = "train_label_map.json"
TEST_IMAGE = "test.jpg"   # <-- change this to your leaf image

IMG_SIZE = 128

device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------
# Load class names
# --------------------------

if os.path.exists(LABEL_MAP_PATH):
    with open(LABEL_MAP_PATH, "r") as f:
        raw_map = json.load(f)

    idx_to_name = {int(k): v for k, v in raw_map.items()}
    class_names = []
    for i in sorted(idx_to_name.keys()):
        name = idx_to_name[i]
        name = name.replace("_1000", "").replace("LS", "Leaf Spot")
        class_names.append(name)
else:
    class_names = ["Blight", "Healthy", "Phyllosticta Leaf Spot"]

num_classes = len(class_names)

# --------------------------
# CNN Model (same as train)
# --------------------------

model = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),

    nn.Flatten(),
    nn.Linear(128 * 16 * 16, 256), nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, num_classes)
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# --------------------------
# Transform
# --------------------------

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# --------------------------
# Load and predict
# --------------------------

image = Image.open(TEST_IMAGE).convert("RGB")
img_tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(img_tensor)
    probs = torch.softmax(output, dim=1)[0]
    pred_idx = torch.argmax(probs).item()

pred_class = class_names[pred_idx]
confidence = probs[pred_idx].item() * 100

print("\n==========================")
print(f"Predicted Class : {pred_class}")
print(f"Confidence      : {confidence:.2f}%")
print("==========================\n")