import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from backend.app.agents.specialist_agent.specialist_model import StrokeClassifier
from backend.app.agents.specialist_agent.specialist_config import StrokeConfig


ROOT = Path("backend/app/datasets/specialist_agent/stroke_ct")
IMAGE_DIR = ROOT / "testing" / "PNG"
LABEL_FILE = ROOT / "testing" / "labels.csv"

CLASS_NAMES = ["haemorrhagic", "ischemic", "normal"]

cfg = StrokeConfig()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((cfg.image_size, cfg.image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])

print("Loading existing stroke checkpoint...")

model = StrokeClassifier(num_classes=cfg.num_classes)

checkpoint = torch.load(
    cfg.model_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint, strict=True)
model.to(device)
model.eval()

print("Checkpoint loaded successfully.")

records = []

with open(LABEL_FILE, newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image_id = row["image_id"].strip()
        true_label = int(row["Stroke"])

        if true_label not in (0, 1):
            raise ValueError(f"Unexpected label: {true_label}")

        filename = Path(image_id).name

        if not Path(filename).suffix:
            filename += ".png"

        image_path = IMAGE_DIR / filename

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        records.append((image_path, true_label))


true_labels = []
predicted_labels = []
three_class_counts = [0, 0, 0]

print(f"\nEvaluating {len(records)} images...")

with torch.no_grad():
    for image_path, true_label in records:

        with Image.open(image_path) as image:
            image = image.convert("L").convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)

        output = model(tensor)
        predicted_class = output.argmax(dim=1).item()

        three_class_counts[predicted_class] += 1

        # haemorrhagic / ischemic -> stroke
        # normal -> normal
        predicted_binary = 0 if predicted_class == 2 else 1

        true_labels.append(true_label)
        predicted_labels.append(predicted_binary)


tn = fp = fn = tp = 0

for actual, predicted in zip(true_labels, predicted_labels):
    if actual == 0 and predicted == 0:
        tn += 1
    elif actual == 0 and predicted == 1:
        fp += 1
    elif actual == 1 and predicted == 0:
        fn += 1
    else:
        tp += 1


total = len(true_labels)
accuracy = (tp + tn) / total
precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
specificity = tn / (tn + fp) if tn + fp else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("\n========== STROKE BINARY EVALUATION ==========")
print("Test images:", total)
print("Ground truth: 0 = normal, 1 = stroke")
print("Model classes:", CLASS_NAMES)

print("\nThree-class prediction counts:")
for index, name in enumerate(CLASS_NAMES):
    print(f"{name}: {three_class_counts[index]}")

print("\nConfusion Matrix:")
print("                 Predicted Normal | Predicted Stroke")
print(f"Actual Normal:       {tn:5}       |      {fp:5}")
print(f"Actual Stroke:       {fn:5}       |      {tp:5}")

print("\nMetrics:")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1-score:    {f1:.4f}")

print("\nEvaluation completed.")
