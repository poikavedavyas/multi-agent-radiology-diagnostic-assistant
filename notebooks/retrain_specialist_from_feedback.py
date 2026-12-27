# scripts/retrain_specialist_from_feedback.py
import json
import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

FEEDBACK_PATH = Path("data/feedback_log.jsonl")
ORIGINAL_TRAIN_CSV = Path("data/original_train.csv")   # image_path,label
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_OUT = OUTPUT_DIR / "specialist_retrained_from_feedback.pth"
TRAIN_LOG = OUTPUT_DIR / "retrain_status.json"

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 5
LR_HEAD = 1e-4
LR_BACKBONE = 1e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_feedback_df(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("image_path") and rec.get("corrected_diagnosis") and rec.get("diagnosis_accuracy") == "Incorrect":
                rows.append({
                    "image_path": rec["image_path"],
                    "label": str(rec["corrected_diagnosis"]).strip().lower(),
                    "source": "feedback",
                    "case_id": rec.get("case_id", ""),
                    "notes": rec.get("notes", ""),
                    "original_prediction": rec.get("original_prediction", ""),
                })
    return pd.DataFrame(rows)

def load_original_df(path: Path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["image_path", "label"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["source"] = "original"
    return df[["image_path", "label", "source"]]

feedback_df = load_feedback_df(FEEDBACK_PATH)
original_df = load_original_df(ORIGINAL_TRAIN_CSV)

if feedback_df.empty:
    raise RuntimeError("No usable feedback rows found.")

feedback_labels = set(feedback_df["label"].unique().tolist())
original_df = original_df[original_df["label"].isin(feedback_labels)].copy()

n_feedback = len(feedback_df)
n_original = min(len(original_df), n_feedback * 5)

orig_sample = original_df.sample(n=n_original, random_state=SEED) if n_original > 0 else original_df.iloc[:0]
df = pd.concat([feedback_df[["image_path", "label", "source"]], orig_sample], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

labels = sorted(df["label"].unique().tolist())
label_to_idx = {label: i for i, label in enumerate(labels)}
df["target"] = df["label"].map(label_to_idx)

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=SEED
)

class ImageDataset(Dataset):
    def __init__(self, frame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(int(row["target"]), dtype=torch.long)

tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = ImageDataset(train_df, tfm)
val_ds = ImageDataset(val_df, val_tfm)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False

in_features = model.fc.in_features
model.fc = nn.Linear(in_features, len(labels))

for p in model.fc.parameters():
    p.requires_grad = True

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam([
    {"params": model.fc.parameters(), "lr": LR_HEAD},
], lr=LR_HEAD)

best_val_acc = 0.0
best_state = None

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    val_acc = correct / total if total else 0.0

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_state = {
            "model_state_dict": model.state_dict(),
            "labels": labels,
            "label_to_idx": label_to_idx,
            "epoch": epoch + 1,
            "best_val_acc": best_val_acc,
        }

if best_state is None:
    raise RuntimeError("Training did not produce a valid model state.")

torch.save(best_state, CHECKPOINT_OUT)

with TRAIN_LOG.open("w", encoding="utf-8") as f:
    json.dump({
        "status": "success",
        "checkpoint": str(CHECKPOINT_OUT),
        "best_val_acc": best_val_acc,
        "num_feedback_rows": len(feedback_df),
        "num_original_rows_used": len(orig_sample),
        "labels": labels,
    }, f, indent=2)

print(f"Saved checkpoint to {CHECKPOINT_OUT}")