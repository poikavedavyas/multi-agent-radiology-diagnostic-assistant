
# backend/app/agents/specialist_agent/stroke_train.py

import os
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from backend.app.agents.specialist_agent.specialist_model import StrokeClassifier
from backend.app.agents.specialist_agent.specialist_config import StrokeConfig


class StrokeDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("L")
            image = self.transform(image)

        return image, label


def train_stroke_ct():

    cfg = StrokeConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # --------------------------------------------------
    # 1. Image transformations
    # --------------------------------------------------

    train_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    val_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    # --------------------------------------------------
    # 2. Load original PNG images only
    # --------------------------------------------------

    train_dir = (
        "backend/app/datasets/specialist_agent/stroke_ct/training"
    )

    class_names = [
        "haemorrhagic",
        "ischemic",
        "normal"
    ]

    print("\nLoading original stroke images...")

    samples = []

    for class_idx, class_name in enumerate(class_names):

        class_dir = os.path.join(
            train_dir,
            class_name,
            "PNG"
        )

        if not os.path.isdir(class_dir):
            raise FileNotFoundError(
                f"Missing class directory: {class_dir}"
            )

        for filename in sorted(os.listdir(class_dir)):

            if filename.lower().endswith(".png"):

                image_path = os.path.join(
                    class_dir,
                    filename
                )

                samples.append((image_path, class_idx))

    if not samples:
        raise ValueError("No stroke training images found.")

    print("Classes:", class_names)
    print("Total original images:", len(samples))

    # --------------------------------------------------
    # 3. Reproducible train-validation split
    # --------------------------------------------------

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(samples),
        generator=generator
    ).tolist()

    n_train = int(0.7 * len(samples))

    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_samples = [
        samples[i] for i in train_indices
    ]

    val_samples = [
        samples[i] for i in val_indices
    ]

    train_set = StrokeDataset(
        train_samples,
        train_tfm
    )

    val_set = StrokeDataset(
        val_samples,
        val_tfm
    )

    print("\nTraining images:", len(train_set))
    print("Validation images:", len(val_set))

    # --------------------------------------------------
    # 4. Calculate class weights
    # --------------------------------------------------

    class_counts = [0] * len(class_names)

    for _, label in train_samples:
        class_counts[label] += 1

    print("\nTraining class distribution:")

    for class_idx, class_name in enumerate(class_names):
        print(
            f"{class_name}: {class_counts[class_idx]}"
        )

    total_train = len(train_samples)

    class_weights = torch.tensor(
        [
            total_train / (len(class_names) * count)
            if count > 0 else 0.0
            for count in class_counts
        ],
        dtype=torch.float32
    ).to(device)

    print("Class weights:", class_weights.cpu().tolist())

    # --------------------------------------------------
    # 5. Initialize model
    # --------------------------------------------------

    model = StrokeClassifier(
        num_classes=cfg.num_classes
    ).to(device)

    for param in model.model.parameters():
        param.requires_grad = True

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=3,
        gamma=0.1
    )

    # --------------------------------------------------
    # 6. DataLoaders
    # --------------------------------------------------

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0
    )

    # --------------------------------------------------
    # 7. Save candidate checkpoint separately
    # --------------------------------------------------

    candidate_path = (
        "backend/app/agents/specialist_agent/"
        "stroke_classifier_candidate.pth"
    )

    best_val_acc = 0.0
    best_state = None

    # --------------------------------------------------
    # 8. Training loop
    # --------------------------------------------------

    print(
        f"\nTraining Stroke CT for {cfg.epochs} epochs..."
    )

    print("Model: ResNet18")
    print("Classes:", class_names)

    for epoch in range(cfg.epochs):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            outputs = model(x)

            loss = criterion(outputs, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == y).sum().item()
            total += y.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        scheduler.step()

        # --------------------------------------------------
        # Validation without augmentation
        # --------------------------------------------------

        model.eval()

        val_correct = 0
        val_total = 0
        val_loss = 0.0

        with torch.no_grad():

            for x, y in val_loader:

                x = x.to(device)
                y = y.to(device)

                outputs = model(x)

                loss = criterion(outputs, y)

                val_loss += loss.item() * x.size(0)

                predictions = outputs.argmax(dim=1)

                val_correct += (
                    predictions == y
                ).sum().item()

                val_total += y.size(0)

        val_loss = val_loss / val_total
        val_acc = val_correct / val_total

        # Save best candidate in memory and on disk.
        if val_acc > best_val_acc:

            best_val_acc = val_acc

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            torch.save(best_state, candidate_path)

            print(
                f"Saved best candidate: val_acc={val_acc:.4f}"
            )

        print(f"\nEpoch {epoch + 1}/{cfg.epochs}")

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_acc:.4f}"
        )

        print(
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_acc:.4f}"
        )

    # --------------------------------------------------
    # 9. Restore best model
    # --------------------------------------------------

    if best_state is None:
        raise RuntimeError(
            "Training did not produce a valid checkpoint."
        )

    model.load_state_dict(best_state)

    print("\nTraining completed.")

    print(f"Best validation accuracy: {best_val_acc:.4f}")

    print(f"Candidate checkpoint saved at: {candidate_path}")

    print(
        "Existing production checkpoint was not modified:",
        cfg.model_path
    )

    return model


if __name__ == "__main__":
    train_stroke_ct()
