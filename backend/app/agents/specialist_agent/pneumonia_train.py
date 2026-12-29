
# backend/app/agents/specialist_agent/pneumonia_train.py

import os
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from backend.app.agents.specialist_agent.specialist_model import (
    PneumoniaClassifier
)
from backend.app.agents.specialist_agent.specialist_config import (
    PneumoniaConfig
)


def train_pneumonia():

    # Reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    cfg = PneumoniaConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # Training preprocessing with augmentation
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

    # Validation and testing preprocessing without augmentation
    val_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    # Dataset directories
    train_dir = (
        "backend/app/datasets/specialist_agent/"
        "pneumonia_xray/train"
    )

    val_dir = (
        "backend/app/datasets/specialist_agent/"
        "pneumonia_xray/val"
    )

    test_dir = (
        "backend/app/datasets/specialist_agent/"
        "pneumonia_xray/test"
    )

    # Load datasets
    train_set = datasets.ImageFolder(
        train_dir,
        transform=train_tfm
    )

    val_set = datasets.ImageFolder(
        val_dir,
        transform=val_tfm
    )

    test_set = datasets.ImageFolder(
        test_dir,
        transform=val_tfm
    )

    expected_classes = ["NORMAL", "PNEUMONIA"]

    for name, dataset in [
        ("Training", train_set),
        ("Validation", val_set),
        ("Testing", test_set)
    ]:
        if dataset.classes != expected_classes:
            raise ValueError(
                f"{name} class mapping mismatch: "
                f"{dataset.class_to_idx}"
            )

        if len(dataset) == 0:
            raise ValueError(f"{name} dataset is empty.")

    print("\nDataset sizes:")
    print("Training:", len(train_set))
    print("Validation:", len(val_set))
    print("Testing:", len(test_set))

    print("\nClass mapping:", train_set.class_to_idx)

    # Count training samples without applying random augmentation
    classes = {
        "NORMAL": 0,
        "PNEUMONIA": 0
    }

    for _, label in train_set.samples:
        class_name = train_set.classes[label]
        classes[class_name] += 1

    print("\nTraining class distribution:")
    print(classes)

    # Inverse-frequency class weights
    total = sum(classes.values())

    class_weights = torch.tensor([
        total / (2 * classes["NORMAL"]),
        total / (2 * classes["PNEUMONIA"])
    ], dtype=torch.float32).to(device)

    print(
        "Class weights:",
        class_weights.cpu().tolist()
    )

    # Model
    model = PneumoniaClassifier(
        num_classes=cfg.num_classes
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=3,
        gamma=0.1
    )

    # DataLoaders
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

    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Separate candidate checkpoint
    candidate_path = (
        "backend/app/agents/specialist_agent/"
        "pneumonia_classifier_candidate.pth"
    )

    best_val_acc = -1.0
    best_state = None

    print(
        f"\nTraining Pneumonia for {cfg.epochs} epochs..."
    )

    for epoch in range(cfg.epochs):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        # Training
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

        # Validation
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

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

        val_loss /= val_total
        val_acc = val_correct / val_total

        # Save best validation checkpoint
        if val_acc > best_val_acc:

            best_val_acc = val_acc

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            torch.save(best_state, candidate_path)

            print(
                f"Saved best candidate: "
                f"val_acc={val_acc:.4f}"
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

    if best_state is None:
        raise RuntimeError(
            "Training did not produce a valid checkpoint."
        )

    # Reload best checkpoint
    checkpoint = torch.load(
        candidate_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Candidate saved at: {candidate_path}")

    print(
        "Existing production checkpoint preserved:",
        cfg.model_path
    )

    # Evaluate best candidate on test dataset
    print("\nTesting best validation checkpoint...")

    model.eval()

    test_correct = 0
    test_total = 0

    with torch.no_grad():

        for x, y in test_loader:

            x = x.to(device)
            y = y.to(device)

            outputs = model(x)

            predictions = outputs.argmax(dim=1)

            test_correct += (
                predictions == y
            ).sum().item()

            test_total += y.size(0)

    test_acc = test_correct / test_total

    print(f"Test Accuracy: {test_acc:.4f}")

    return model


if __name__ == "__main__":
    train_pneumonia()
