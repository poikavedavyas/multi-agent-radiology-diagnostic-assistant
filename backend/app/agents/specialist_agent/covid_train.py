
# backend/app/agents/specialist_agent/covid_train.py

import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from backend.app.agents.specialist_agent.specialist_model import COVIDClassifier
from backend.app.agents.specialist_agent.specialist_config import COVIDConfig


def stratified_split(targets, seed=42):
    """Create reproducible 70/15/15 splits while preserving class proportions."""

    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []
    test_indices = []

    targets = np.array(targets)

    for class_id in np.unique(targets):
        indices = np.where(targets == class_id)[0]
        rng.shuffle(indices)

        n = len(indices)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)

        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:n_train + n_val])
        test_indices.extend(indices[n_train + n_val:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    return train_indices, val_indices, test_indices


def train_covid():
    seed = 42

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cfg = COVIDConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    dataset_dir = "backend/app/datasets/specialist_agent/covid_ct"

    # Training augmentation must happen before normalization.
    train_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    # Validation and testing must not use random augmentation.
    eval_tfm = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    # Load once without transformations to inspect labels and split indices.
    base_dataset = datasets.ImageFolder(dataset_dir)

    print(f"\nDataset: {dataset_dir}")
    print(f"Classes: {base_dataset.classes}")
    print(f"Class mapping: {base_dataset.class_to_idx}")
    print(f"Total images: {len(base_dataset)}")

    if len(base_dataset.classes) != cfg.num_classes:
        raise ValueError("Dataset class count does not match COVIDConfig.")

    if tuple(base_dataset.classes) != cfg.class_names:
        raise ValueError(
            f"Class order mismatch. Dataset: {base_dataset.classes}, "
            f"Config: {cfg.class_names}"
        )

    # Create deterministic, stratified splits.
    train_indices, val_indices, test_indices = stratified_split(
        base_dataset.targets,
        seed=seed
    )

    print(
        f"\nSplit sizes: Train={len(train_indices)}, "
        f"Validation={len(val_indices)}, Test={len(test_indices)}"
    )

    # Create separate dataset objects so validation/test never get augmentation.
    train_dataset = datasets.ImageFolder(
        dataset_dir,
        transform=train_tfm
    )

    eval_dataset = datasets.ImageFolder(
        dataset_dir,
        transform=eval_tfm
    )

    train_set = Subset(train_dataset, train_indices)
    val_set = Subset(eval_dataset, val_indices)
    test_set = Subset(eval_dataset, test_indices)

    # Calculate class weights using the actual ImageFolder class mapping.
    class_counts = np.bincount(
        np.array(base_dataset.targets)[train_indices],
        minlength=cfg.num_classes
    )

    if np.any(class_counts == 0):
        raise ValueError("A class has no training samples.")

    print("\nTraining samples per class:")
    for class_name, class_id in base_dataset.class_to_idx.items():
        print(f"{class_name}: {class_counts[class_id]}")

    total = class_counts.sum()

    class_weights = torch.tensor(
        total / (cfg.num_classes * class_counts),
        dtype=torch.float32
    ).to(device)

    print(f"Class weights: {class_weights.cpu().tolist()}")

    # Build the ResNet18 classifier.
    model = COVIDClassifier(num_classes=cfg.num_classes).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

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

    # num_workers=0 is safer for this macOS environment.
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

    candidate_path = (
        "backend/app/agents/specialist_agent/"
        "covid_classifier_candidate.pth"
    )

    os.makedirs(os.path.dirname(candidate_path), exist_ok=True)

    best_val_acc = -1.0

    print(f"\nTraining COVID for {cfg.epochs} epochs...")
    print(f"Model: ResNet18")
    print(f"Class names: {base_dataset.classes}")

    for epoch in range(cfg.epochs):
        # Training
        model.train()

        total_loss = 0.0
        correct = 0
        total_samples = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            outputs = model(x)
            loss = criterion(outputs, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (outputs.argmax(dim=1) == y).sum().item()
            total_samples += y.size(0)

        train_loss = total_loss / total_samples
        train_acc = correct / total_samples

        scheduler.step()

        # Validation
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
                val_correct += (outputs.argmax(dim=1) == y).sum().item()
                val_total += y.size(0)

        val_acc = val_correct / val_total
        val_loss = val_loss / val_total

        # Save the best candidate checkpoint, not the production checkpoint.
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            torch.save(best_state, candidate_path)

            print(f"Saved best candidate: val_acc={val_acc:.4f}")

        print(f"\nEpoch {epoch + 1}/{cfg.epochs}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    print(f"Candidate checkpoint: {candidate_path}")

    # Reload the best checkpoint before testing.
    best_checkpoint = torch.load(
        candidate_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(best_checkpoint, strict=True)
    model.eval()

    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            outputs = model(x)
            test_correct += (outputs.argmax(dim=1) == y).sum().item()
            test_total += y.size(0)

    test_acc = test_correct / test_total

    print(f"\nBest candidate test accuracy: {test_acc:.4f}")
    print("Existing production checkpoint was not modified.")

    return model


if __name__ == "__main__":
    train_covid()
