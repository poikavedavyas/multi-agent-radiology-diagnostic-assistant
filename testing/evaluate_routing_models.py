
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from backend.app.agents.region_agent.region_model import RegionClassifier
from backend.app.agents.modality_agent.modality_model import ModalityClassifier


DEVICE = torch.device("cpu")
BATCH_SIZE = 32

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def evaluate_model(name, model, checkpoint, dataset_path):
    print("\n" + "=" * 60)
    print(f"MODEL: {name}")
    print("=" * 60)

    dataset = datasets.ImageFolder(
        dataset_path,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("Class mapping:", dataset.class_to_idx)
    print("Total images:", len(dataset))

    model.load_state_dict(
        torch.load(checkpoint, map_location=DEVICE)
    )
    model.to(DEVICE)
    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            actual.extend(labels.numpy())
            predicted.extend(predictions.cpu().numpy())

    print("\nAccuracy:", accuracy_score(actual, predicted))

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        target_names=dataset.classes,
        digits=4,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(actual, predicted))


region_model = RegionClassifier(num_classes=2, pretrained=False)

evaluate_model(
    "Region Classifier",
    region_model,
    "backend/app/agents/region_agent/region_classifier_agent.pth",
    "backend/app/datasets/region"
)


modality_model = ModalityClassifier(num_classes=3, pretrained=False)

evaluate_model(
    "Modality Classifier",
    modality_model,
    "backend/app/agents/modality_agent/modality_classifier_agent.pth",
    "backend/app/datasets/modality"
)
