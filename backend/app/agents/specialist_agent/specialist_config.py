# backend/app/agents/specialist_agent/specialist_config.py

from dataclasses import dataclass

import torch

@dataclass
class PneumoniaConfig:
    num_classes: int = 2
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    model_path: str = "backend/app/agents/specialist_agent/pneumonia_classifier.pth"
    class_names: tuple = ("NORMAL", "PNEUMONIA")

@dataclass
class COVIDConfig:
    num_classes: int = 2
    image_size: int = 224  # ResNet18 default (224x224)
    batch_size: int = 32
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    model_path: str = "backend/app/agents/specialist_agent/covid_classifier.pth"
    class_names: tuple = ("covid", "non-covid")

@dataclass
class StrokeConfig:
    num_classes: int = 3
    image_size: int = 256
    batch_size: int = 32
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    model_path: str = "backend/app/agents/specialist_agent/stroke_classifier.pth"
    class_names: tuple = ("haemorrhagic", "ischemic", "normal")

@dataclass
class TumorConfig:
    num_classes: int = 4
    image_size: int = 256
    batch_size: int = 32
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    model_path: str = "backend/app/agents/specialist_agent/tumor_classifier.pth"
    class_names: tuple = ("glioma", "meningioma", "no_tumor", "pituitary")

@dataclass
class SpecialistAgentState:
    def __init__(self):
        self.pneumonia_prediction: dict = None
        self.covid_prediction: dict = None
        self.stroke_prediction: dict = None
        self.tumor_prediction: dict = None
        self.image_tensor: torch.Tensor = None
        self.region: str = None
        self.modality: str = None
        self.selected_model: str = None