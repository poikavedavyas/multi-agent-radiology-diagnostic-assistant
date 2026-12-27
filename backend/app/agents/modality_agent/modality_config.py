from dataclasses import dataclass


@dataclass
class ModalityConfig:
    num_classes: int = 3
    image_size: int = 224
    batch_size: int = 16
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    model_path: str = "backend/app/agents/modality_agent/modality_classifier_agent.pth"
    class_names: tuple = ("ct-scan", "mri", "x-ray")