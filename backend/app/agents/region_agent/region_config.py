from dataclasses import dataclass   


@dataclass
class RegionConfig:
    num_classes: int = 2
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    model_path: str = "backend/app/agents/region_agent/region_classifier_agent.pth"
    class_names: tuple = ("brain", "chest")  # or List[str]