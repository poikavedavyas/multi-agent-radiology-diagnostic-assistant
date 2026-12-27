# backend/app/agents/explainability_agent/explainability_config.py

from dataclasses import dataclass

@dataclass
class ExplainabilityConfig:
    image_size: int = 224
    heatmap_alpha: float = 0.45
    cam_threshold: float = 0.50
    output_dir: str = "backend/app/agents/explainability_agent/outputs"
    device: str = "cpu"