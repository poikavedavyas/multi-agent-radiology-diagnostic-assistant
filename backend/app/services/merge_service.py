from typing import Any, Dict, List, Tuple

import os
import uuid
import torch
from fastapi import UploadFile

from backend.app.services.preprocess import load_preprocess_image
from backend.app.agents.region_agent.region_model import RegionClassifier
from backend.app.agents.modality_agent.modality_model import ModalityClassifier
from backend.app.agents.merged_analysis.merge_analysis import merge_predictions, create_explanation

from backend.app.agents.region_agent.region_config import RegionConfig
from backend.app.agents.modality_agent.modality_config import ModalityConfig

region_cfg = RegionConfig()
modality_cfg = ModalityConfig()


REGION_MODEL_PATH = "backend/app/agents/region_agent/region_classifier_agent.pth"
MODALITY_MODEL_PATH = "backend/app/agents/modality_agent/modality_classifier_agent.pth"

REGION_CLASSES = region_cfg.class_names  
MODALITY_CLASSES = modality_cfg.class_names


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint.get("model_state", checkpoint))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_models():
    device = get_device()
    region_model = load_checkpoint(RegionClassifier(), REGION_MODEL_PATH, device)
    modality_model = load_checkpoint(ModalityClassifier(), MODALITY_MODEL_PATH, device)
    return region_model, modality_model, device


def predict_with_confidence(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    class_names: List[str],
    device: torch.device,
) -> Tuple[str, float, List[float]]:
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(probs, dim=1)

    idx = pred_idx.item()
    return class_names[idx], confidence.item(), probs.squeeze(0).tolist()


async def save_upload_temp(file: UploadFile) -> str:
    upload_dir = "backend/app/datasets/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    temp_path = os.path.join(upload_dir, f"{uuid.uuid4()}_{file.filename}")
    content = await file.read()
    with open(temp_path, "wb") as f:
        f.write(content)
    return temp_path


def run_merge_from_path(image_path: str) -> Dict[str, Any]:
    region_model, modality_model, device = load_models()
    image_tensor = load_preprocess_image(image_path).to(device)

    region_label, region_conf, region_probs = predict_with_confidence(
        region_model, image_tensor, REGION_CLASSES, device
    )
    modality_label, modality_conf, modality_probs = predict_with_confidence(
        modality_model, image_tensor, MODALITY_CLASSES, device
    )

    result = merge_predictions(region_label, region_conf, modality_label, modality_conf)
    result["region"]["probabilities"] = region_probs
    result["modality"]["probabilities"] = modality_probs
    result["explanation"] = create_explanation(result)
    return result