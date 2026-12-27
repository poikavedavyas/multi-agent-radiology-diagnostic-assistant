import torch

from backend.app.agents.modality_agent.modality_config import ModalityConfig
from backend.app.services.confidence import get_confidence
from backend.app.agents.modality_agent.modality_model import ModalityClassifier
from backend.app.services.preprocess import preprocess_image_for_model, AgentState, store_in_agent_state


def load_modality_model(model_path, device="cpu"):
    model = ModalityClassifier(num_classes=3, pretrained=False)
    
    # FIX: Add weights_only=False
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.to(device)
    model.eval()
    return model


def predict_modality(image_path, model_path=None):
    cfg = ModalityConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # FIX: Use new preprocessing function instead of manual transforms
    x = preprocess_image_for_model(image_path).to(device)


    model = load_modality_model(model_path or cfg.model_path, device)
    with torch.no_grad():
        logits = model(x)


    pred_idx, confidence, probs = get_confidence(logits)
    return {
        "predicted_class": cfg.class_names[pred_idx],
        "predicted_index": pred_idx,
        "confidence": confidence,
        "probabilities": probs,
    }


def predict_modality_with_state(image_path, model_path=None):
    """Predict modality and store in agent state"""
    cfg = ModalityConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    state = AgentState()
    state = store_in_agent_state(image_path, state)
    
    x = state.image_tensor.to(device)
    
    model = load_modality_model(model_path or cfg.model_path, device)
    with torch.no_grad():
        logits = model(x)
    
    pred_idx, confidence, probs = get_confidence(logits)
    
    return {
        "predicted_class": cfg.class_names[pred_idx],
        "predicted_index": pred_idx,
        "confidence": confidence,
        "probabilities": probs,
        "agent_state": state,
    }