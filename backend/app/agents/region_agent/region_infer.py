import torch
from PIL import Image


# Import from new preprocessing module
from backend.app.services.preprocess import (
    preprocess_image_for_model,
    get_image_metadata,
    AgentState,
    store_in_agent_state
)


from backend.app.agents.region_agent.region_config import RegionConfig
from backend.app.agents.region_agent.region_model import RegionClassifier



def load_region_model(model_path, device):
    model = RegionClassifier(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.to(device)
    model.eval()
    return model



@torch.no_grad()
def predict_region(image_path):
    cfg = RegionConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # Use new preprocessing function (instead of manual transforms)
    x = preprocess_image_for_model(image_path).to(device)


    model = load_region_model(cfg.model_path, device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)


    return {
        "predicted_class": cfg.class_names[pred.item()],
        "predicted_index": pred.item(),
        "confidence": confidence.item(),
        "probabilities": probs.squeeze(0).tolist(),
    }



# Example: Use with LangGraph agent state
def predict_region_with_state(image_path):
    """Predict region and store in agent state"""
    cfg = RegionConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create agent state and store preprocessed image
    state = AgentState()
    state = store_in_agent_state(image_path, state)
    
    # Get preprocessed tensor from state
    x = state.image_tensor.to(device)
    
    # Load model and predict
    model = load_region_model(cfg.model_path, device)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)
    
    return {
        "predicted_class": cfg.class_names[pred.item()],
        "predicted_index": pred.item(),
        "confidence": confidence.item(),
        "probabilities": probs.squeeze(0).tolist(),
        "agent_state": state,  # Return state with image tensor
    }