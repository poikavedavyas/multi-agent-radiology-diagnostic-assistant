from backend.app.agents.modality_agent.modality_infer import predict_modality
from backend.app.agents.modality_agent.modality_config import ModalityConfig


def modality_node(state):
    image_path = state["image_path"]
    cfg = ModalityConfig()

    result = predict_modality(image_path, cfg.model_path)

    state["modality_label"] = result["predicted_class"]
    state["modality_confidence"] = result["confidence"]
    state["modality_probs"] = result["probabilities"]
    state["modality_index"] = result["predicted_index"]

    return state