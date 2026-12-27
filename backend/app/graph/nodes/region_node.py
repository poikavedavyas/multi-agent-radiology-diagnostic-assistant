from backend.app.agents.region_agent.region_infer import predict_region
from backend.app.agents.region_agent.region_config import RegionConfig


def region_node(state):
    image_path = state["image_path"]
    result = predict_region(image_path)

    state["region_label"] = result["predicted_class"]
    state["region_confidence"] = result["confidence"]
    state["region_probs"] = result["probabilities"]
    state["region_index"] = result["predicted_index"]

    return state