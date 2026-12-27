from backend.app.graph.state import GraphState
from backend.app.services.preprocess import load_preprocess_image, get_image_info

def preprocess_node(state: GraphState) -> dict:
    file_path = state["file_path"]
    tensor = load_preprocess_image(file_path)
    info = get_image_info(file_path)
    return {
        "image_info": info,
        "image_tensor": tensor,
    }