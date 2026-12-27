from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
from typing import Dict, Any


# ImageNet normalization parameters (standard for ResNet18 and Swin Transformer)
IMAGENET_MEAN = [0.485, 0.456, 0.406]  # RGB channels
IMAGENET_STD = [0.229, 0.224, 0.225]   # RGB channels


# Preprocessing pipeline compatible with both ResNet18 and Swin Transformer
preprocess = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def preprocess_image_for_model(image_path: str) -> torch.Tensor:
    """
    Preprocess PIL image for ResNet18 and Swin Transformer inference.
    
    Steps:
    1. Load PIL image from path
    2. Convert to RGB space (ensures 3-channel compatibility)
    3. Resize to 224x224 using bilinear interpolation (ResNet18 & Swin standard)
    4. Convert PIL to PyTorch tensor (H,W,C → C,H,W, 0-255 → 0.0-1.0)
    5. Normalize using ImageNet mean and std deviation
    6. Add batch dimension for model inference
    
    Args:
        image_path: Path to image file (jpg, png, jpeg, etc.)
        
    Returns:
        torch.Tensor: Preprocessed image tensor of shape (1, 3, 224, 224)
    """
    # Step 1: Load PIL image
    image = Image.open(image_path)
    
    # Step 2: Convert to RGB space (handles grayscale, RGBA, etc.)
    image = image.convert("RGB")
    
    # Step 3-5: Resize, convert to tensor, normalize
    tensor = preprocess(image)
    
    # Step 6: Add batch dimension (C,H,W → 1,C,H,W)
    batch_tensor = tensor.unsqueeze(0)
    
    return batch_tensor


def get_image_metadata(image_path: str) -> Dict[str, Any]:
    """
    Get metadata about the input image.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Dict with image metadata (path, mode, size, format)
    """
    image = Image.open(image_path).convert("RGB")
    
    return {
        "path": str(Path(image_path)),
        "mode": image.mode,
        "size": image.size,
        "format": image.format,
    }


class AgentState:
    """
    LangGraph agent state for storing preprocessed image and metadata.
    
    Attributes:
        image_tensor: Preprocessed image tensor (1, 3, 224, 224)
        image_metadata: Dictionary with image metadata
        original_path: Original image path
    """
    def __init__(self):
        self.image_tensor: torch.Tensor = None
        self.image_metadata: Dict[str, Any] = None
        self.original_path: str = None


def store_in_agent_state(image_path: str, state: AgentState) -> AgentState:
    """
    Preprocess image and store in LangGraph agent state for downstream processing.
    
    Args:
        image_path: Path to input image
        state: LangGraph agent state
        
    Returns:
        Updated AgentState with preprocessed image and metadata
    """
    # Preprocess image
    image_tensor = preprocess_image_for_model(image_path)
    
    # Get metadata
    image_metadata = get_image_metadata(image_path)
    
    # Store in state
    state.image_tensor = image_tensor
    state.image_metadata = image_metadata
    state.original_path = image_path
    
    return state
load_preprocess_image = preprocess_image_for_model
get_image_info = get_image_metadata