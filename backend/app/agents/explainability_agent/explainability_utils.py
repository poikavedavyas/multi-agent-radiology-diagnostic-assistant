# backend/app/agents/explainability_agent/explainability_utils.py

import os
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from pytorch_grad_cam.utils.image import show_cam_on_image

def load_image(image_path):
    return Image.open(image_path).convert("RGB")

def preprocess_image(image, image_size=224):
    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return tfm(image).unsqueeze(0)

def denormalize_tensor(tensor):
    img = tensor.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)
    return img

def save_image(arr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if arr.dtype != np.uint8:
        arr = (arr * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)

def overlay_heatmap(rgb_img, heatmap):
    return show_cam_on_image(rgb_img.astype(np.float32), heatmap, use_rgb=True)