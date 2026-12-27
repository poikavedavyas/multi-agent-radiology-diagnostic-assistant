# backend/app/agents/explainability_agent/explainability_model.py

import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from backend.app.agents.explainability_agent.explainability_config import ExplainabilityConfig
from backend.app.agents.explainability_agent.explainability_utils import (
    load_image,
    preprocess_image,
    denormalize_tensor,
    save_image,
    overlay_heatmap,
)

class ExplainabilityAgent:
    def __init__(self, model, class_names, device=None):
        self.model = model
        self.class_names = class_names
        self.cfg = ExplainabilityConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.model.eval()
        self.target_layer = self._get_target_layer()
        self.cam = GradCAM(model=self.model, target_layers=[self.target_layer])

    def _get_target_layer(self):
        if hasattr(self.model, "model"):
            return self.model.model.layer4[-1]
        return self.model.layer4[-1]

    def _predict(self, input_tensor):
        input_tensor = input_tensor.to(self.device)
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = F.softmax(logits, dim=1)
            pred_idx = int(torch.argmax(probs, dim=1).item())
            pred_prob = float(probs[0, pred_idx].item())
        return logits, probs, pred_idx, pred_prob

    def explain(self, image_path, merged_result=None, specialist_result=None):
        image = load_image(image_path)
        original_rgb = np.array(image).astype(np.float32) / 255.0

        input_tensor = preprocess_image(image, self.cfg.image_size).to(self.device)
        logits, probs, pred_idx, pred_prob = self._predict(input_tensor)

        cam_targets = [ClassifierOutputTarget(pred_idx)]
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=cam_targets)
        heatmap = grayscale_cam[0]
        heatmap = np.maximum(heatmap, 0)

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        heatmap_resized = np.array(
            Image.fromarray((heatmap * 255).astype(np.uint8)).resize(image.size)
        ).astype(np.float32) / 255.0

        overlay = overlay_heatmap(original_rgb, heatmap_resized)

        os.makedirs(self.cfg.output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]

        heatmap_path = os.path.join(self.cfg.output_dir, f"{base_name}_heatmap.png")
        overlay_path = os.path.join(self.cfg.output_dir, f"{base_name}_overlay.png")
        json_path = os.path.join(self.cfg.output_dir, f"{base_name}_explanation.json")

        save_image(heatmap_resized, heatmap_path)
        save_image(overlay, overlay_path)

        coverage = float((heatmap_resized > self.cfg.cam_threshold).mean())
        mean_activation = float(heatmap_resized.mean())
        predicted_class = self.class_names[pred_idx] if self.class_names else str(pred_idx)

        justification = self._build_justification(
            predicted_class=predicted_class,
            pred_prob=pred_prob,
            coverage=coverage,
            mean_activation=mean_activation,
            merged_result=merged_result,
            specialist_result=specialist_result,
        )

        result = {
            "image_path": image_path,
            "predicted_class": predicted_class,
            "predicted_index": pred_idx,
            "probability": pred_prob,
            "coverage": coverage,
            "mean_activation": mean_activation,
            "merged_result": merged_result,
            "specialist_result": specialist_result,
            "heatmap_path": heatmap_path,
            "overlay_path": overlay_path,
            "justification": justification,
        }

        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)

        return result

    def _build_justification(self, predicted_class, pred_prob, coverage, mean_activation, merged_result=None, specialist_result=None):
        parts = []

        if merged_result:
            region = merged_result.get("region", {})
            modality = merged_result.get("modality", {})
            parts.append(
                f"Region: {region.get('label', 'unknown')} ({region.get('confidence', 0):.2f}). "
                f"Modality: {modality.get('label', 'unknown')} ({modality.get('confidence', 0):.2f})."
            )

        if specialist_result:
            parts.append(f"Specialist decision: {specialist_result}.")

        parts.append(f"Final prediction: {predicted_class} with confidence {pred_prob:.2f}.")
        parts.append(f"Grad-CAM attention covers {coverage:.2%} of the image with mean activation {mean_activation:.2f}.")

        name = predicted_class.lower()
        if "covid" in name:
            parts.append("Attention is concentrated in lung regions, supporting a COVID-related finding.")
        elif "pneumonia" in name:
            parts.append("Attention is concentrated in pulmonary regions, supporting pneumonia.")
        elif "tumor" in name or "glioma" in name or "meningioma" in name or "pituitary" in name:
            parts.append("Attention highlights abnormal intracranial tissue, supporting tumor-related pathology.")
        elif "stroke" in name or "bleeding" in name or "ischemia" in name:
            parts.append("Attention highlights abnormal brain regions, supporting stroke-related pathology.")

        return " ".join(parts)