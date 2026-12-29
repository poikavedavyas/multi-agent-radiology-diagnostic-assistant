
import os
import json
import torch
import numpy as np
from PIL import Image

from pytorch_grad_cam import GradCAM, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from backend.app.agents.explainability_agent.explainability_config import ExplainabilityConfig
from backend.app.agents.explainability_agent.explainability_utils import (
    load_image,
    preprocess_image,
    save_image,
    overlay_heatmap,
)


class ExplainabilityAgent:
    def __init__(
        self,
        model,
        class_names,
        device=None,
        image_size=224,
        grayscale=False,
    ):
        self.model = model
        self.class_names = class_names
        self.cfg = ExplainabilityConfig()
        self.cfg.image_size = image_size
        self.grayscale = grayscale

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model.eval()

        target_layer = self._get_target_layer()

        # Existing Grad-CAM
        self.cam = GradCAM(
            model=self.model,
            target_layers=[target_layer],
        )

        # New Score-CAM
        self.score_cam = ScoreCAM(
            model=self.model,
            target_layers=[target_layer],
        )

    def _get_target_layer(self):
        if hasattr(self.model, "model"):
            return self.model.model.layer4[-1]

        if hasattr(self.model, "backbone"):
            return self.model.backbone.layer4[-1]

        return self.model.layer4[-1]

    def _predict(self, input_tensor):
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)

            pred_idx = int(torch.argmax(probs, dim=1).item())
            pred_prob = float(probs[0, pred_idx].item())

        return logits, probs, pred_idx, pred_prob

    def _normalise_heatmap(self, heatmap):
        heatmap = np.maximum(heatmap, 0)

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap

    def _resize_heatmap(self, heatmap, image_size):
        heatmap = self._normalise_heatmap(heatmap)

        resized = np.array(
            Image.fromarray(
                (heatmap * 255).astype(np.uint8)
            ).resize(image_size)
        ).astype(np.float32) / 255.0

        return resized

    def explain(
        self,
        image_path,
        merged_result=None,
        specialist_result=None,
        target_class_idx=None,
    ):
        image = load_image(image_path)
        original_rgb = np.array(image.convert("RGB")).astype(
            np.float32
        ) / 255.0

        if self.grayscale:
            image = image.convert("L").convert("RGB")
        else:
            image = image.convert("RGB")

        input_tensor = preprocess_image(
            image,
            self.cfg.image_size,
        ).to(self.device)

        logits, probs, pred_idx, pred_prob = self._predict(
            input_tensor
        )

        if target_class_idx is None:
            target_class_idx = pred_idx

        if not 0 <= target_class_idx < len(self.class_names):
            raise ValueError(
                f"Invalid target class index: {target_class_idx}"
            )

        target_probability = float(
            probs[0, target_class_idx].item()
        )

        target_class = self.class_names[target_class_idx]

        cam_targets = [
            ClassifierOutputTarget(target_class_idx)
        ]

        # -------------------------------
        # 1. Generate Grad-CAM
        # -------------------------------
        gradcam_result = self.cam(
            input_tensor=input_tensor,
            targets=cam_targets,
        )

        gradcam_heatmap = self._resize_heatmap(
            gradcam_result[0],
            image.size,
        )

        gradcam_overlay = overlay_heatmap(
            original_rgb,
            gradcam_heatmap,
        )

        # -------------------------------
        # 2. Generate Score-CAM
        # -------------------------------
        scorecam_result = self.score_cam(
            input_tensor=input_tensor,
            targets=cam_targets,
        )

        scorecam_heatmap = self._resize_heatmap(
            scorecam_result[0],
            image.size,
        )

        scorecam_overlay = overlay_heatmap(
            original_rgb,
            scorecam_heatmap,
        )

        # -------------------------------
        # 3. Save outputs
        # -------------------------------
        os.makedirs(self.cfg.output_dir, exist_ok=True)

        base_name = os.path.splitext(
            os.path.basename(image_path)
        )[0]

        output_dir = self.cfg.output_dir

        heatmap_path = os.path.join(
            output_dir,
            f"{base_name}_heatmap.png",
        )

        overlay_path = os.path.join(
            output_dir,
            f"{base_name}_overlay.png",
        )

        scorecam_heatmap_path = os.path.join(
            output_dir,
            f"{base_name}_scorecam_heatmap.png",
        )

        scorecam_overlay_path = os.path.join(
            output_dir,
            f"{base_name}_scorecam_overlay.png",
        )

        json_path = os.path.join(
            output_dir,
            f"{base_name}_explanation.json",
        )

        # Preserve existing Grad-CAM filenames
        save_image(gradcam_heatmap, heatmap_path)
        save_image(gradcam_overlay, overlay_path)

        # Save new Score-CAM files
        save_image(scorecam_heatmap, scorecam_heatmap_path)
        save_image(scorecam_overlay, scorecam_overlay_path)

        # -------------------------------
        # 4. Calculate exploratory metrics
        # -------------------------------
        gradcam_coverage = float(
            (gradcam_heatmap > self.cfg.cam_threshold).mean()
        )

        gradcam_mean = float(gradcam_heatmap.mean())

        scorecam_coverage = float(
            (scorecam_heatmap > self.cfg.cam_threshold).mean()
        )

        scorecam_mean = float(scorecam_heatmap.mean())

        justification = self._build_justification(
            predicted_class=target_class,
            pred_prob=target_probability,
            coverage=gradcam_coverage,
            mean_activation=gradcam_mean,
            merged_result=merged_result,
            specialist_result=specialist_result,
        )

        # -------------------------------
        # 5. Return explanation metadata
        # -------------------------------
        result = {
            "image_path": image_path,
            "predicted_class": target_class,
            "predicted_index": target_class_idx,
            "probability": target_probability,

            "coverage": gradcam_coverage,
            "mean_activation": gradcam_mean,

            "scorecam_coverage": scorecam_coverage,
            "scorecam_mean_activation": scorecam_mean,

            "merged_result": merged_result,
            "specialist_result": specialist_result,

            "heatmap_path": heatmap_path,
            "overlay_path": overlay_path,

            "scorecam_heatmap_path": scorecam_heatmap_path,
            "scorecam_overlay_path": scorecam_overlay_path,

            "justification": justification,
        }

        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)

        return result

    def _build_justification(
        self,
        predicted_class,
        pred_prob,
        coverage,
        mean_activation,
        merged_result=None,
        specialist_result=None,
    ):
        parts = []

        if merged_result:
            region = merged_result.get("region", {})
            modality = merged_result.get("modality", {})

            parts.append(
                f"Region: {region.get('label', 'unknown')} "
                f"({region.get('confidence', 0):.2f}). "
                f"Modality: {modality.get('label', 'unknown')} "
                f"({modality.get('confidence', 0):.2f})."
            )

        if specialist_result:
            parts.append(
                f"Specialist decision: {predicted_class}."
            )

        if pred_prob is not None:
            parts.append(
                f"Prediction confidence: {pred_prob:.2f}."
            )

        parts.append(
            f"Grad-CAM activation covers {coverage:.2%} "
            f"of the image, with mean activation "
            f"{mean_activation:.2f}."
        )

        parts.append(
            "Grad-CAM and Score-CAM are visual explanation "
            "methods. Their heatmaps do not establish clinical "
            "lesion localization or diagnostic validity."
        )

        return " ".join(parts)
