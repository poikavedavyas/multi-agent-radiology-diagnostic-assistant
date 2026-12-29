
from backend.app.agents.evaluation_agent.evaluator import RadiologyAuditEvaluator
from backend.app.agents.evaluation_agent.quant_metrics import (
    compute_heatmap_overlap_metrics,
)
import numpy as np
import cv2


def _load_image_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Cannot read original image at {path}")

    return img


def _load_heatmap(path: str, target_shape: tuple) -> np.ndarray:
    """
    Load the raw Grad-CAM heatmap and resize it to match
    the original image dimensions.
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Cannot read heatmap at {path}")

    target_height, target_width = target_shape

    if img.shape != (target_height, target_width):
        img = cv2.resize(
            img,
            (target_width, target_height),
            interpolation=cv2.INTER_LINEAR,
        )

    return img


def evaluation_node(state):
    try:
        diagnostic_report = state.get("diagnostic_report")
        explanation = state.get("explanation") or {}
        image_path = state.get("image_path")

        # Prefer raw Grad-CAM heatmap, not the overlay.
        heatmap_path = (
            explanation.get("heatmap_path")
            or state.get("heatmap_path")
            or explanation.get("overlay_path")
            or state.get("overlay_path")
        )

        selected_model = state.get("specialist_selected_model")

        if not diagnostic_report:
            raise ValueError("Diagnostic report is missing")

        if not image_path:
            raise ValueError("Original image path is missing")

        if not heatmap_path:
            raise ValueError("Heatmap path is missing")

        # ==========================================
        # 1. Load original image and raw heatmap
        # ==========================================

        audit_metrics = {
            "dice": 0.0,
            "iou": 0.0,
            "error": None,
            "heatmap_used": heatmap_path,
        }

        try:
            image = _load_image_gray(image_path)

            heatmap = _load_heatmap(
                heatmap_path,
                image.shape,
            )

            print("\n========== QUANTITATIVE HEATMAP AUDIT ==========")
            print("Original image shape:", image.shape)
            print("Heatmap shape:", heatmap.shape)
            print("Heatmap file used:", heatmap_path)

            # No ground-truth ROI mask currently available.
            roi_mask = None

            # ==========================================
            # 2. Calculate Dice and IoU
            # ==========================================

            metrics = compute_heatmap_overlap_metrics(
                image=image,
                heatmap=heatmap,
                roi_mask=roi_mask,
                heatmap_quantile=0.9,
                lesion_quantile=0.95,
            )

            audit_metrics.update({
                "dice": metrics["dice"],
                "iou": metrics["iou"],
            })

            print("Dice:", metrics["dice"])
            print("IoU:", metrics["iou"])
            print("================================================\n")

        except Exception as e:
            audit_metrics["error"] = str(e)
            print("Quantitative metric calculation failed:", str(e))

        # ==========================================
        # 3. Attach metrics to explanation
        # ==========================================

        explanation_with_metrics = dict(explanation)
        explanation_with_metrics["audit_metrics"] = audit_metrics

        # ==========================================
        # 4. Run senior radiologist LLM evaluator
        # ==========================================

        evaluator = RadiologyAuditEvaluator(
            vision_model="qwen/qwen3.8-27b"
        )

        audit = evaluator.evaluate(
            image_path=image_path,
            heatmap_path=heatmap_path,
            diagnostic_report=diagnostic_report,
            explanation=explanation_with_metrics,
            specialist_selected_model=selected_model,
        )

        # ==========================================
        # 5. Prepare final audit result
        # ==========================================

        specialist_clinical_report = {
            "heatmap_verification": audit.heatmap_verification.model_dump(),
            "clinical_audit": audit.clinical_audit.model_dump(),
            "audit_metrics": audit_metrics,
        }

        state["specialist_clinical_report"] = specialist_clinical_report

        return state

    except Exception as e:
        print("Evaluation node failed:", str(e))
        raise
