from backend.app.agents.evaluation_agent.evaluator import RadiologyAuditEvaluator
from backend.app.agents.evaluation_agent.quant_metrics import compute_heatmap_overlap_metrics
import numpy as np
import cv2


def _load_image_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image at {path}")
    return img


def _load_heatmap(path: str) -> np.ndarray:
    # Assume heatmap saved as RGB; convert to gray
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read heatmap at {path}")
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def evaluation_node(state):
    try:
        diagnostic_report = state.get("diagnostic_report")
        explanation = state.get("explanation") or {}
        image_path = state.get("image_path")
        heatmap_path = (
            explanation.get("overlay_path")
            or explanation.get("heatmap_path")
            or state.get("overlay_path")
            or state.get("heatmap_path")
        )
        selected_model = state.get("specialist_selected_model")

        if not diagnostic_report:
            return {
                "evaluation_status": "failed",
                "evaluation_error": "Missing diagnostic_report in state",
            }

        if not explanation:
            return {
                "evaluation_status": "failed",
                "evaluation_error": "Missing explanation in state",
            }

        # === Compute quantitative overlap metrics ===
        audit_metrics = {"dice": 0.0, "iou": 0.0, "error": None}
        try:
            image = _load_image_gray(image_path)
            heatmap = _load_heatmap(heatmap_path)

            # Optional: if you have an ROI mask (brain/lung), load it here
            # roi_mask = _load_roi_mask(...)  # shape (H, W), binary 0/1
            roi_mask = None

            metrics = compute_heatmap_overlap_metrics(
                image=image,
                heatmap=heatmap,
                roi_mask=roi_mask,
                heatmap_quantile=0.9,      # top 10% activation
                lesion_quantile=0.95,      # top 5% intensity as lesion proxy
            )

            audit_metrics = {
                "dice": metrics["dice"],
                "iou": metrics["iou"],
            }

        except Exception as e:
            # If metrics fail, we still continue; LLM will do text-only audit
            audit_metrics = {"dice": 0.0, "iou": 0.0, "error": str(e)}

        # Attach metrics to explanation so evaluator can see them
        explanation_with_metrics = dict(explanation)
        explanation_with_metrics["audit_metrics"] = audit_metrics

        # === Run evaluator with metrics in explanation ===
        evaluator = RadiologyAuditEvaluator()
        audit = evaluator.evaluate(
            image_path=image_path,
            heatmap_path=heatmap_path,
            diagnostic_report=diagnostic_report,
            explanation=explanation_with_metrics,
            specialist_selected_model=selected_model,
        )

        specialist_clinical_report = {
            "heatmap_verification": audit.heatmap_verification.model_dump(),
            "clinical_audit": audit.clinical_audit.model_dump(),
        }

        return {
            "specialist_clinical_report": specialist_clinical_report,
            "final_evaluation": {
                "report": diagnostic_report,
                "explanation": explanation_with_metrics,
                "audit": specialist_clinical_report,
                "status": "merged",
            },
            "evaluation_status": "success",
        }

    except Exception as e:
        return {
            "evaluation_status": "failed",
            "evaluation_error": str(e),
        }