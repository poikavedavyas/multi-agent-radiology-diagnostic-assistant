
from backend.app.agents.report_agent.report_config import ReportConfig
from backend.app.agents.report_agent.report_writer import (
    _get_active_prediction,
    _brief_description,
)


def report_generation_node(state):
    try:
        cfg = ReportConfig()
        region = state.get("region_label", "unknown region")
        modality = state.get("modality_label", "unknown modality")
        selected_model = state.get("specialist_selected_model", "none")
        prediction = _get_active_prediction(state)

        if prediction is None:
            report = {
                "title": "Diagnostic Report",
                "region": region,
                "modality": modality,
                "label": "unknown",
                "confidence": 0.0,
                "findings": "No active specialist prediction available.",
                "impression": "No reliable specialist prediction is available.",
                "clinical_context": (
                    "The pipeline did not return a valid specialist output."
                ),
                "recommended_follow_up": (
                    "Review the upstream predictions and refer for "
                    "qualified clinical assessment."
                ),
                "disclaimer": cfg.disclaimer,
                "selected_model": selected_model,
                "status": "failed",
            }

        else:
            label = prediction.get("label", "unknown")
            confidence = float(prediction.get("confidence", 0.0))

            if confidence >= 0.75:
                confidence_level = "higher model confidence"
            elif confidence >= 0.50:
                confidence_level = "moderate model confidence"
            else:
                confidence_level = "low model confidence"

            report = {
                "title": "Diagnostic Report",
                "region": region,
                "modality": modality,
                "label": label,
                "confidence": confidence,
                "findings": (
                    f"Modality: {modality}. Anatomical region: {region}. "
                    f"Predicted diagnosis: {label}. "
                    f"Model confidence score: {confidence:.4f}."
                ),
                "impression": (
                    f"AI model prediction: {label}, with {confidence_level} "
                    f"({confidence:.1%}). This is a model estimate, "
                    "not a confirmed clinical diagnosis."
                ),
                "clinical_context": _brief_description(
                    region, modality, label
                ),
                "recommended_follow_up": (
                    "Review by a qualified clinician is recommended. "
                    "Correlate with symptoms, medical history, and "
                    "imaging findings."
                ),
                "disclaimer": cfg.disclaimer,
                "selected_model": selected_model,
                "status": "success",
            }

        return {
            "diagnostic_report": report,
            "report_status": "success",
        }

    except Exception as e:
        return {
            "report_status": "failed",
            "report_error": str(e),
        }
