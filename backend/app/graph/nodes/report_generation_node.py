from backend.app.agents.report_agent.report_config import ReportConfig
from backend.app.agents.report_agent.report_writer import _get_active_prediction, _brief_description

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
                "impression": "Unable to generate diagnostic impression.",
                "clinical_context": "The pipeline did not return a valid specialist output.",
                "recommended_follow_up": "Review upstream prediction stages.",
                "disclaimer": cfg.disclaimer,
                "selected_model": selected_model,
                "status": "failed",
            }
        else:
            label = prediction.get("label", "unknown")
            confidence = prediction.get("confidence", 0.0)

            report = {
                "title": "Diagnostic Report",
                "region": region,
                "modality": modality,
                "label": label,
                "confidence": confidence,
                "findings": (
                    f"Modality: {modality}. Anatomical region: {region}. "
                    f"Predicted diagnosis: {label}. "
                    f"Confidence score: {confidence:.4f}."
                ),
                "impression": f"AI-assisted diagnosis suggests {label} with high confidence.",
                "clinical_context": _brief_description(region, modality, label),
                "recommended_follow_up": (
                    "Recommend physical review by a qualified clinician. "
                    "Correlate with symptoms, history, and imaging findings."
                ),
                "disclaimer": cfg.disclaimer,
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