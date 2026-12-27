from backend.app.agents.explainability_agent.explainability_model import ExplainabilityAgent
from backend.app.agents.specialist_agent.specialist_infer import SpecialistAgent
import torch


def explainability_node(state):
    try:
        image_path = state["image_path"]
        selected_model = state["specialist_selected_model"]

        specialist_agent = SpecialistAgent()

        if selected_model == "pneumonia":
            model = specialist_agent.pneumonia_model
            class_names = ["normal", "pneumonia"]
            specialist_result = state["pneumonia_prediction"]

        elif selected_model == "covid":
            model = specialist_agent.covid_model
            class_names = ["normal", "covid"]
            specialist_result = state["covid_prediction"]

        elif selected_model == "stroke":
            model = specialist_agent.stroke_model
            class_names = ["haemorrhagic", "ischaemic", "normal"]
            specialist_result = state["stroke_prediction"]

        elif selected_model == "tumor":
            model = specialist_agent.tumor_model
            class_names = ["glioma", "meningioma", "no_tumor", "pituitary"]
            specialist_result = state["tumor_prediction"]

        else:
            raise ValueError(f"Unknown specialist model: {selected_model}")

        if not specialist_result:
            raise ValueError("Missing specialist prediction for explainability")

        explainer = ExplainabilityAgent(
            model=model,
            class_names=class_names,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )

        explanation = explainer.explain(
            image_path=image_path,
            merged_result={
                "region": {
                    "label": state.get("region_label"),
                    "confidence": state.get("region_confidence", 0.0),
                },
                "modality": {
                    "label": state.get("modality_label"),
                    "confidence": state.get("modality_confidence", 0.0),
                },
            },
            specialist_result=specialist_result,
        )

        return {
            "explanation": explanation,
            "explainability_status": "success",
        }

    except Exception as e:
        return {
            "explainability_status": "failed",
            "explainability_error": str(e),
        }