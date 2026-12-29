
import torch

from backend.app.agents.explainability_agent.explainability_model import ExplainabilityAgent
from backend.app.agents.specialist_agent.specialist_infer import SpecialistAgent
from backend.app.agents.specialist_agent.specialist_config import (
    PneumoniaConfig,
    COVIDConfig,
    StrokeConfig,
    TumorConfig,
)


def explainability_node(state):
    try:
        image_path = state["image_path"]
        selected_model = state["specialist_selected_model"]

        specialist_agent = SpecialistAgent()

        if selected_model == "pneumonia":
            model = specialist_agent.pneumonia_model
            config = PneumoniaConfig
            grayscale = True
            specialist_result = state["pneumonia_prediction"]

        elif selected_model == "covid":
            model = specialist_agent.covid_model
            config = COVIDConfig
            grayscale = False
            specialist_result = state["covid_prediction"]

        elif selected_model == "stroke":
            model = specialist_agent.stroke_model
            config = StrokeConfig
            grayscale = True
            specialist_result = state["stroke_prediction"]

        elif selected_model == "tumor":
            model = specialist_agent.tumor_model
            config = TumorConfig
            grayscale = True
            specialist_result = state["tumor_prediction"]

        else:
            raise ValueError(f"Unknown specialist model: {selected_model}")

        if not specialist_result:
            raise ValueError("Missing specialist prediction for explainability")

        explainer = ExplainabilityAgent(
            model=model,
            class_names=config.class_names,
            device=specialist_agent.device,
            image_size=config.image_size,
            grayscale=grayscale,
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
            target_class_idx=specialist_result["predicted_index"],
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
