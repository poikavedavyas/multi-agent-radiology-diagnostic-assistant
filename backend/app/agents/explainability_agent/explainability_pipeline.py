# backend/app/agents/explainability_agent/explainability_pipeline.py

import torch

from backend.app.agents.explainability_agent.explainability_model import ExplainabilityAgent
from backend.app.agents.region_agent.region_infer import predict_region_with_state
from backend.app.agents.modality_agent.modality_infer import predict_modality_with_state
from backend.app.agents.specialist_agent.specialist_infer import SpecialistAgent
from backend.app.agents.specialist_agent.specialist_config import (
    PneumoniaConfig, COVIDConfig, StrokeConfig, TumorConfig
)

def run_full_explainability(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    region_result = predict_region_with_state(image_path)
    modality_result = predict_modality_with_state(image_path)

    region_label = region_result["predicted_class"]
    modality_label = modality_result["predicted_class"]

    merged_result = {
        "region": {
            "label": region_label,
            "confidence": region_result["confidence"],
        },
        "modality": {
            "label": modality_label,
            "confidence": modality_result["confidence"],
        },
        "final_label": f"{region_label}_{modality_label}",
        "status": "accepted" if region_result["confidence"] >= 0.60 and modality_result["confidence"] >= 0.60 else "review",
    }

    specialist = SpecialistAgent()
    state = specialist.predict(
        image_tensor=region_result["agent_state"].image_tensor.to(device),
        region=region_label,
        modality=modality_label,
    )

    if region_label == "chest" and modality_label == "xray":
        if state.pneumonia_prediction:
            specialist_result = state.pneumonia_prediction["label"]
            model = specialist.pneumonia_model
            class_names = PneumoniaConfig.class_names

    elif region_label == "chest" and modality_label == "ct":
        if state.covid_prediction:
            specialist_result = state.covid_prediction["label"]
            model = specialist.covid_model
            class_names = COVIDConfig.class_names

    elif region_label == "brain" and modality_label == "ct":
        if state.stroke_prediction:
            specialist_result = state.stroke_prediction["label"]
            model = specialist.stroke_model
            class_names = StrokeConfig.class_names

    elif region_label == "brain" and modality_label == "mri":
        if state.tumor_prediction:
            specialist_result = state.tumor_prediction["label"]
            model = specialist.tumor_model
            class_names = TumorConfig.class_names

    else:
        raise ValueError(f"No specialist model available for {region_label}_{modality_label}")

    explainer = ExplainabilityAgent(
        model=model,
        class_names=class_names,
        device=device,
    )

    explanation = explainer.explain(
        image_path=image_path,
        merged_result=merged_result,
        specialist_result=specialist_result,
    )

    return {
        "region_result": region_result,
        "modality_result": modality_result,
        "merged_result": merged_result,
        "specialist_result": specialist_result,
        "explanation": explanation,
    }