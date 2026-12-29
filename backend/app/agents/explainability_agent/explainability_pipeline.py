
from backend.app.agents.explainability_agent.explainability_model import ExplainabilityAgent
from backend.app.agents.region_agent.region_infer import predict_region_with_state
from backend.app.agents.modality_agent.modality_infer import predict_modality_with_state
from backend.app.agents.specialist_agent.specialist_infer import SpecialistAgent
from backend.app.agents.specialist_agent.specialist_config import (
    PneumoniaConfig,
    COVIDConfig,
    StrokeConfig,
    TumorConfig,
)


def run_full_explainability(image_path):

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
        "status": (
            "accepted"
            if region_result["confidence"] >= 0.60
            and modality_result["confidence"] >= 0.60
            else "review"
        ),
    }

    specialist = SpecialistAgent()

    state = specialist.predict(
        image_path=image_path,
        region=region_label,
        modality=modality_label,
    )

    if state.selected_model == "pneumonia":
        model = specialist.pneumonia_model
        config = PneumoniaConfig
        grayscale = True
        specialist_result = state.pneumonia_prediction

    elif state.selected_model == "covid":
        model = specialist.covid_model
        config = COVIDConfig
        grayscale = False
        specialist_result = state.covid_prediction

    elif state.selected_model == "stroke":
        model = specialist.stroke_model
        config = StrokeConfig
        grayscale = True
        specialist_result = state.stroke_prediction

    elif state.selected_model == "tumor":
        model = specialist.tumor_model
        config = TumorConfig
        grayscale = True
        specialist_result = state.tumor_prediction

    else:
        raise ValueError(
            f"No specialist model available for {region_label}_{modality_label}"
        )

    if not specialist_result:
        raise ValueError("Missing specialist prediction")

    explainer = ExplainabilityAgent(
        model=model,
        class_names=config.class_names,
        device=specialist.device,
        image_size=config.image_size,
        grayscale=grayscale,
    )

    explanation = explainer.explain(
        image_path=image_path,
        merged_result=merged_result,
        specialist_result=specialist_result,
        target_class_idx=specialist_result["predicted_index"],
    )

    return {
        "region_result": region_result,
        "modality_result": modality_result,
        "merged_result": merged_result,
        "specialist_result": specialist_result,
        "explanation": explanation,
    }
