from pathlib import Path

import pytest

from backend.app.agents.specialist_agent.specialist_infer import SpecialistAgent
from backend.app.agents.specialist_agent.specialist_config import (
    PneumoniaConfig,
    COVIDConfig,
    StrokeConfig,
    TumorConfig,
)
from backend.app.agents.explainability_agent.explainability_model import ExplainabilityAgent


ROOT = Path("backend/app/datasets/specialist_agent")

TEST_CASES = [
    {
        "name": "Pneumonia",
        "path": ROOT / "pneumonia_xray/test/PNEUMONIA/person147_bacteria_706.jpeg",
        "region": "chest",
        "modality": "x-ray",
        "config": PneumoniaConfig,
        "model_name": "pneumonia",
        "grayscale": True,
    },
    {
        "name": "COVID",
        "path": ROOT / "covid_ct/non-covid/Non-COVID-19_249.png",
        "region": "chest",
        "modality": "ct-scan",
        "config": COVIDConfig,
        "model_name": "covid",
        "grayscale": False,
    },
    {
        "name": "Stroke",
        "path": ROOT / "stroke_ct/training/haemorrhagic/PNG/16585.png",
        "region": "brain",
        "modality": "ct-scan",
        "config": StrokeConfig,
        "model_name": "stroke",
        "grayscale": True,
    },
    {
        "name": "Brain Tumour",
        "path": ROOT / "tumor_mri/test/pituitary/Te-pi_335.jpg",
        "region": "brain",
        "modality": "mri",
        "config": TumorConfig,
        "model_name": "tumor",
        "grayscale": True,
    },
]


@pytest.fixture(scope="module")
def specialist():
    return SpecialistAgent()


@pytest.mark.parametrize("case", TEST_CASES, ids=[c["name"] for c in TEST_CASES])
def test_specialist_prediction_and_gradcam(specialist, case, tmp_path):
    image_path = case["path"]

    if not image_path.is_file():
        pytest.skip(f"Test image unavailable: {image_path}")

    state = specialist.predict(
        image_path=str(image_path),
        region=case["region"],
        modality=case["modality"],
    )

    assert state.image_tensor is not None
    assert state.image_tensor.ndim == 4
    assert state.image_tensor.shape[0] == 1
    assert state.image_tensor.shape[1] == 3

    prediction = getattr(state, f"{case['model_name']}_prediction")

    assert prediction is not None
    assert prediction["label"] in case["config"].class_names
    assert 0 <= prediction["predicted_index"] < len(case["config"].class_names)
    assert prediction["label"] == case["config"].class_names[prediction["predicted_index"]]
    assert 0.0 <= prediction["confidence"] <= 1.0

    model = getattr(specialist, f"{case['model_name']}_model")

    explainer = ExplainabilityAgent(
        model=model,
        class_names=case["config"].class_names,
        device=specialist.device,
        image_size=case["config"].image_size,
        grayscale=case["grayscale"],
    )

    explanation = explainer.explain(
        image_path=str(image_path),
        specialist_result=prediction,
        target_class_idx=prediction["predicted_index"],
    )

    assert explanation["predicted_index"] == prediction["predicted_index"]
    assert explanation["predicted_class"] == prediction["label"]
    assert Path(explanation["heatmap_path"]).is_file()
    assert Path(explanation["overlay_path"]).is_file()
