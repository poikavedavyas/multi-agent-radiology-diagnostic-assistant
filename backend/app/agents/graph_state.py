
from typing import Any, TypedDict
import torch


class AppState(TypedDict, total=False):
    filename: str
    image_path: str
    image_info: dict[str, Any]
    image_tensor: torch.Tensor

    region: str
    region_label: str
    region_index: int
    region_confidence: float

    modality: str
    modality_label: str
    modality_index: int
    modality_confidence: float

    specialist_selected_model: str

    pneumonia_prediction: dict[str, Any]
    covid_prediction: dict[str, Any]
    stroke_prediction: dict[str, Any]
    tumor_prediction: dict[str, Any]

    diagnostic_report: dict[str, Any]
    explanation: dict[str, Any]

    final_evaluation: dict[str, Any]
    specialist_clinical_report: dict[str, Any]

    report_status: str
    report_error: str
    explainability_status: str
    explainability_error: str
    evaluation_status: str
    evaluation_error: str
