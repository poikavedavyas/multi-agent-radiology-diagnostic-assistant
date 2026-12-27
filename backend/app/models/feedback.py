from pydantic import BaseModel, ConfigDict
from typing import Optional

class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    physician_name: str
    specialty: str
    case_id: str
    report_quality: str
    diagnosis_accuracy: str
    explanation_quality: str
    overall_rating: int
    notes: Optional[str] = ""
    corrected_diagnosis: Optional[str] = None
    corrected_report_text: Optional[str] = None
    filename: Optional[str] = ""
    image_path: Optional[str] = ""
    original_prediction: Optional[str] = ""
    region: Optional[str] = ""
    modality: Optional[str] = ""