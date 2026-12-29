
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Optional, Literal


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    physician_name: str = Field(min_length=1)
    specialty: str = Field(min_length=1)
    case_id: str = Field(min_length=1)

    report_quality: Literal["Excellent", "Good", "Fair", "Poor"]
    diagnosis_accuracy: Literal["Correct", "Partially Correct", "Incorrect"]
    explanation_quality: Literal["Excellent", "Good", "Fair", "Poor"]

    overall_rating: int = Field(ge=1, le=5)

    notes: Optional[str] = ""
    corrected_diagnosis: Optional[str] = None
    corrected_report_text: Optional[str] = None

    filename: Optional[str] = ""
    image_path: Optional[str] = ""
    original_prediction: Optional[str] = ""

    # Optional for backward compatibility with older feedback records.
    specialist_model: Optional[str] = None

    region: Optional[str] = ""
    modality: Optional[str] = ""

    @field_validator("physician_name", "specialty", "case_id")
    @classmethod
    def validate_required_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be empty")
        return value

    @field_validator("specialist_model")
    @classmethod
    def validate_specialist_model(cls, value):
        if value is None or not value.strip():
            return None

        value = value.strip().lower()

        allowed_models = {"pneumonia", "covid", "stroke", "tumor"}

        if value not in allowed_models:
            raise ValueError(
                f"Invalid specialist_model. Allowed values: {sorted(allowed_models)}"
            )

        return value
