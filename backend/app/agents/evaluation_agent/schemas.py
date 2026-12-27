from pydantic import BaseModel, Field, ConfigDict
from typing import List, Literal


class HeatmapVerificationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    coverage_score: float = Field(..., ge=0.0, le=10.0, description="How much of the heatmap covers the suspected lesion area.")
    overlap_score: float = Field(..., ge=0.0, le=10.0, description="How well the heatmap overlaps the lesion mask (IoU/Dice-like).")
    feature_relevance_score: float = Field(..., ge=0.0, le=10.0, description="How relevant the highlighted features are for the diagnosis.")
    anatomical_alignment_score: float = Field(..., ge=0.0, le=10.0, description="How well the heatmap aligns with the expected anatomical region.")
    supports_diagnosis: bool = Field(..., description="Whether the heatmap activation pattern supports the AI diagnosis.")
    notes: str = Field(..., description="Short clinical notes on the heatmap analysis.")

class AuditStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_name: str
    rating: str
    notes: str


class ClinicalAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audit_steps: List[AuditStep]
    trustworthiness_score: float = Field(..., ge=0.0, le=10.0)
    verdict: Literal["TRUST", "REVIEW", "REJECT"]
    senior_radiologist_recommendation: str
    summary: str


class RadiologyAuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    heatmap_verification: HeatmapVerificationMetrics
    clinical_audit: ClinicalAuditReport