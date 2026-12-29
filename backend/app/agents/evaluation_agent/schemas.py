
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Literal


class HeatmapVerificationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    coverage_score: float = Field(
        ..., ge=0.0, le=10.0,
        description="Estimated heatmap coverage based on supplied visual and textual context."
    )
    overlap_score: float = Field(
        ..., ge=0.0, le=10.0,
        description="Exploratory overlap assessment. Dice/IoU use intensity-based proxy masks, not ground-truth lesion annotations."
    )
    feature_relevance_score: float = Field(
        ..., ge=0.0, le=10.0,
        description="Estimated relevance of highlighted features based on supplied context."
    )
    anatomical_alignment_score: float = Field(
        ..., ge=0.0, le=10.0,
        description="Estimated anatomical alignment based on supplied context."
    )
    supports_diagnosis: bool = Field(
        ...,
        description="Whether the available textual evidence supports the AI diagnosis."
    )
    notes: str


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
    clinical_review_recommendation: str
    summary: str


class RadiologyAuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    heatmap_verification: HeatmapVerificationMetrics
    clinical_audit: ClinicalAuditReport
