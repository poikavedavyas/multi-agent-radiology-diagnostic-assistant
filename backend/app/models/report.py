from pydantic import BaseModel, ConfigDict
from typing import Optional

class FinalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    filename: str
    draft_report: dict
    edited_report_text: Optional[str] = None
    final_report_text: Optional[str] = None
    physician_name: Optional[str] = None
    specialty: Optional[str] = None
    approved_for_patient: bool = False