from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class ReportAgentState:
    diagnostic_report: Optional[Dict[str, Any]] = None
    report_status: str = "pending"
    report_error: Optional[str] = None