from dataclasses import dataclass

@dataclass
class ReportConfig:
    report_template_name: str = "structured_diagnostic_report"
    disclaimer: str = "This report is AI-generated and requires physical review by a qualified clinician."