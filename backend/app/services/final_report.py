def build_final_report_text(draft_report: dict, edited_text: str | None = None) -> str:
    if edited_text and edited_text.strip():
        return edited_text.strip()

    title = draft_report.get("title", "Radiology Report")
    region = draft_report.get("region", "N/A")
    modality = draft_report.get("modality", "N/A")
    label = draft_report.get("label", "N/A")
    confidence = draft_report.get("confidence", "N/A")
    findings = draft_report.get("findings", "N/A")
    impression = draft_report.get("impression", "N/A")
    clinical_context = draft_report.get("clinical_context", "N/A")
    follow_up = draft_report.get("recommended_follow_up", "N/A")
    disclaimer = draft_report.get("disclaimer", "N/A")

    return f"""# {title}

**Modality:** {modality}  
**Anatomical Region:** {region}  
**Predicted Diagnosis:** {label}  
**Confidence:** {confidence}

## Findings
{findings}

## Impression
{impression}

## Clinical Context
{clinical_context}

## Recommended Follow-up
{follow_up}

## Disclaimer
{disclaimer}
"""