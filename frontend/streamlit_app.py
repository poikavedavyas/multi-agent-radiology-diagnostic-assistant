import os
import requests
import streamlit as st
from dotenv import load_dotenv
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Multi Agent Radiology Diagnostic System", layout="wide")
st.title("Multi Agent Radiology Diagnostic System")
st.caption("Report generation, clinical audit, and specialist feedback workflow.")

if "backend_result" not in st.session_state:
    st.session_state.backend_result = None
if "uploaded_name" not in st.session_state:
    st.session_state.uploaded_name = None
if "uploaded_bytes" not in st.session_state:
    st.session_state.uploaded_bytes = None
if "uploaded_path" not in st.session_state:
    st.session_state.uploaded_path = ""


def post_file(endpoint, uploaded_file):
    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
    return requests.post(f"{BACKEND_URL}{endpoint}", files=files, timeout=180)


def get_report(result):
    return result.get("diagnostic_report") or result.get("report") or {}


def get_audit(result):
    return result.get("specialist_clinical_report") or result.get("final_evaluation", {}).get("audit") or {}


def get_explanation(result):
    return result.get("explanation") or {}


def render_dict_section(section):
    if isinstance(section, dict):
        lines = []
        for key, value in section.items():
            label = key.replace("_", " ").capitalize()
            if isinstance(value, bool):
                value = "Yes" if value else "No"
            lines.append(f"- **{label}**: {value}")
        st.markdown("\n".join(lines))
    elif section is not None:
        st.markdown(str(section))
    else:
        st.markdown("No details available.")


def build_final_report_text(report, corrected_diagnosis, findings, impression, clinical_context, follow_up, disclaimer):
    return f"""# Final Radiology Report

**Modality:** {report.get('modality', 'N/A')}
**Anatomical Region:** {report.get('region', 'N/A')}
**Diagnosis:** {corrected_diagnosis or report.get('label', 'N/A')}
**Confidence:** {report.get('confidence', 'N/A')}

## Findings
{findings or 'N/A'}

## Impression
{impression or 'N/A'}

## Clinical Context
{clinical_context or 'N/A'}

## Recommended Follow-up
{follow_up or 'N/A'}

## Disclaimer
{disclaimer or 'N/A'}
"""


def generate_pdf(report_text, report):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleBlue", parent=styles["Title"], fontSize=18, leading=22, textColor=colors.HexColor("#1f3b73")))
    styles.add(ParagraphStyle(name="HeaderBlue", parent=styles["Heading2"], fontSize=12, leading=14, textColor=colors.HexColor("#1f3b73")))
    styles.add(ParagraphStyle(name="SmallBody", parent=styles["BodyText"], fontSize=10, leading=13))

    story = []
    story.append(Paragraph("Final Radiology Report", styles["TitleBlue"]))
    story.append(Spacer(1, 10))

    meta = [
        ["Modality", report.get("modality", "N/A")],
        ["Anatomical Region", report.get("region", "N/A")],
        ["Diagnosis", report.get("label", "N/A")],
        ["Confidence", report.get("confidence", "N/A")],
    ]
    table = Table([["Field", "Value"]] + meta, colWidths=[5 * cm, 11.5 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9e5f5")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 14))

    for line in report_text.split("\n"):
        if line.startswith("## "):
            story.append(Spacer(1, 6))
            story.append(Paragraph(line.replace("## ", ""), styles["HeaderBlue"]))
            story.append(Spacer(1, 4))
        elif line.startswith("# "):
            continue
        elif line.strip().startswith("**") and ":" in line:
            story.append(Paragraph(line.replace("**", "").replace(":", ": "), styles["SmallBody"]))
        elif line.strip():
            story.append(Paragraph(line.replace("\n", "<br/>"), styles["SmallBody"]))
        else:
            story.append(Spacer(1, 4))

    doc.build(story)
    return buffer.getvalue()


with st.sidebar:
    st.header("Upload & Run")
    uploaded_file = st.file_uploader("Choose a radiology file", type=["png", "jpg", "jpeg", "dcm", "nii", "gz"])

    if st.button("Run analysis", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.warning("Please upload a file first.")
        else:
            with st.spinner("Processing image..."):
                try:
                    response = post_file("/predict/full", uploaded_file)
                    if response.status_code == 200:
                        st.session_state.backend_result = response.json()
                        st.session_state.uploaded_name = uploaded_file.name
                        st.session_state.uploaded_bytes = uploaded_file.getvalue()
                        st.session_state.uploaded_path = response.json().get("image_path", "")
                        st.success("Analysis complete")
                    else:
                        st.session_state.backend_result = None
                        st.error(f"Request failed: {response.status_code}")
                        st.code(response.text)
                except Exception as e:
                    st.session_state.backend_result = None
                    st.error(f"Error connecting to backend: {e}")


result = st.session_state.backend_result

if result:
    tab1, tab2, tab3 = st.tabs(["Preliminary Report", "Clinical Audit", "Specialist Finalization"])

    with tab1:
        st.subheader("Preliminary Clinical Report")
        report = get_report(result)
        explanation = get_explanation(result)

        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("### Original Scan")
            if st.session_state.uploaded_bytes:
                st.image(st.session_state.uploaded_bytes, caption="Original scan", use_container_width=True)
            else:
                st.info("No uploaded image available.")

        with col_right:
            st.markdown("### Overlay")
            overlay_path = explanation.get("overlay_path") or explanation.get("heatmap_path") or result.get("overlay_path")
            if overlay_path and os.path.exists(overlay_path):
                st.image(overlay_path, caption="Overlay", use_container_width=True)
            else:
                st.info("Overlay not available.")

        st.markdown("### Analysis Summary")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Anatomy", report.get("region") or "N/A")
        with c2:
            st.metric("Specialist Diagnosis", report.get("label") or "N/A")
        with c3:
            st.metric("Confidence Score", report.get("confidence") or report.get("overall_confidence") or "N/A")

        st.markdown("### Clinical Documentation")
        st.markdown(f"**Findings**\n\n{report.get('findings', 'N/A')}")
        st.markdown(f"**Impression**\n\n{report.get('impression', 'N/A')}")
        st.markdown(f"**Clinical Context**\n\n{report.get('clinical_context', 'N/A')}")
        st.markdown(f"**Recommended Follow-up**\n\n{report.get('recommended_follow_up', 'N/A')}")
        st.markdown(f"**Disclaimer**\n\n{report.get('disclaimer', 'N/A')}")
        st.markdown(f"**Status**\n\n{report.get('status', 'N/A')}")

        with tab2:
            st.header("Clinical Audit")
            audit = get_audit(result)
            explanation = get_explanation(result)

            # Overlap report (manually computed)
                    
            overlap_report = explanation.get("overlap_report", {}) if isinstance(explanation, dict) else {}

            if overlap_report and overlap_report.get("dice", 0) > 0:
                st.subheader("Overlap & Coverage Report (Manually Computed)")

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric(
                        "Dice Coefficient",
                        f"{overlap_report.get('dice', 0):.3f}",
                    )
                with c2:
                    st.metric(
                        "Coverage (Lesion Covered by Heatmap)",
                        f"{overlap_report.get('coverage', 0):.3f}",
                    )
                with c3:
                    st.metric(
                        "Overall Overlap Score",
                        f"{overlap_report.get('overall_overlap_score', 0):.1f}/10",
                    )

                st.markdown(f"**Trust Level:** {overlap_report.get('trust_level', 'Unknown')}")
                st.markdown(f"**Interpretation:** {overlap_report.get('description', 'N/A')}")

                st.markdown(f"**Trust Level:** {overlap_report.get('trust_level', 'Unknown')}")
                st.markdown(f"**Interpretation:** {overlap_report.get('description', 'N/A')}")

            if audit:
                hv = audit.get("heatmap_verification", {})
                ca = audit.get("clinical_audit", {})

                # LLM-based heatmap verification metrics (secondary)
                if hv:
                    st.subheader("Heatmap Verification (LLM Interpretation)")
                    c1, c2, c3, c4 = st.columns(4)

                    with c1:
                        st.metric(
                            "Coverage Score",
                            f"{hv.get('coverage_score', 0):.1f}/10",
                        )
                    with c2:
                        st.metric(
                            "Overlap Score",
                            f"{hv.get('overlap_score', 0):.1f}/10",
                        )
                    with c3:
                        st.metric(
                            "Feature Relevance",
                            f"{hv.get('feature_relevance_score', 0):.1f}/10",
                        )
                    with c4:
                        st.metric(
                            "Anatomical Alignment",
                            f"{hv.get('anatomical_alignment_score', 0):.1f}/10",
                        )

                    st.markdown(
                        f"**Supports Diagnosis:** {'Yes' if hv.get('supports_diagnosis') else 'No'}"
                    )
                    if hv.get("notes"):
                        st.markdown(f"**Metric Notes:** {hv['notes']}")

                # Clinical audit narrative as a point-by-point report
                if ca:
                    st.subheader("Clinical Audit Report")

                    # 1. Summary
                    if ca.get("summary"):
                        st.markdown("**Summary:**")
                        st.markdown(ca["summary"])

                    # 2. Audit steps as numbered points (no expanders)
                    audit_steps = ca.get("audit_steps", [])
                    if isinstance(audit_steps, list) and audit_steps:
                        st.markdown("**Audit Steps:**")
                        for i, step in enumerate(audit_steps, start=1):
                            step_name = step.get("step_name", f"Step {i}")
                            notes = step.get("notes", "No details provided.")
                            

                            st.markdown(f"**{i}. {step_name}**")
                            st.markdown(f" {notes}")
                            
                    else:
                        st.info("No audit steps available.")

                    # 3. Verdict as a clear section
                    st.markdown("**Verdict & Trustworthiness:**")
                    st.markdown(
                        f"- **Trustworthiness Score:** {ca.get('trustworthiness_score', 'N/A')}/10"
                    )
                    st.markdown(f"- **Verdict:** {ca.get('verdict', 'No final verdict available.')}")
                    st.markdown(
                        f"- **Senior Radiologist Recommendation:** {ca.get('senior_radiologist_recommendation', 'N/A')}"
                    )
                else:
                    st.info("No clinical audit narrative available.")
            else:
                st.info("No audit returned by backend.")
    with tab3:
        st.subheader("Specialist Finalization")
        report = get_report(result)
        explanation = get_explanation(result)

        with st.form("specialist_feedback_form"):
            st.markdown("### Specialist Review")
            col1, col2 = st.columns(2)

            with col1:
                physician_name = st.text_input("Physician Name")
                specialty = st.text_input("Specialty")
                case_id = st.text_input("Case ID")
                report_quality = st.selectbox("Report Quality", ["Excellent", "Good", "Fair", "Poor"])

            with col2:
                diagnosis_accuracy = st.selectbox("Diagnosis Accuracy", ["Correct", "Partially Correct", "Incorrect"])
                explanation_quality = st.selectbox("Explanation Quality", ["Excellent", "Good", "Fair", "Poor"])
                overall_rating = st.slider("Overall Rating", 1, 5, 4)
                notes = st.text_area("Feedback Notes")

            st.markdown("### Edit Final Report for Patient")
            corrected_diagnosis = st.text_input("Corrected Diagnosis", value=report.get("label", ""))

            findings = st.text_area("Findings", value=report.get("findings", ""), height=110)
            impression = st.text_area("Impression", value=report.get("impression", ""), height=90)
            clinical_context = st.text_area("Clinical Context", value=report.get("clinical_context", ""), height=90)
            follow_up = st.text_area("Recommended Follow-up", value=report.get("recommended_follow_up", ""), height=90)
            disclaimer = st.text_area("Disclaimer", value=report.get("disclaimer", ""), height=80)

            approved_for_patient = st.checkbox("Approve final report for patient display", value=True)
            submitted = st.form_submit_button("Save Feedback and Finalize Report")

        final_report_text = build_final_report_text(
            report,
            corrected_diagnosis,
            findings,
            impression,
            clinical_context,
            follow_up,
            disclaimer,
        )

        st.markdown("### Final Report Preview")
        st.markdown(final_report_text)

        pdf_bytes = generate_pdf(final_report_text, report)
        st.download_button(
            label="Download Final Report as PDF",
            data=pdf_bytes,
            file_name=f"{st.session_state.uploaded_name or 'final_report'}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        if submitted:
            payload = {
                "physician_name": physician_name,
                "specialty": specialty,
                "case_id": case_id,
                "report_quality": report_quality,
                "diagnosis_accuracy": diagnosis_accuracy,
                "explanation_quality": explanation_quality,
                "overall_rating": overall_rating,
                "notes": notes,
                "corrected_diagnosis": corrected_diagnosis,
                "corrected_report_text": final_report_text,
                "filename": st.session_state.uploaded_name or "",
                "image_path": st.session_state.uploaded_path or "",
                "original_prediction": report.get("label", ""),
                "region": report.get("region", ""),
                "modality": report.get("modality", ""),
            }

            try:
                r1 = requests.post(f"{BACKEND_URL}/feedback", json=payload, timeout=30)
                r2 = requests.post(
                    f"{BACKEND_URL}/report/finalize",
                    json={
                        "case_id": case_id,
                        "filename": st.session_state.uploaded_name or "",
                        "draft_report": report,
                        "edited_report_text": final_report_text,
                        "approved_for_patient": approved_for_patient,
                        "physician_name": physician_name,
                        "specialty": specialty,
                    },
                    timeout=30,
                )

                if r1.status_code in (200, 201) and r2.status_code in (200, 201):
                    st.success("Feedback saved and final report finalized.")
                    st.markdown("### Final Patient Report")
                    st.markdown(r2.json().get("final_report_text", final_report_text))
                else:
                    st.error("Something failed while saving feedback or finalizing report.")
                    st.code(r1.text)
                    st.code(r2.text)

            except Exception as e:
                st.error(f"Could not save final report: {e}")
else:
    st.info("Upload a file to begin.")