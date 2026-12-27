import os
import base64
from groq import Groq
from backend.app.agents.evaluation_agent.schemas import RadiologyAuditResult


def encode_image_to_base64(image_path: str) -> str:
    if not image_path or not os.path.exists(image_path):
        return ""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


class RadiologyAuditEvaluator:
    def __init__(
        self,
        vision_model="meta-llama/llama-4-scout-17b-16e-instruct",
        text_fallback_model="llama-3.3-70b-versatile",
    ):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.vision_model = vision_model
        self.text_fallback_model = text_fallback_model

    def build_prompt(self, diagnostic_report, explanation, specialist_selected_model):
        # explanation may now contain audit_metrics with dice/iou
        audit_metrics = explanation.get("audit_metrics", {}) if isinstance(explanation, dict) else {}

        metrics_text = ""
        if audit_metrics and audit_metrics.get("error") is None:
            dice = audit_metrics.get("dice", 0.0)
            iou = audit_metrics.get("iou", 0.0)

            metrics_text = f"""
Quantitative overlap metrics (computed from the original image and Grad-CAM):
- Dice coefficient: {dice:.3f}  (0 = no overlap, 1 = perfect overlap)
- IoU: {iou:.3f}  (0 = no overlap, 1 = perfect overlap)

Use these numbers to guide your heatmap verification:

- overlap_score (0–10) should primarily reflect the Dice coefficient:
  * Dice ≥ 0.75 → overlap_score ≈ 8–10 (good/excellent overlap)
  * 0.50 ≤ Dice < 0.75 → overlap_score ≈ 5–7 (moderate overlap)
  * Dice < 0.50 → overlap_score ≈ 0–4 (poor overlap)

- In the 'notes' field, write a short clinical-style interpretation that:
  * Explicitly mentions the Dice and IoU values.
  * States whether the overlap is acceptable, moderate, or poor.
  * Explains how this affects trust in the AI diagnosis.
  Examples:
    - "Dice = 0.78, IoU = 0.64 → good overlap between the heatmap and the suspected lesion region. This supports accepting the AI diagnosis as clinically plausible."
    - "Dice = 0.52, IoU = 0.35 → moderate-to-poor overlap. The heatmap only partially covers the hyperdense area. The AI diagnosis may be plausible but should be interpreted cautiously and reviewed by a clinician."
    - "Dice = 0.30, IoU = 0.18 → poor overlap. The heatmap does not convincingly cover the lesion region. This weakens confidence in the AI diagnosis and suggests the report should be reviewed carefully."
"""
        else:
            metrics_text = """
No quantitative overlap metrics are available. Base your heatmap assessment purely on visual inspection of the original scan and Grad-CAM heatmap.
In the 'notes' field, still provide a clear clinical-style interpretation of how well the heatmap appears to align with the lesion and whether this supports the AI diagnosis.
"""

        return f"""
You are a senior radiologist performing a structured clinical audit of an AI diagnostic output.

You will be given:
1. The original scan image.
2. The Grad-CAM heatmap image.
3. A structured diagnostic report with predicted disease, confidence, anatomy, and modality.
4. Explainability context and (if available) quantitative overlap metrics (Dice and IoU).

Tasks:
- Assess whether the diagnosis is clinically supported.
- Verify whether the heatmap is aligned with the disease-relevant anatomical region.
- Evaluate lesion localization, overlap quality, feature relevance, and explanation plausibility.
- Use the provided Dice and IoU metrics (if present) to inform your judgment about overlap quality.
- Produce a seven-step clinical audit.
- Return a trustworthiness score from 0 to 10.
- Return one verdict: TRUST, REVIEW, or REJECT.
- Provide a senior radiologist recommendation.

Important:
- Be clinically grounded.
- Use the original image and heatmap together, not one alone.
- If the report mentions a side or region, verify whether the heatmap supports that side/region.
- If quantitative metrics are present in the explainability context, interpret them carefully.
- In heatmap_verification.overlap_score, encode the overlap quality (0–10), primarily driven by the Dice coefficient as described above.
- In heatmap_verification.notes, write a concise clinical-style interpretation that explicitly mentions Dice and IoU and states whether the overlap is acceptable, moderate, or poor, and what that implies for trusting the AI diagnosis.
- Return only valid JSON matching the schema.

Diagnostic report:
{diagnostic_report}

Explainability context:
{explanation}

{metrics_text}

Specialist model:
{specialist_selected_model}
"""

    def _messages_with_images(self, prompt, original_b64, heatmap_b64):
        content = [{"type": "text", "text": prompt}]
        if original_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{original_b64}",
                        "detail": "high",
                    },
                }
            )
        if heatmap_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{heatmap_b64}",
                        "detail": "high",
                    },
                }
            )
        return [{"role": "user", "content": content}]

    def _messages_text_only(self, prompt):
        return [{"role": "user", "content": prompt}]

    def _call_llm(self, model, messages, schema):
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Return only valid JSON matching the schema."},
                *messages,
            ],
            temperature=0.0,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "radiology_audit_result",
                    "schema": schema,
                    "strict": True,
                },
            },
        )
        text = response.choices[0].message.content
        return RadiologyAuditResult.model_validate_json(text)

    def evaluate(
        self,
        image_path,
        heatmap_path,
        diagnostic_report,
        explanation,
        specialist_selected_model,
    ):
        schema = RadiologyAuditResult.model_json_schema()
        prompt = self.build_prompt(
            diagnostic_report=diagnostic_report,
            explanation=explanation,
            specialist_selected_model=specialist_selected_model,
        )

        original_b64 = encode_image_to_base64(image_path)
        heatmap_b64 = encode_image_to_base64(heatmap_path)

        try:
            return self._call_llm(
                self.vision_model,
                self._messages_with_images(prompt, original_b64, heatmap_b64),
                schema,
            )
        except Exception:
            fallback_prompt = f"""
You are a senior radiologist performing a text-only fallback audit.

Original diagnostic report:
{diagnostic_report}

Explainability context:
{explanation}

Tasks:
- Assess whether the diagnosis is clinically supported.
- Assess whether the heatmap explanation appears plausible based on the text summary.
- Produce a seven-step clinical audit.
- Return a trustworthiness score from 0 to 10.
- Return one verdict: TRUST, REVIEW, or REJECT.
- Provide a senior radiologist recommendation.

Return only valid JSON matching the schema.
"""
            return self._call_llm(
                self.text_fallback_model,
                self._messages_text_only(fallback_prompt),
                schema,
            )