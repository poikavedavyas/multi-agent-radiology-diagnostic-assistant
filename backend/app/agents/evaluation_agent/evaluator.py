
import os
import base64
from pathlib import Path

from groq import Groq
from dotenv import load_dotenv

from backend.app.agents.evaluation_agent.schemas import RadiologyAuditResult

load_dotenv(Path(__file__).resolve().parents[4] / ".env")


def encode_image_to_base64(image_path: str) -> str:
    if not image_path or not os.path.exists(image_path):
        return ""

    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


class RadiologyAuditEvaluator:
    def __init__(
        self,
        vision_model=None,
        text_fallback_model="openai/gpt-oss-120b",
    ):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.vision_model = vision_model
        self.text_fallback_model = text_fallback_model

    def build_prompt(
        self,
        diagnostic_report,
        explanation,
        specialist_selected_model,
    ):
        audit_metrics = (
            explanation.get("audit_metrics", {})
            if isinstance(explanation, dict)
            else {}
        )

        metrics_text = ""

        if audit_metrics and audit_metrics.get("error") is None:
            dice = audit_metrics.get("dice", 0.0)
            iou = audit_metrics.get("iou", 0.0)

            metrics_text = f"""
Exploratory intensity-based proxy overlap metrics:
- Dice: {dice:.3f}
- IoU: {iou:.3f}

IMPORTANT:
These metrics are NOT calculated against ground-truth lesion annotations.
They must not be treated as verified lesion overlap.

Use them only as exploratory indicators:
- Dice >= 0.75: higher proxy overlap
- Dice between 0.50 and 0.75: moderate proxy overlap
- Dice < 0.50: lower proxy overlap

Explicitly mention this limitation in heatmap_verification.notes.
Do not claim that these metrics establish clinical localization accuracy.
"""
        else:
            metrics_text = """
No quantitative overlap metrics are available.
Assess the images qualitatively without inventing Dice or IoU values.
"""

        return f"""
You are a senior radiologist performing a structured audit
of an AI-generated radiology diagnostic output.

Evaluate:
1. Diagnostic plausibility.
2. Anatomical alignment.
3. Heatmap coverage.
4. Feature relevance.
5. Explanation quality.
6. Clinical consistency.
7. Overall trustworthiness.

Return exactly seven audit steps.

Return:
- trustworthiness_score from 0 to 10
- verdict: TRUST, REVIEW, or REJECT
- clinical_review_recommendation
- summary

Important:
- Inspect the original scan and Grad-CAM together.
- Do not invent findings.
- Do not treat Grad-CAM as proof of disease.
- Distinguish visual observations from model predictions.
- If the diagnosis cannot be confidently verified, recommend clinical review.
- Be cautious when interpreting proxy overlap metrics.
- Return only JSON matching the supplied schema.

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
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{original_b64}",
                    "detail": "high",
                },
            })

        if heatmap_b64:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{heatmap_b64}",
                    "detail": "high",
                },
            })

        return [{"role": "user", "content": content}]

    def _messages_text_only(self, prompt):
        return [{"role": "user", "content": prompt}]

    def _call_llm(self, model, messages, schema):
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "Return only valid JSON matching the supplied schema.",
                },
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

        result = response.choices[0].message.content

        return RadiologyAuditResult.model_validate_json(result)

    def evaluate(
        self,
        image_path,
        heatmap_path,
        diagnostic_report,
        explanation,
        specialist_selected_model,
    ):
        schema = RadiologyAuditResult.model_json_schema()

        original_b64 = encode_image_to_base64(image_path)
        heatmap_b64 = encode_image_to_base64(heatmap_path)

        print("\n========== RADIOLOGY AUDIT ==========")
        print(f"Original image available: {bool(original_b64)}")
        print(f"Heatmap available: {bool(heatmap_b64)}")

        # Attempt vision evaluation when both images are available.
        if self.vision_model and original_b64 and heatmap_b64:
            try:
                print(f"Using vision model: {self.vision_model}")

                prompt = self.build_prompt(
                    diagnostic_report,
                    explanation,
                    specialist_selected_model,
                )

                messages = self._messages_with_images(
                    prompt,
                    original_b64,
                    heatmap_b64,
                )

                result = self._call_llm(
                    self.vision_model,
                    messages,
                    schema,
                )

                print("Vision evaluation succeeded.")
                print("Both images were submitted to the vision model.")

                return result

            except Exception as e:
                print(f"Vision evaluation failed: {e}")
                print("Switching to text-only evaluation.")

        else:
            print("Vision evaluation skipped.")

            if not self.vision_model:
                print("No vision model configured.")

            if not original_b64:
                print("Original image unavailable.")

            if not heatmap_b64:
                print("Heatmap image unavailable.")

        # Text-only fallback.
        print(f"Using text fallback model: {self.text_fallback_model}")

        fallback_prompt = f"""
You are an AI assistant performing a structured
audit of a radiology diagnostic output.

Diagnostic report:
{diagnostic_report}

Explainability context:
{explanation}

Specialist model:
{specialist_selected_model}

Tasks:
- Assess diagnostic plausibility using supplied textual evidence.
- Assess explainability limitations.
- Produce exactly seven audit steps.
- Return a trustworthiness score from 0 to 10.
- Return verdict: TRUST, REVIEW, or REJECT.
- Provide a clinical_review_recommendation.
- Do not claim visual verification.
- Do not treat proxy Dice/IoU metrics as ground truth.
- Recommend clinician review when evidence is insufficient.

Return only valid JSON matching the schema.
"""

        result = self._call_llm(
            self.text_fallback_model,
            self._messages_text_only(fallback_prompt),
            schema,
        )

        print("Text-only evaluation succeeded.")

        return result
