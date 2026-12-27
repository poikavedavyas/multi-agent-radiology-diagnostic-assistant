from typing import Dict, Any



def merge_predictions(
    region_label: str,
    region_conf: float,
    modality_label: str,
    modality_conf: float,
    threshold: float = 0.60,
) -> Dict[str, Any]:
    status = "accepted"
    if region_conf < threshold or modality_conf < threshold:
        status = "review"

    return {
        "region": {
            "label": region_label,
            "confidence": round(region_conf, 4),
        },
        "modality": {
            "label": modality_label,
            "confidence": round(modality_conf, 4),
        },
        "final_label": f"{region_label}_{modality_label}",
        "status": status,
    }


def create_explanation(result: Dict[str, Any]) -> str:
    region = result["region"]
    modality = result["modality"]
    status = result["status"]

    return (
        f"Region predicted as {region['label']} with confidence {region['confidence']}. "
        f"Modality predicted as {modality['label']} with confidence {modality['confidence']}. "
        f"Final decision is {result['final_label']} and status is {status}."
    )