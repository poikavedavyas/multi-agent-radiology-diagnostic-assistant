from __future__ import annotations

import numpy as np
from typing import Optional


def _to_binary_mask(arr: np.ndarray, quantile: float = 0.9) -> np.ndarray:
    arr = arr.astype(float)
    if arr.max() == arr.min():
        return np.zeros_like(arr, dtype=np.uint8)
    arr_norm = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    threshold = np.quantile(arr_norm, quantile)
    return (arr_norm >= threshold).astype(np.uint8)


def iou_score(mask1: np.ndarray, mask2: np.ndarray) -> float:
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def coverage_score(mask_h: np.ndarray, mask_l: np.ndarray) -> float:
    """
    Fraction of lesion covered by heatmap: |H ∩ L| / |L|
    """
    mask_h = mask_h.astype(bool)
    mask_l = mask_l.astype(bool)
    if mask_l.sum() == 0:
        return 0.0
    return float(np.logical_and(mask_h, mask_l).sum() / mask_l.sum())


def compute_overlap_and_coverage_report(
    image: np.ndarray,
    heatmap: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    heatmap_quantile: float = 0.9,
    lesion_quantile: float = 0.95,
) -> dict:
    """
    Compute IoU and Coverage between heatmap and approximate lesion,
    and return a structured report with numeric values and a textual description.

    Returns dict with:
        - iou: float in [0, 1]
        - coverage: float in [0, 1]
        - overall_overlap_score: float in [0, 10], primarily based on IoU
        - trust_level: str in ["High", "Moderate", "Low"]
        - description: str, human-readable paragraph describing overlap quality
    """
    if image.shape != heatmap.shape:
        raise ValueError("image and heatmap must have the same shape")

    # Heatmap mask (top activations)
    heatmap_mask = _to_binary_mask(heatmap, quantile=heatmap_quantile)

    # Approximate lesion mask from image intensities
    if roi_mask is not None:
        if roi_mask.shape != image.shape:
            raise ValueError("roi_mask must have the same shape as image")
        masked_image = image.copy()
        masked_image[roi_mask == 0] = image.min()
    else:
        masked_image = image

    lesion_mask = _to_binary_mask(masked_image, quantile=lesion_quantile)
    if roi_mask is not None:
        lesion_mask = lesion_mask * roi_mask

    # Compute metrics
    iou = iou_score(heatmap_mask, lesion_mask)
    coverage = coverage_score(heatmap_mask, lesion_mask)

    # Overall overlap score (0–10), primarily based on IoU
    if iou >= 0.65:
        overall_overlap_score = 9.0 + min(1.0, (iou - 0.65) * 2.0)
        trust_level = "High"
        quality_text = "good to excellent overlap"
    elif iou >= 0.45:
        base = 6.0 + (iou - 0.45) * 10.0  # maps 0.45–0.65 → 6–8
        overall_overlap_score = min(8.9, base)
        trust_level = "Moderate"
        quality_text = "moderate overlap"
    else:
        overall_overlap_score = iou * 10.0  # 0–0.45 → 0–4.5
        trust_level = "Low"
        quality_text = "poor overlap"

    # Build a descriptive paragraph
    description = (
        f"IoU (Intersection over Union) between the Grad-CAM heatmap and the suspected lesion region is {iou:.3f}, "
        f"and the coverage (fraction of lesion covered by the heatmap) is {coverage:.3f}. "
        f"This indicates {quality_text}. "
    )

    if trust_level == "High":
        description += (
            "The heatmap strongly aligns with the lesion region, which supports trusting the AI diagnosis. "
            "The prediction can be considered reliable from a localization perspective."
        )
    elif trust_level == "Moderate":
        description += (
            "The heatmap partially covers the lesion region. The AI diagnosis may be plausible, but the localization "
            "is not fully convincing. A clinician should review the case before relying on the prediction."
        )
    else:
        description += (
            "The heatmap does not convincingly cover the lesion region. This weakens confidence in the AI diagnosis "
            "and suggests the prediction should be interpreted with caution and reviewed carefully by a clinician."
        )

    return {
        "iou": float(iou),
        "coverage": float(coverage),
        "overall_overlap_score": float(overall_overlap_score),
        "trust_level": trust_level,
        "description": description,
    }