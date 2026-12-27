from __future__ import annotations

import numpy as np
from typing import Optional


def _to_binary_mask(arr: np.ndarray, quantile: float = 0.9) -> np.ndarray:
    """
    Convert a 2D array to a binary mask by thresholding at a given quantile.
    Values >= quantile become 1, else 0.
    """
    arr = arr.astype(float)
    if arr.max() == arr.min():
        # Flat image/mask
        return np.zeros_like(arr, dtype=np.uint8)
    # Normalize to [0, 1] for stability
    arr_norm = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    threshold = np.quantile(arr_norm, quantile)
    return (arr_norm >= threshold).astype(np.uint8)


def dice_coefficient(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """
    Compute Dice coefficient between two binary masks.
    Returns a value in [0, 1].
    """
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    intersection = np.logical_and(mask1, mask2).sum()
    denom = mask1.sum() + mask2.sum()
    if denom == 0:
        return 0.0
    return (2.0 * intersection) / denom


def iou_score(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """
    Compute Intersection over Union (IoU) between two binary masks.
    Returns a value in [0, 1].
    """
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return intersection / union


def compute_heatmap_overlap_metrics(
    image: np.ndarray,
    heatmap: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    heatmap_quantile: float = 0.9,
    lesion_quantile: float = 0.95,
) -> dict:
    """
    Compute overlap metrics between a Grad-CAM heatmap and an approximate lesion region.

    Args:
        image: 2D grayscale image (e.g., CT/MRI slice), shape (H, W).
        heatmap: 2D Grad-CAM heatmap, shape (H, W), any scale.
        roi_mask: Optional 2D binary ROI mask (e.g., brain/lung mask), shape (H, W).
        heatmap_quantile: Quantile to threshold heatmap (e.g., 0.9 → top 10% activation).
        lesion_quantile: Quantile to threshold image intensities to approximate lesion.

    Returns:
        dict with:
            - dice: float in [0, 1]
            - iou: float in [0, 1]
            - heatmap_mask: binary mask (H, W)
            - lesion_mask: binary mask (H, W)
    """
    if image.shape != heatmap.shape:
        raise ValueError("image and heatmap must have the same shape")

    # 1. Create binary heatmap mask (top activations)
    heatmap_mask = _to_binary_mask(heatmap, quantile=heatmap_quantile)

    # 2. Approximate lesion mask from image intensities
    #    Optionally restrict to an ROI (e.g., brain/lung)
    if roi_mask is not None:
        if roi_mask.shape != image.shape:
            raise ValueError("roi_mask must have the same shape as image")
        # Use only intensities inside ROI
        masked_image = image.copy()
        masked_image[roi_mask == 0] = image.min()
    else:
        masked_image = image

    lesion_mask = _to_binary_mask(masked_image, quantile=lesion_quantile)

    # If ROI is given, enforce that lesion mask is within ROI
    if roi_mask is not None:
        lesion_mask = lesion_mask * roi_mask

    # 3. Compute Dice and IoU
    dice = dice_coefficient(heatmap_mask, lesion_mask)
    iou = iou_score(heatmap_mask, lesion_mask)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "heatmap_mask": heatmap_mask,
        "lesion_mask": lesion_mask,
    }