"""Per-pool NDVI scoring and green pool classification.

For each pool bounding box returned by Gemini, this module crops the
corresponding NDVI tile region and computes the mean NDVI. Pools whose
mean NDVI falls below the threshold are flagged as green (algae growth).
"""

import numpy as np

from config import NDVI_THRESHOLD, NDVI_DIR


def score_pool(ndvi: np.ndarray, bbox: dict) -> float:
    """
    Compute the mean NDVI within a bounding box region.

    Args:
        ndvi: (H, W) float32 NDVI array for the tile.
        bbox: dict with keys x1, y1, x2, y2 (pixel coordinates).

    Returns:
        Mean NDVI value (float). Returns 0.0 for empty regions.
    """
    y1 = max(0, int(bbox["y1"]))
    y2 = min(ndvi.shape[0], int(bbox["y2"]))
    x1 = max(0, int(bbox["x1"]))
    x2 = min(ndvi.shape[1], int(bbox["x2"]))

    region = ndvi[y1:y2, x1:x2]
    if region.size == 0:
        return 0.0
    return float(region.mean())


def classify_pools(
    tile_id: int,
    bboxes: list,
    ndvi_dir: str = NDVI_DIR,
    threshold: float = NDVI_THRESHOLD,
) -> list:
    """
    Score each detected pool bbox and classify as green or clean.

    Args:
        tile_id:   Integer tile index (used to find the NDVI chip on disk).
        bboxes:    List of bbox dicts from Gemini: [{"x1", "y1", "x2", "y2"}, ...]
        ndvi_dir:  Directory containing NDVI .npy chips.
        threshold: NDVI cutoff; mean NDVI below this → is_green=True.

    Returns:
        List of dicts with original bbox fields plus:
          tile_id  — source tile
          mean_ndvi — mean NDVI in the bbox region
          is_green  — True if mean NDVI < threshold
    """
    if not bboxes:
        return []

    ndvi = np.load(f"{ndvi_dir}/tile_{tile_id}.npy")
    results = []

    for bbox in bboxes:
        if not isinstance(bbox, dict) or not {"x1", "y1", "x2", "y2"}.issubset(bbox):
            continue
        mean_ndvi = score_pool(ndvi, bbox)
        results.append({
            **bbox,
            "tile_id": tile_id,
            "mean_ndvi": round(mean_ndvi, 6),
            "is_green": bool(mean_ndvi < threshold),
        })

    return results
