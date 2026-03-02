"""Fair benchmark metrics: Centroid F1 + NDVI Confirmation Rate.

These metrics are representation-neutral: they work identically whether
a model outputs tight pixel masks (U-Net) or coarse bounding boxes (Gemini).

Centroid F1
-----------
Convert both outputs to pool-center point lists, match against GT centroids
with Hungarian assignment (globally optimal, not greedy), then count
TP/FP/FN within a configurable tolerance radius.

NDVI Confirmation Rate
----------------------
For each detection, check if the NDVI inside that region is water-like
(NDVI < threshold for at least `frac_thresh` fraction of pixels).
Answers: "of what the model called a pool, what fraction was real water?"
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage import measure


# ── Centroid extraction ──────────────────────────────────────────────────────

def extract_mask_centroids(binary_mask: np.ndarray) -> List[Tuple[float, float]]:
    """Return (row, col) centroids of connected components in a binary mask.

    Works for both GT pseudo-label masks and U-Net prediction masks.

    Args:
        binary_mask: (H, W) uint8 or bool array.

    Returns:
        List of (row, col) float tuples, one per connected component.
    """
    labels = measure.label(binary_mask.astype(np.uint8))
    centroids = []
    for prop in measure.regionprops(labels):
        centroids.append(prop.centroid)  # (row, col)
    return centroids


def extract_bbox_centers(bboxes: list) -> List[Tuple[float, float]]:
    """Return (row, col) midpoints of a list of bbox dicts.

    Bbox format: {"x1": int, "y1": int, "x2": int, "y2": int}
    where x → col and y → row (image convention).

    Malformed or missing-key entries are silently skipped.

    Args:
        bboxes: List of bbox dicts from Gemini detection.

    Returns:
        List of (row, col) float tuples.
    """
    _REQUIRED = {"x1", "y1", "x2", "y2"}
    centers = []
    for b in bboxes:
        if not isinstance(b, dict) or not _REQUIRED.issubset(b):
            continue
        row = (b["y1"] + b["y2"]) / 2.0
        col = (b["x1"] + b["x2"]) / 2.0
        centers.append((row, col))
    return centers


# ── Centroid matching (Hungarian) ────────────────────────────────────────────

def match_centroids(
    gt_centroids: List[Tuple[float, float]],
    pred_centroids: List[Tuple[float, float]],
    tolerance: float = 30.0,
) -> Tuple[int, int, int]:
    """Globally-optimal centroid matching via Hungarian assignment.

    Builds an (N_gt × M_pred) Euclidean distance matrix, sets out-of-tolerance
    cells to a large sentinel so they are never chosen, then runs
    `scipy.optimize.linear_sum_assignment`.

    Why Hungarian over greedy: when one prediction is the only valid match for
    a distant GT centroid but greedy already claimed it for a closer one,
    Hungarian fixes this. Provably maximises TPs.

    Args:
        gt_centroids:   List of (row, col) ground-truth pool centers.
        pred_centroids: List of (row, col) predicted pool centers.
        tolerance:      Maximum Euclidean distance (px) for a valid match.

    Returns:
        (TP, FP, FN) integers.
    """
    n_gt = len(gt_centroids)
    n_pred = len(pred_centroids)

    if n_gt == 0 and n_pred == 0:
        return 0, 0, 0
    if n_gt == 0:
        return 0, n_pred, 0
    if n_pred == 0:
        return 0, 0, n_gt

    # Build distance matrix
    SENTINEL = 1e9
    dist = np.full((n_gt, n_pred), SENTINEL, dtype=np.float64)
    for i, (gr, gc) in enumerate(gt_centroids):
        for j, (pr, pc) in enumerate(pred_centroids):
            d = math.hypot(gr - pr, gc - pc)
            if d <= tolerance:
                dist[i, j] = d

    # Hungarian assignment (minimises total cost)
    row_idx, col_idx = linear_sum_assignment(dist)

    tp = int(sum(1 for r, c in zip(row_idx, col_idx) if dist[r, c] <= tolerance))
    fp = n_pred - tp
    fn = n_gt - tp
    return tp, fp, fn


# ── NDVI confirmation ─────────────────────────────────────────────────────────

def ndvi_confirm_bbox(
    ndvi: np.ndarray,
    bbox: dict,
    ndvi_thresh: float = -0.10,
    frac_thresh: float = 0.20,
) -> bool:
    """Check whether a bbox region contains enough water-like NDVI pixels.

    Uses a looser threshold (-0.10) than GT generation (-0.25) to accommodate
    bbox edges and surrounding decking (NDVI ~ -0.05 to 0.0).

    Args:
        ndvi:        (H, W) float32 NDVI array for the tile.
        bbox:        Dict with keys x1, y1, x2, y2.
        ndvi_thresh: Pixels below this value count as water-like.
        frac_thresh: Minimum fraction of such pixels to confirm.

    Returns:
        True if confirmed as water/pool, False otherwise.
    """
    y1 = max(0, int(bbox["y1"]))
    y2 = min(ndvi.shape[0], int(bbox["y2"]))
    x1 = max(0, int(bbox["x1"]))
    x2 = min(ndvi.shape[1], int(bbox["x2"]))
    region = ndvi[y1:y2, x1:x2]
    if region.size == 0:
        return False
    return float((region < ndvi_thresh).mean()) >= frac_thresh


def ndvi_confirm_blob(
    ndvi: np.ndarray,
    labels: np.ndarray,
    label_id: int,
    ndvi_thresh: float = -0.10,
    frac_thresh: float = 0.20,
) -> bool:
    """Check whether a labelled blob contains enough water-like NDVI pixels.

    Args:
        ndvi:      (H, W) float32 NDVI array for the tile.
        labels:    (H, W) int label array from skimage.measure.label.
        label_id:  The specific label integer to check.
        ndvi_thresh: Pixels below this value count as water-like.
        frac_thresh: Minimum fraction of such pixels to confirm.

    Returns:
        True if confirmed as water/pool, False otherwise.
    """
    pixels = ndvi[labels == label_id]
    if pixels.size == 0:
        return False
    return float((pixels < ndvi_thresh).mean()) >= frac_thresh


# ── Per-tile evaluation ───────────────────────────────────────────────────────

def evaluate_tile(
    tile_id: int,
    gt_mask: np.ndarray,
    ndvi: np.ndarray,
    unet_mask: np.ndarray,
    gemini_bboxes: list,
    tolerance: float = 30.0,
    ndvi_thresh: float = -0.10,
    frac_thresh: float = 0.20,
) -> dict:
    """Run both fair metrics for one tile.

    Args:
        tile_id:       Integer tile identifier (for reporting).
        gt_mask:       (H, W) uint8 Geometry Guard pseudo-label mask.
        ndvi:          (H, W) float32 NDVI array.
        unet_mask:     (H, W) uint8 U-Net prediction mask.
        gemini_bboxes: List of bbox dicts from Gemini detection.
        tolerance:     Centroid match tolerance in pixels.
        ndvi_thresh:   NDVI water threshold for confirmation.
        frac_thresh:   Minimum water-pixel fraction for confirmation.

    Returns:
        Dict with keys:
            tile_id, gt_n_pools,
            unet_tp, unet_fp, unet_fn, unet_n_detections, unet_ndvi_confirmed,
            gemini_tp, gemini_fp, gemini_fn, gemini_n_detections, gemini_ndvi_confirmed
    """
    # GT centroids
    gt_centroids = extract_mask_centroids(gt_mask)

    # ── U-Net ──────────────────────────────────────────────────────────
    unet_centroids = extract_mask_centroids(unet_mask)
    unet_tp, unet_fp, unet_fn = match_centroids(gt_centroids, unet_centroids, tolerance)

    # NDVI confirmation for U-Net blobs
    unet_labels = measure.label(unet_mask.astype(np.uint8))
    unet_n_det = len(unet_centroids)
    unet_confirmed = 0
    for prop in measure.regionprops(unet_labels):
        if ndvi_confirm_blob(ndvi, unet_labels, prop.label, ndvi_thresh, frac_thresh):
            unet_confirmed += 1

    # ── Gemini ────────────────────────────────────────────────────────
    gemini_centroids = extract_bbox_centers(gemini_bboxes)
    gemini_tp, gemini_fp, gemini_fn = match_centroids(gt_centroids, gemini_centroids, tolerance)

    # NDVI confirmation for Gemini bboxes
    _REQUIRED = {"x1", "y1", "x2", "y2"}
    valid_bboxes = [b for b in gemini_bboxes if isinstance(b, dict) and _REQUIRED.issubset(b)]
    gemini_n_det = len(valid_bboxes)
    gemini_confirmed = sum(
        1 for b in valid_bboxes
        if ndvi_confirm_bbox(ndvi, b, ndvi_thresh, frac_thresh)
    )

    return {
        "tile_id": tile_id,
        "gt_n_pools": len(gt_centroids),
        "unet_tp": unet_tp,
        "unet_fp": unet_fp,
        "unet_fn": unet_fn,
        "unet_n_detections": unet_n_det,
        "unet_ndvi_confirmed": unet_confirmed,
        "gemini_tp": gemini_tp,
        "gemini_fp": gemini_fp,
        "gemini_fn": gemini_fn,
        "gemini_n_detections": gemini_n_det,
        "gemini_ndvi_confirmed": gemini_confirmed,
    }


# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate_results(per_tile_list: list) -> dict:
    """Micro-average Centroid F1 and NDVI Confirmation Rate across tiles.

    Micro-averaging: sum all TP/FP/FN before dividing (treats every pool
    equally regardless of which tile it came from).

    Args:
        per_tile_list: List of dicts returned by evaluate_tile().

    Returns:
        Nested dict::

            {
                "unet": {
                    "precision": float, "recall": float, "f1": float,
                    "ndvi_precision": float,
                    "totals": {"tp": int, "fp": int, "fn": int,
                               "n_detections": int, "ndvi_confirmed": int}
                },
                "gemini": { ... same structure ... }
            }
    """
    def _prf(tp, fp, fn):
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1 = 2 * precision * recall / (precision + recall + 1e-10)
        return precision, recall, f1

    def _ndvi_rate(confirmed, total):
        return confirmed / total if total > 0 else float("nan")

    sums = {
        "unet_tp": 0, "unet_fp": 0, "unet_fn": 0,
        "unet_n_det": 0, "unet_ndvi": 0,
        "gem_tp": 0, "gem_fp": 0, "gem_fn": 0,
        "gem_n_det": 0, "gem_ndvi": 0,
    }
    for t in per_tile_list:
        sums["unet_tp"]  += t["unet_tp"]
        sums["unet_fp"]  += t["unet_fp"]
        sums["unet_fn"]  += t["unet_fn"]
        sums["unet_n_det"] += t["unet_n_detections"]
        sums["unet_ndvi"]  += t["unet_ndvi_confirmed"]
        sums["gem_tp"]   += t["gemini_tp"]
        sums["gem_fp"]   += t["gemini_fp"]
        sums["gem_fn"]   += t["gemini_fn"]
        sums["gem_n_det"]  += t["gemini_n_detections"]
        sums["gem_ndvi"]   += t["gemini_ndvi_confirmed"]

    u_p, u_r, u_f1 = _prf(sums["unet_tp"], sums["unet_fp"], sums["unet_fn"])
    g_p, g_r, g_f1 = _prf(sums["gem_tp"],  sums["gem_fp"],  sums["gem_fn"])

    return {
        "unet": {
            "precision": u_p,
            "recall": u_r,
            "f1": u_f1,
            "ndvi_precision": _ndvi_rate(sums["unet_ndvi"], sums["unet_n_det"]),
            "totals": {
                "tp": sums["unet_tp"],
                "fp": sums["unet_fp"],
                "fn": sums["unet_fn"],
                "n_detections": sums["unet_n_det"],
                "ndvi_confirmed": sums["unet_ndvi"],
            },
        },
        "gemini": {
            "precision": g_p,
            "recall": g_r,
            "f1": g_f1,
            "ndvi_precision": _ndvi_rate(sums["gem_ndvi"], sums["gem_n_det"]),
            "totals": {
                "tp": sums["gem_tp"],
                "fp": sums["gem_fp"],
                "fn": sums["gem_fn"],
                "n_detections": sums["gem_n_det"],
                "ndvi_confirmed": sums["gem_ndvi"],
            },
        },
    }
