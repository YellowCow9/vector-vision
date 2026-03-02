"""Temporal persistence analysis for standing water detection.

Stagnant water — the primary Culex mosquito breeding habitat — is distinguished
from transient post-rain runoff by its *persistence* across multiple Sentinel-2
acquisitions.  This module builds per-pixel persistence scores from a time
series of binary water masks.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np


def build_persistence_stack(
    water_masks_by_date: dict[datetime, np.ndarray],
) -> np.ndarray:
    """Stack binary water masks from multiple acquisitions into a (T, H, W) array.

    Acquisitions are ordered chronologically (oldest → newest).

    Args:
        water_masks_by_date: Mapping from acquisition date to (H, W) float32
            binary water mask.  Pixels should be 1.0 (water), 0.0 (non-water),
            or NaN (cloud-obscured / invalid).

    Returns:
        (T, H, W) float32 array where T = number of acquisitions.
    """
    sorted_dates = sorted(water_masks_by_date.keys())
    stack = np.stack(
        [water_masks_by_date[d].astype(np.float32) for d in sorted_dates],
        axis=0,
    )
    return stack


def compute_persistence_score(stack: np.ndarray) -> np.ndarray:
    """Compute per-pixel fraction of valid acquisitions where the pixel is water.

    NaN values (cloud / shadow) are excluded from the denominator so cloudy
    acquisitions do not dilute the persistence of genuinely persistent water.

    Args:
        stack: (T, H, W) float32 array from build_persistence_stack().
               Values: 1.0 = water, 0.0 = non-water, NaN = invalid.

    Returns:
        (H, W) float32 persistence score in [0.0, 1.0].
        0.0 = never water across all valid acquisitions.
        1.0 = water in every valid acquisition (permanently inundated).
        NaN = no valid (non-NaN) acquisitions exist for that pixel.
    """
    with np.errstate(invalid="ignore"):
        valid_count = np.sum(~np.isnan(stack), axis=0).astype(np.float32)
        water_count = np.nansum(stack, axis=0).astype(np.float32)

    score = np.where(valid_count > 0, water_count / valid_count, np.nan)
    return score.astype(np.float32)


def flag_new_water(
    recent_stack: np.ndarray,
    baseline_stack: np.ndarray,
    recent_thresh: float = 0.5,
    baseline_thresh: float = 0.2,
) -> np.ndarray:
    """Identify pixels that are newly inundated relative to a baseline period.

    A pixel is "new water" if it is water in the recent window (≥ recent_thresh
    of recent valid acquisitions) but was NOT water in the baseline period
    (< baseline_thresh of baseline valid acquisitions).

    These pixels represent the highest-priority breeding sites — newly stagnant
    water is optimal 10–14 days into the Culex lifecycle.

    Args:
        recent_stack:   (T_r, H, W) float32 — last 2 acquisitions (≤ 14 days).
        baseline_stack: (T_b, H, W) float32 — same season prior year or rolling
                        6-month window.
        recent_thresh:  Fraction of recent valid acquisitions that must be water.
        baseline_thresh: Fraction of baseline valid acquisitions above which a
                        pixel is considered pre-existing water (not "new").

    Returns:
        (H, W) uint8 boolean-style mask: 1 = newly appeared water, 0 = not new.
    """
    recent_score = compute_persistence_score(recent_stack)
    baseline_score = compute_persistence_score(baseline_stack)

    # Treat NaN baseline as 0 (no prior water data → assume dry)
    baseline_score = np.where(np.isnan(baseline_score), 0.0, baseline_score)
    recent_score = np.where(np.isnan(recent_score), 0.0, recent_score)

    new_water = (recent_score >= recent_thresh) & (baseline_score < baseline_thresh)
    return new_water.astype(np.uint8)
