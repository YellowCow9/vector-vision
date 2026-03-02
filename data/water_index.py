"""Water spectral index computation for Sentinel-2 imagery."""

from __future__ import annotations

import numpy as np

from config import MNDWI_THRESHOLD

# SCL classes that indicate cloud / shadow / snow — mask these out
_CLOUD_SHADOW_CLASSES = {8, 9, 10, 11}

# SCL class 6 = water — always keep regardless of index value
_SCL_WATER_CLASS = 6


def compute_mndwi(green: np.ndarray, swir1: np.ndarray) -> np.ndarray:
    """Modified Normalised Difference Water Index (Xu 2006).

    MNDWI = (Green - SWIR1) / (Green + SWIR1)

    Interpretation:
      MNDWI > 0.0  →  open water (strict)
      MNDWI > -0.1 →  probable water / wet surface (loose)
      MNDWI < 0.0  →  vegetation, soil, or built-up

    SWIR is highly absorbed by water and highly reflected by buildings and
    dry soil, so MNDWI rejects built-up false-positives that fool NDWI.

    Args:
        green: (H, W) float32 surface reflectance (Sentinel-2 B03).
        swir1: (H, W) float32 surface reflectance (Sentinel-2 B11, 10 m grid).

    Returns:
        (H, W) float32 MNDWI values in [-1, 1].  NaN pixels are preserved.
    """
    denom = green + swir1
    # Avoid division by zero; result is NaN where both bands are zero
    with np.errstate(invalid="ignore", divide="ignore"):
        mndwi = np.where(denom > 1e-10, (green - swir1) / denom, np.nan)
    return mndwi.astype(np.float32)


def apply_cloud_mask(arr: np.ndarray, scl: np.ndarray) -> np.ndarray:
    """Set cloud / cloud-shadow pixels to NaN.

    SCL classes 8 (cloud medium prob), 9 (cloud high prob), 10 (thin cirrus),
    and 11 (snow/ice) are masked.  SCL class 6 (water) is always preserved —
    the SCL classifier may mark clear water as cloud-free even when the MNDWI
    is borderline, so we never mask confirmed-water pixels.

    Args:
        arr: (H, W) float32 array to mask (e.g. MNDWI).
        scl: (H, W) uint8 Scene Classification Layer codes.

    Returns:
        Copy of arr with cloud/shadow pixels replaced by NaN.
    """
    out = arr.copy()
    cloud_mask = np.isin(scl, list(_CLOUD_SHADOW_CLASSES))
    water_confirmed = scl == _SCL_WATER_CLASS
    # Mask cloud pixels but restore confirmed-water pixels
    mask = cloud_mask & ~water_confirmed
    out[mask] = np.nan
    return out


def binary_water_mask(
    mndwi: np.ndarray,
    scl: np.ndarray,
    threshold: float = MNDWI_THRESHOLD,
) -> np.ndarray:
    """Derive a binary water presence mask from MNDWI and SCL.

    A pixel is classified as water if EITHER:
      - MNDWI > threshold  (spectral detection), OR
      - SCL == 6           (classifier-confirmed water)
    and it is NOT a cloud/shadow pixel.

    Args:
        mndwi:     (H, W) float32 MNDWI array (may contain NaN for clouds).
        scl:       (H, W) uint8 SCL codes.
        threshold: MNDWI value above which a pixel is water.

    Returns:
        (H, W) uint8 binary mask: 1 = water, 0 = non-water.
        Pixels that are NaN in mndwi AND not SCL water are 0.
    """
    spectral_water = np.where(np.isnan(mndwi), False, mndwi > threshold)
    scl_water = scl == _SCL_WATER_CLASS
    cloud = np.isin(scl, list(_CLOUD_SHADOW_CLASSES))

    water = (spectral_water | scl_water) & ~cloud
    return water.astype(np.uint8)
