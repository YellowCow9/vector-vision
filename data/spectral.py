"""Spectral index computation utilities."""

import numpy as np


def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    Normalized Difference Vegetation Index.
    NDVI = (NIR - Red) / (NIR + Red)

    Interpretation:
      NDVI < -0.25  →  open water / pool
      NDVI ~  0.0   →  bare soil / pavement
      NDVI >  0.2   →  vegetation
    """
    return (nir - red) / (nir + red + 1e-10)


def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    Normalized Difference Water Index (McFeeters 1996).
    NDWI = (Green - NIR) / (Green + NIR)

    Interpretation:
      NDWI > 0  →  open water body
      NDWI < 0  →  vegetation / soil
    """
    return (green - nir) / (green + nir + 1e-10)


def normalize_band(band: np.ndarray) -> np.ndarray:
    """Min-max normalize a single band array to [0, 1]."""
    b_min, b_max = band.min(), band.max()
    if b_max - b_min < 1e-10:
        return np.zeros_like(band, dtype=np.float32)
    return ((band - b_min) / (b_max - b_min)).astype(np.float32)
