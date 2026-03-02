"""NDWI-based water body pre-filter to reduce Gemini API calls.

Tiles without any water signature are skipped before sending to Gemini,
reducing API calls by ~80-90% on typical suburban NAIP scenes.
"""

import numpy as np

from config import NDWI_THRESHOLD, NDVI_DIR


def tile_has_water(ndvi_path: str = None, *, green: np.ndarray = None, nir: np.ndarray = None) -> bool:
    """
    Return True if a tile likely contains a water body.

    Accepts either:
      - ndvi_path: path to a saved NDVI .npy file (uses NDVI < -0.25 as proxy)
      - green + nir arrays: computes NDWI directly

    The NDVI proxy is used when only NDVI chips are available, since pools
    show strong negative NDVI values identical to open water.
    """
    if green is not None and nir is not None:
        from data.spectral import compute_ndwi
        ndwi = compute_ndwi(green, nir)
        return bool((ndwi > NDWI_THRESHOLD).any())

    if ndvi_path is not None:
        ndvi = np.load(ndvi_path)
        return bool((ndvi < -0.25).any())

    raise ValueError("Provide either (green, nir) arrays or an ndvi_path.")


def filter_tile_ids(tile_ids: list, ndvi_dir: str = NDVI_DIR) -> list:
    """
    Return only tile IDs that pass the water pre-filter.

    Tiles without any water-like pixels are unlikely to contain pools
    and are excluded before Gemini API calls.
    """
    passing = []
    for tid in tile_ids:
        path = f"{ndvi_dir}/tile_{tid}.npy"
        if tile_has_water(ndvi_path=path):
            passing.append(tid)

    reduction = 100.0 * (1 - len(passing) / max(len(tile_ids), 1))
    print(
        f"Pre-filter: {len(passing)}/{len(tile_ids)} tiles passed "
        f"({reduction:.1f}% reduction in API calls)."
    )
    return passing
