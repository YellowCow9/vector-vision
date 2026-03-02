"""Tiling and chip extraction from NAIP imagery."""

import os
import random

import numpy as np
import rasterio
from rasterio.windows import Window
from skimage import measure

from config import (
    TILE_SIZE, STRIDE, TILE_LIMIT,
    NDVI_THRESHOLD, POOL_AREA_MIN, POOL_AREA_MAX, POOL_CIRCULARITY_MIN,
    IMAGES_DIR, NDVI_DIR, MASKS_DIR, RGB_DIR,
)
from data.spectral import compute_ndvi, normalize_band


def get_tiles(width: int, height: int, tile_size: int = TILE_SIZE, stride: int = STRIDE):
    """Generate rasterio Window objects covering the full image extent."""
    for y in range(0, height - tile_size + 1, stride):
        for x in range(0, width - tile_size + 1, stride):
            yield Window(x, y, tile_size, tile_size)


def geometry_guard(ndvi: np.ndarray) -> np.ndarray:
    """
    Generate a binary pseudo-label mask for pool-like regions.

    Filters connected components by:
      - NDVI < NDVI_THRESHOLD  (water/pool spectral signature)
      - Area in [POOL_AREA_MIN, POOL_AREA_MAX] pixels
      - Circularity > POOL_CIRCULARITY_MIN  (roughly rectangular/circular)

    Returns a (H, W) binary uint8 array.
    """
    water_mask = (ndvi < NDVI_THRESHOLD).astype(np.uint8)
    labels = measure.label(water_mask)
    final_mask = np.zeros_like(water_mask)

    for prop in measure.regionprops(labels):
        if POOL_AREA_MIN < prop.area < POOL_AREA_MAX:
            circularity = (4 * np.pi * prop.area) / (prop.perimeter ** 2 + 1e-10)
            if circularity > POOL_CIRCULARITY_MIN:
                final_mask[labels == prop.label] = 1

    return final_mask


def harvest_chips(signed_url: str, limit: int = TILE_LIMIT, shuffle: bool = True) -> int:
    """
    Tile a NAIP scene and save chips to disk.

    Per tile, saves:
      chips/images/tile_{i}.npy   — (4, H, W) float32 in [0,1]  (R, G, B, NIR)
      chips/ndvi/tile_{i}.npy     — (H, W) float32 NDVI values
      chips/masks/tile_{i}_mask.npy — (H, W) uint8 binary pseudo-label
      chips/rgb/tile_{i}.npy      — (H, W, 3) uint8 RGB for Gemini API

    Returns the number of tiles saved.
    """
    for d in [IMAGES_DIR, NDVI_DIR, MASKS_DIR, RGB_DIR]:
        os.makedirs(d, exist_ok=True)

    with rasterio.open(signed_url) as src:
        tiles = list(get_tiles(src.width, src.height))
        if shuffle:
            random.shuffle(tiles)

        saved = 0
        for i, window in enumerate(tiles):
            if i >= limit:
                break

            # NAIP band order: R=1, G=2, B=3, NIR=4
            red   = src.read(1, window=window).astype(np.float32)
            green = src.read(2, window=window).astype(np.float32)
            blue  = src.read(3, window=window).astype(np.float32)
            nir   = src.read(4, window=window).astype(np.float32)

            r_n   = normalize_band(red)
            g_n   = normalize_band(green)
            b_n   = normalize_band(blue)
            nir_n = normalize_band(nir)

            # 4-channel image for U-Net: shape (4, H, W)
            img4 = np.stack([r_n, g_n, b_n, nir_n], axis=0)
            np.save(f"{IMAGES_DIR}/tile_{i}.npy", img4)

            # NDVI (uses raw DN values for ratio accuracy)
            ndvi = compute_ndvi(red, nir)
            np.save(f"{NDVI_DIR}/tile_{i}.npy", ndvi)

            # Geometry Guard pseudo-label mask
            mask = geometry_guard(ndvi)
            np.save(f"{MASKS_DIR}/tile_{i}_mask.npy", mask)

            # RGB uint8 for Gemini: shape (H, W, 3)
            rgb = np.stack([
                (r_n * 255).astype(np.uint8),
                (g_n * 255).astype(np.uint8),
                (b_n * 255).astype(np.uint8),
            ], axis=-1)
            np.save(f"{RGB_DIR}/tile_{i}.npy", rgb)

            saved += 1
            if i % 50 == 0:
                print(f"  Processed tile {i}/{limit}...")

    print(f"Harvest complete. {saved} tiles saved.")
    return saved
