"""Sentinel-2 L2A data fetching from Planetary Computer."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.warp import transform_bounds

from data.fetch import open_catalog
from config import SENTINEL2_COLLECTION, SENTINEL2_MAX_CLOUD, SENTINEL2_BANDS


def search_sentinel2(
    catalog,
    bbox: list[float],
    date_range: tuple[str, str],
    max_cloud: int = SENTINEL2_MAX_CLOUD,
) -> list[Any]:
    """Search for Sentinel-2 L2A items in the Planetary Computer catalog.

    Args:
        catalog:    Open pystac_client.Client instance.
        bbox:       [lon_min, lat_min, lon_max, lat_max]
        date_range: ("YYYY-MM-DD", "YYYY-MM-DD") start/end dates (inclusive).
        max_cloud:  Maximum allowed cloud cover percentage.

    Returns:
        List of STAC Items sorted by datetime ascending (oldest first).
    """
    search = catalog.search(
        collections=[SENTINEL2_COLLECTION],
        bbox=bbox,
        datetime=f"{date_range[0]}/{date_range[1]}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = list(search.items())
    # Sort ascending by acquisition date so time-series analysis is chronological
    items.sort(key=lambda it: it.datetime or datetime.min)
    print(
        f"Found {len(items)} Sentinel-2 item(s) for bbox {bbox} "
        f"between {date_range[0]} and {date_range[1]} "
        f"(cloud < {max_cloud}%)."
    )
    return items


def load_sentinel2_bands(
    item,
    bbox_wgs84: list[float] | None = None,
) -> dict[str, Any]:
    """Load Sentinel-2 bands needed for water detection from a STAC item.

    Reads:
      B03 (Green, 10 m), B04 (Red, 10 m), B08 (NIR, 10 m),
      B11 (SWIR1, 20 m — upsampled to 10 m), SCL (Scene Classification Layer).

    All bands are returned as float32 arrays normalised to [0, 1] reflectance
    (Sentinel-2 L2A DN / 10000).  SCL is returned as uint8 class codes.

    If bbox_wgs84 is provided the read is clipped to that bounding box,
    dramatically reducing memory usage and download time.

    Args:
        item:        A signed pystac.Item for a Sentinel-2 L2A scene.
        bbox_wgs84:  Optional [lon_min, lat_min, lon_max, lat_max] in WGS-84.
                     When supplied only the overlapping window is read.

    Returns:
        dict with keys:
            "green"     : (H, W) float32
            "red"       : (H, W) float32
            "nir"       : (H, W) float32
            "swir1"     : (H, W) float32  (resampled to 10 m)
            "scl"       : (H, W) uint8    (SCL class codes, resampled to 10 m)
            "transform" : affine.Affine   (10 m pixel transform, clipped)
            "crs"       : rasterio CRS
    """
    assets = item.assets

    def _window_for(src, bbox_wgs84):
        """Compute a rasterio Window for a given WGS-84 bbox in src's CRS."""
        if bbox_wgs84 is None:
            return None
        lon_min, lat_min, lon_max, lat_max = bbox_wgs84
        left, bottom, right, top = transform_bounds(
            "EPSG:4326", src.crs,
            lon_min, lat_min, lon_max, lat_max,
        )
        return window_from_bounds(left, bottom, right, top, src.transform)

    def _read_10m(band_key: str):
        href = assets[band_key].href
        with rasterio.open(href) as src:
            win = _window_for(src, bbox_wgs84)
            arr = src.read(1, window=win).astype(np.float32) / 10_000.0
            transform = src.window_transform(win) if win is not None else src.transform
            crs = src.crs
        return arr, transform, crs

    green, transform, crs = _read_10m("B03")
    red, _, _ = _read_10m("B04")
    nir, _, _ = _read_10m("B08")
    target_h, target_w = green.shape

    # SWIR1 is at 20 m — upsample to match 10 m grid.
    # Use [1] (list) so rasterio returns 3-D (bands, H, W); then [0] → (H, W).
    href_swir = assets["B11"].href
    with rasterio.open(href_swir) as src:
        win = _window_for(src, bbox_wgs84)
        swir1 = src.read(
            [1],
            window=win,
            out_shape=(1, target_h, target_w),
            resampling=Resampling.bilinear,
        )[0].astype(np.float32) / 10_000.0

    # SCL — native 20 m; upsample to 10 m with nearest-neighbour.
    href_scl = assets["SCL"].href
    with rasterio.open(href_scl) as src:
        win = _window_for(src, bbox_wgs84)
        scl = src.read(
            [1],
            window=win,
            out_shape=(1, target_h, target_w),
            resampling=Resampling.nearest,
        )[0].astype(np.uint8)

    return {
        "green": green,
        "red": red,
        "nir": nir,
        "swir1": swir1,
        "scl": scl,
        "transform": transform,
        "crs": crs,
    }
