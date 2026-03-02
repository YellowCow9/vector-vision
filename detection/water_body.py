"""Water body extraction from Sentinel-2 MNDWI rasters."""

from __future__ import annotations

import numpy as np
import geopandas as gpd
from rasterio.features import shapes
from shapely.geometry import shape
from skimage import measure

from config import (
    MNDWI_THRESHOLD,
    WATER_MIN_AREA_M2,
    WATER_MAX_AREA_M2,
    SENTINEL2_RESOLUTION,
)
from data.water_index import binary_water_mask

# Pixel area in m² (10 m × 10 m = 100 m²)
_PX_AREA_M2 = SENTINEL2_RESOLUTION ** 2

# Minimum area in pixels: 400 m² / 100 m²/px = 4 px
_MIN_AREA_PX = max(1, int(WATER_MIN_AREA_M2 / _PX_AREA_M2))
_MAX_AREA_PX = int(WATER_MAX_AREA_M2 / _PX_AREA_M2)


def detect_water_bodies(
    mndwi: np.ndarray,
    scl: np.ndarray,
    mndwi_thresh: float = MNDWI_THRESHOLD,
    min_area_px: int = _MIN_AREA_PX,
) -> np.ndarray:
    """Label connected water-body regions in a Sentinel-2 scene.

    No circularity filter is applied — drainage ditches and canals are valid
    Culex breeding sites but are highly elongated (low circularity).

    Args:
        mndwi:        (H, W) float32 MNDWI array.
        scl:          (H, W) uint8 Scene Classification Layer.
        mndwi_thresh: Pixels above this value are classified as water.
        min_area_px:  Minimum connected-component size (pixels) to keep.

    Returns:
        (H, W) int32 label array.  Background = 0.  Each water body has a
        unique positive integer label.  Components below min_area_px are set
        back to 0.
    """
    water = binary_water_mask(mndwi, scl, threshold=mndwi_thresh)
    labels = measure.label(water, connectivity=2)

    # Remove undersized blobs
    for prop in measure.regionprops(labels):
        if prop.area < min_area_px:
            labels[labels == prop.label] = 0

    # Re-label after removal so labels are contiguous
    labels = measure.label(labels > 0, connectivity=2)
    return labels.astype(np.int32)


def classify_shape(prop) -> str:
    """Classify a regionprop as 'compact' (pond/lake) or 'linear' (ditch/canal).

    Uses eccentricity of the equivalent ellipse:
      eccentricity < 0.85 → roughly circular / blobby → "compact"
      eccentricity ≥ 0.85 → highly elongated → "linear"

    Both types are valid mosquito breeding habitats; linear features (ditches,
    canals) often have slower flow and accumulate organic matter.

    Args:
        prop: skimage.measure.RegionProperties object.

    Returns:
        "compact" or "linear"
    """
    return "linear" if prop.eccentricity >= 0.85 else "compact"


def water_body_polygons(
    labels: np.ndarray,
    transform,
    crs,
) -> gpd.GeoDataFrame:
    """Convert a labelled raster to a GeoDataFrame of water body polygons.

    Uses rasterio.features.shapes() for raster-to-vector conversion, then
    dissolves by label so each water body is one polygon.

    Args:
        labels:    (H, W) int32 label array (0 = background).
        transform: Affine transform mapping pixel coords to CRS coords.
        crs:       Coordinate reference system of the raster.

    Returns:
        GeoDataFrame with columns:
            label       int    — unique water body ID
            area_m2     float  — area in square metres
            shape_type  str    — "compact" or "linear"
            geometry    Polygon
        Indexed 0…N.  CRS matches the input raster.
    """
    if labels.max() == 0:
        return gpd.GeoDataFrame(
            columns=["label", "area_m2", "shape_type", "geometry"],
            geometry="geometry",
            crs=crs,
        )

    # rasterio.features.shapes yields (geojson_geometry, pixel_value) pairs
    mask = (labels > 0).astype(np.uint8)
    geom_val_pairs = list(
        shapes(labels.astype(np.int32), mask=mask, transform=transform)
    )

    records = []
    for geom_dict, label_val in geom_val_pairs:
        if label_val == 0:
            continue
        poly = shape(geom_dict)
        records.append({"label": int(label_val), "geometry": poly})

    if not records:
        return gpd.GeoDataFrame(
            columns=["label", "area_m2", "shape_type", "geometry"],
            geometry="geometry",
            crs=crs,
        )

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)

    # Dissolve polygon fragments that share the same label (rasterio.features.shapes
    # can return multiple ring polygons per connected component when holes exist).
    gdf = gdf.dissolve(by="label", as_index=False)

    # Compute area and shape type from regionprops (avoids CRS area distortion
    # for the shape_type classification which only needs relative dimensions)
    props_by_label = {
        prop.label: prop for prop in measure.regionprops(labels)
    }

    def _area_m2(lbl: int) -> float:
        prop = props_by_label.get(lbl)
        return float(prop.area) * _PX_AREA_M2 if prop else 0.0

    def _shape(lbl: int) -> str:
        prop = props_by_label.get(lbl)
        return classify_shape(prop) if prop else "compact"

    gdf["area_m2"] = gdf["label"].apply(_area_m2)
    gdf["shape_type"] = gdf["label"].apply(_shape)

    # Drop oversized bodies (large lakes — not actionable for vector control)
    gdf = gdf[gdf["area_m2"] <= WATER_MAX_AREA_M2].copy()
    gdf = gdf.reset_index(drop=True)
    return gdf
