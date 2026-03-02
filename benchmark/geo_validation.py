"""Tier 1 Geospatial Validation — "Are we finding real water?"

Compares our detected water body centroids against authoritative ground-truth
water body datasets:
  • NHD  (National Hydrography Dataset — USGS vector polygons)
  • NLCD (National Land Cover Database — 30 m raster, class 11 = open water)
  • OSM  (OpenStreetMap water polygons via osmnx)

Usage (standalone):
    python benchmark/geo_validation.py --bbox "-121.6,38.4,-121.4,38.6"

Expected precision > 0.75 for water bodies ≥ 400 m².
"""

from __future__ import annotations

import argparse
import sys
import os

import numpy as np
import geopandas as gpd

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import (
    CENTROID_TOLERANCE_M,
    SENTINEL2_COLLECTION,
    SENTINEL2_MAX_CLOUD,
    MNDWI_THRESHOLD,
)
from metrics.fair_benchmark import match_centroids


# ── Ground-truth loaders ─────────────────────────────────────────────────────

def load_osm_water(bbox: list[float]) -> gpd.GeoDataFrame:
    """Fetch OSM water polygons for a bounding box via osmnx.

    Tags queried: natural=water, waterway=* (rivers, canals, drains).

    Args:
        bbox: [lon_min, lat_min, lon_max, lat_max]

    Returns:
        GeoDataFrame in EPSG:4326, or empty GDF if osmnx is unavailable.
    """
    try:
        import osmnx as ox
    except ImportError:
        print("  osmnx not installed — skipping OSM ground truth.")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    try:
        water = ox.features_from_bbox(
            bbox=bbox,  # osmnx 2.x: (left, bottom, right, top) = (W, S, E, N)
            tags={"natural": "water", "waterway": True},
        )
        water = water[water.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        return water.to_crs("EPSG:4326")[["geometry"]].reset_index(drop=True)
    except Exception as exc:
        print(f"  OSM fetch failed: {exc}")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")


def load_nhd_water(bbox: list[float]) -> gpd.GeoDataFrame:
    """Fetch NHD water body polygons from the USGS WFS endpoint.

    Queries NHDPlus HR WFS for NHDWaterbody features (lakes, ponds, reservoirs).

    Args:
        bbox: [lon_min, lat_min, lon_max, lat_max]

    Returns:
        GeoDataFrame in EPSG:4326, or empty GDF on network failure.
    """
    try:
        import requests
    except ImportError:
        print("  requests not installed — skipping NHD ground truth.")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    lon_min, lat_min, lon_max, lat_max = bbox
    # NHD Plus HR REST query endpoint (more reliable than WFS for bounding boxes)
    bbox_str = f"{lon_min},{lat_min},{lon_max},{lat_max}"
    url = (
        "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer/1/query"
        f"?geometry={bbox_str}"
        "&geometryType=esriGeometryEnvelope"
        "&inSR=4326"
        "&spatialRel=esriSpatialRelIntersects"
        "&outFields=*"
        "&f=geojson"
        "&resultRecordCount=5000"
    )
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        gdf = gpd.read_file(resp.text, driver="GeoJSON")
        return gdf.to_crs("EPSG:4326")[["geometry"]].reset_index(drop=True)
    except Exception as exc:
        print(f"  NHD WFS fetch failed: {exc}")
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")


def _gdf_centroids(gdf: gpd.GeoDataFrame) -> list[tuple[float, float]]:
    """Return (lat, lon) centroid tuples for all geometries in a GeoDataFrame."""
    centroids = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        c = geom.centroid
        centroids.append((c.y, c.x))  # (lat, lon)
    return centroids


def _pred_centroids_from_gdf(gdf: gpd.GeoDataFrame) -> list[tuple[float, float]]:
    """Return (lat, lon) centroids of detected water body polygons."""
    wgs = gdf.to_crs("EPSG:4326") if gdf.crs and gdf.crs.to_epsg() != 4326 else gdf
    return _gdf_centroids(wgs)


# ── Metric computation ───────────────────────────────────────────────────────

def _latlon_to_metres(
    gt: list[tuple[float, float]],
    pred: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Convert lat/lon centroid lists to approximate metric coordinates.

    Uses a simple equirectangular projection centred on the mean lat/lon.
    Suitable for small areas (≤ a few degrees).
    """
    all_pts = gt + pred
    if not all_pts:
        return [], []
    mean_lat = np.mean([p[0] for p in all_pts])
    lat_m = 111_320.0  # metres per degree latitude (approximately constant)
    lon_m = 111_320.0 * np.cos(np.radians(mean_lat))

    def _convert(pts):
        return [(lat * lat_m, lon * lon_m) for lat, lon in pts]

    return _convert(gt), _convert(pred)


def evaluate_geo_validation(
    pred_gdf: gpd.GeoDataFrame,
    gt_gdf: gpd.GeoDataFrame,
    tolerance_m: float = CENTROID_TOLERANCE_M,
) -> dict:
    """Compare detected water bodies against a reference dataset.

    Primary metric: **spatial overlap precision / recall**.
      Precision = fraction of our detected bodies that intersect ≥1 GT polygon.
      Recall    = fraction of GT polygons that are intersected by ≥1 detection.

    Centroid matching (from fair_benchmark) is also computed for reference
    but is less appropriate for multi-scale water body comparison.

    Args:
        pred_gdf:    GeoDataFrame of our detected water bodies.
        gt_gdf:      GeoDataFrame of reference water bodies (NHD / OSM / NLCD).
        tolerance_m: Centroid match radius in metres (for secondary metric).

    Returns:
        Dict with primary spatial-overlap metrics + centroid F1 metrics.
    """
    # Project to a common metric CRS
    try:
        utm = pred_gdf.estimate_utm_crs()
    except Exception:
        utm = "EPSG:32610"
    pred_m = pred_gdf.to_crs(utm)
    gt_m_gdf = gt_gdf.to_crs(utm)

    # ── Spatial overlap precision ──────────────────────────────────────────
    # Precision: how many of our detections overlap a reference polygon?
    joined_pred = gpd.sjoin(
        pred_m[["geometry"]],
        gt_m_gdf[["geometry"]],
        how="left", predicate="intersects",
    )
    # A detection is "confirmed" if it has at least one GT match
    confirmed_pred = joined_pred["index_right"].notna().groupby(level=0).any()
    n_confirmed = int(confirmed_pred.sum())
    n_pred = len(pred_m)
    spatial_precision = n_confirmed / n_pred if n_pred > 0 else 0.0

    # Recall: how many GT polygons are intersected by ≥1 detection?
    joined_gt = gpd.sjoin(
        gt_m_gdf[["geometry"]],
        pred_m[["geometry"]],
        how="left", predicate="intersects",
    )
    confirmed_gt = joined_gt["index_right"].notna().groupby(level=0).any()
    n_confirmed_gt = int(confirmed_gt.sum())
    n_gt = len(gt_m_gdf)
    spatial_recall = n_confirmed_gt / n_gt if n_gt > 0 else 0.0

    spatial_f1 = (
        2 * spatial_precision * spatial_recall
        / (spatial_precision + spatial_recall + 1e-10)
    )

    # ── Centroid matching (secondary) ─────────────────────────────────────
    pred_ll = _pred_centroids_from_gdf(pred_gdf)
    gt_ll = _gdf_centroids(gt_gdf.to_crs("EPSG:4326") if gt_gdf.crs else gt_gdf)
    gt_pts, pred_pts = _latlon_to_metres(gt_ll, pred_ll)
    tp_c, fp_c, fn_c = match_centroids(gt_pts, pred_pts, tolerance=tolerance_m)

    return {
        # Primary: spatial overlap
        "spatial_precision": round(spatial_precision, 4),
        "spatial_recall": round(spatial_recall, 4),
        "spatial_f1": round(spatial_f1, 4),
        "n_confirmed_pred": n_confirmed,
        "n_pred": n_pred,
        "n_gt": n_gt,
        "n_confirmed_gt": n_confirmed_gt,
        # Secondary: centroid matching
        "centroid_tp": tp_c, "centroid_fp": fp_c, "centroid_fn": fn_c,
        "centroid_precision": round(tp_c / (tp_c + fp_c + 1e-10), 4),
        "centroid_recall": round(tp_c / (tp_c + fn_c + 1e-10), 4),
    }


# ── Pipeline integration ──────────────────────────────────────────────────────

def run_geo_validation(
    pred_gdf: gpd.GeoDataFrame,
    bbox: list[float],
    use_osm: bool = True,
    use_nhd: bool = True,
) -> dict:
    """Run Tier 1 geospatial validation against OSM + NHD ground truth.

    Args:
        pred_gdf: Our detected water body GeoDataFrame.
        bbox:     [lon_min, lat_min, lon_max, lat_max] of the analysis region.
        use_osm:  Whether to include OSM water as ground truth.
        use_nhd:  Whether to include NHD water bodies as ground truth.

    Returns:
        Dict mapping source name → metric dict.
    """
    results = {}

    if use_osm:
        print("Loading OSM water polygons...")
        osm_gdf = load_osm_water(bbox)
        print(f"  OSM water bodies: {len(osm_gdf)}")
        if len(osm_gdf) > 0:
            results["osm"] = evaluate_geo_validation(pred_gdf, osm_gdf)

    if use_nhd:
        print("Loading NHD water polygons...")
        nhd_gdf = load_nhd_water(bbox)
        print(f"  NHD water bodies: {len(nhd_gdf)}")
        if len(nhd_gdf) > 0:
            results["nhd"] = evaluate_geo_validation(pred_gdf, nhd_gdf)

    for source, metrics in results.items():
        print(
            f"\n[{source.upper()}] "
            f"Spatial Precision={metrics['spatial_precision']:.3f}  "
            f"Recall={metrics['spatial_recall']:.3f}  F1={metrics['spatial_f1']:.3f}  "
            f"({metrics['n_confirmed_pred']}/{metrics['n_pred']} detections confirmed  "
            f"{metrics['n_confirmed_gt']}/{metrics['n_gt']} GT bodies covered)"
        )

    return results


# ── CLI entry point ───────────────────────────────────────────────────────────

def _cli():
    parser = argparse.ArgumentParser(
        description="Tier 1 geo validation: compare detected water vs NHD/OSM"
    )
    parser.add_argument(
        "--geojson", required=True,
        help="Path to detected water body GeoJSON (from write_geojson())"
    )
    parser.add_argument(
        "--bbox", required=True,
        help="Bounding box 'lon_min,lat_min,lon_max,lat_max'"
    )
    parser.add_argument("--no-osm", action="store_true", help="Skip OSM ground truth")
    parser.add_argument("--no-nhd", action="store_true", help="Skip NHD ground truth")
    args = parser.parse_args()

    pred_gdf = gpd.read_file(args.geojson)
    bbox = [float(x) for x in args.bbox.split(",")]

    run_geo_validation(
        pred_gdf, bbox,
        use_osm=not args.no_osm,
        use_nhd=not args.no_nhd,
    )


if __name__ == "__main__":
    _cli()
