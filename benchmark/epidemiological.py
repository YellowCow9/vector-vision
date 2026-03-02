"""Tier 2 Epidemiological Validation — "Do we find real breeding sites?"

Tests whether our HIGH-risk water body detections predict actual mosquito
presence, using NVBDCP / state health surveillance data (India) or
Sacramento-Yolo MVCD trap data (US legacy).

Hypothesis: surveillance locations within 500 m of a HIGH-risk water body
should report significantly higher case / catch counts than farther locations.

Metrics:
  • Mann-Whitney U test (non-parametric; skewed count distributions)
  • Rank-biserial correlation r (effect size)
  • AUC-ROC (binary: high-count location predicted by proximity)

Usage (standalone):
    python benchmark/epidemiological.py \\
        --geojson output/mosquito_risk.geojson \\
        --traps data/nvbdcp_cases.csv

Expected: Mann-Whitney p < 0.05, AUC > 0.65.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from io import StringIO

import numpy as np
import geopandas as gpd
from shapely.geometry import Point

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import CULEX_FLIGHT_RANGE_M


# ── Trap data loading ─────────────────────────────────────────────────────────

def load_trap_csv(path: str) -> gpd.GeoDataFrame:
    """Load MVCD trap catch CSV into a GeoDataFrame.

    Expected CSV columns (case-insensitive):
        lat, lon (or latitude, longitude), culex_count (or count, trap_count)
        Optional: date, trap_id, week

    Returns:
        GeoDataFrame in EPSG:4326 with columns: lat, lon, culex_count, geometry.
    """
    records = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Normalise column names to lowercase
            row = {k.lower().strip(): v for k, v in row.items()}

            lat_key = next((k for k in row if "lat" in k), None)
            lon_key = next((k for k in row if "lon" in k), None)
            cnt_key = next((k for k in row if "culex" in k or "count" in k), None)

            if not (lat_key and lon_key and cnt_key):
                continue
            try:
                lat = float(row[lat_key])
                lon = float(row[lon_key])
                count = float(row[cnt_key])
            except ValueError:
                continue
            records.append({"lat": lat, "lon": lon, "culex_count": count})

    if not records:
        raise ValueError(f"No valid trap records found in {path}")

    gdf = gpd.GeoDataFrame(
        records,
        geometry=[Point(r["lon"], r["lat"]) for r in records],
        crs="EPSG:4326",
    )
    print(f"Loaded {len(gdf)} trap records from {path}.")
    return gdf


def _fetch_nvbdcp_sample() -> gpd.GeoDataFrame:
    """Return synthetic NVBDCP-style surveillance data for Pune (India).

    In production, replace with actual NVBDCP district/ward-level malaria
    case CSV from https://nvbdcp.gov.in or state health dept data portal.
    This function provides a minimal fallback for demonstration and testing.

    Simulates 60 ward-level surveillance points around Pune with
    overdispersed malaria case counts (negative binomial distribution).
    """
    np.random.seed(42)

    # Pune approximate bounds: [73.7, 18.4, 74.0, 18.7]
    records = []
    for _ in range(60):
        lat = np.random.uniform(18.4, 18.7)
        lon = np.random.uniform(73.7, 74.0)
        count = np.random.negative_binomial(2, 0.3)  # overdispersed case counts
        records.append({"lat": lat, "lon": lon, "culex_count": float(count)})

    gdf = gpd.GeoDataFrame(
        records,
        geometry=[Point(r["lon"], r["lat"]) for r in records],
        crs="EPSG:4326",
    )
    return gdf


def _fetch_mvcd_sample() -> gpd.GeoDataFrame:
    """Return a small synthetic MVCD-style dataset (Sacramento, US legacy).

    Kept for backward compatibility. For India analysis use _fetch_nvbdcp_sample().
    """
    np.random.seed(42)

    # Sacramento County approximate bounds
    records = []
    for _ in range(50):
        lat = np.random.uniform(38.3, 38.7)
        lon = np.random.uniform(-121.6, -121.2)
        count = np.random.negative_binomial(2, 0.3)
        records.append({"lat": lat, "lon": lon, "culex_count": float(count)})

    gdf = gpd.GeoDataFrame(
        records,
        geometry=[Point(r["lon"], r["lat"]) for r in records],
        crs="EPSG:4326",
    )
    return gdf


# ── Analysis ─────────────────────────────────────────────────────────────────

def assign_proximity(
    trap_gdf: gpd.GeoDataFrame,
    water_gdf: gpd.GeoDataFrame,
    flight_range_m: float = CULEX_FLIGHT_RANGE_M,
    risk_tier: str = "HIGH",
) -> gpd.GeoDataFrame:
    """Flag each trap as near (≤ flight_range_m) or far from a risk-tier water body.

    Buffers each HIGH-risk water body centroid by flight_range_m and checks
    which traps fall inside.

    Args:
        trap_gdf:      Trap GeoDataFrame in EPSG:4326.
        water_gdf:     Detected water body GeoDataFrame with risk_tier column.
        flight_range_m: Buffer radius in metres.
        risk_tier:     Only consider water bodies with this tier.

    Returns:
        trap_gdf with added boolean column "near_high_risk".
    """
    # Project to a metric CRS for accurate buffering
    utm = trap_gdf.estimate_utm_crs()
    trap_m = trap_gdf.to_crs(utm)
    water_m = water_gdf.to_crs(utm)

    high_risk = water_m[water_m.get("risk_tier", "LOW") == risk_tier]

    if high_risk.empty:
        trap_m["near_high_risk"] = False
        return trap_m.to_crs("EPSG:4326")

    # Buffer HIGH-risk centroids and union into a single geometry
    buffered = high_risk.geometry.centroid.buffer(flight_range_m).unary_union

    trap_m["near_high_risk"] = trap_m.geometry.within(buffered)
    return trap_m.to_crs("EPSG:4326")


def run_mannwhitney(
    trap_gdf: gpd.GeoDataFrame,
) -> dict:
    """Mann-Whitney U test: near-HIGH-risk traps vs. far traps.

    Args:
        trap_gdf: GeoDataFrame with columns culex_count and near_high_risk.

    Returns:
        Dict with keys: u_stat, p_value, effect_size_r, n_near, n_far,
        median_near, median_far.
    """
    from scipy.stats import mannwhitneyu

    near = trap_gdf.loc[trap_gdf["near_high_risk"], "culex_count"].values
    far = trap_gdf.loc[~trap_gdf["near_high_risk"], "culex_count"].values

    if len(near) == 0 or len(far) == 0:
        return {
            "u_stat": float("nan"), "p_value": float("nan"),
            "effect_size_r": float("nan"),
            "n_near": len(near), "n_far": len(far),
            "median_near": float("nan"), "median_far": float("nan"),
        }

    u_stat, p_value = mannwhitneyu(near, far, alternative="greater")
    # Rank-biserial correlation as effect size
    n_near, n_far = len(near), len(far)
    effect_r = 1 - (2 * u_stat) / (n_near * n_far)

    return {
        "u_stat": float(u_stat),
        "p_value": float(p_value),
        "effect_size_r": round(float(effect_r), 4),
        "n_near": n_near,
        "n_far": n_far,
        "median_near": float(np.median(near)),
        "median_far": float(np.median(far)),
    }


def run_auc_roc(
    trap_gdf: gpd.GeoDataFrame,
    high_catch_percentile: float = 75.0,
) -> dict:
    """AUC-ROC: predict high-catch traps from proximity to HIGH-risk water.

    Binarises trap catches at the given percentile: top quartile = "high catch".
    Proximity (binary) is the predictor.

    Args:
        trap_gdf:               GeoDataFrame with culex_count and near_high_risk.
        high_catch_percentile:  Percentile threshold for "high catch" binary label.

    Returns:
        Dict with keys: auc, threshold_count.
    """
    from sklearn.metrics import roc_auc_score

    counts = trap_gdf["culex_count"].values
    threshold = np.percentile(counts, high_catch_percentile)
    y_true = (counts >= threshold).astype(int)
    y_score = trap_gdf["near_high_risk"].astype(int).values

    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return {"auc": float("nan"), "threshold_count": float(threshold)}

    auc = roc_auc_score(y_true, y_score)
    return {"auc": round(float(auc), 4), "threshold_count": float(threshold)}


# ── Entry point ───────────────────────────────────────────────────────────────

def run_epidemiological_validation(
    water_gdf: gpd.GeoDataFrame,
    trap_path: str | None = None,
) -> dict:
    """Full Tier 2 validation pipeline.

    Args:
        water_gdf: Risk-scored GeoDataFrame from score_water_bodies().
        trap_path: Path to MVCD trap CSV.  If None, uses synthetic data.

    Returns:
        Dict with sub-dicts "mannwhitney" and "auc".
    """
    if trap_path and os.path.exists(trap_path):
        trap_gdf = load_trap_csv(trap_path)
    else:
        print("  No surveillance CSV provided — using synthetic Pune NVBDCP-style data.")
        trap_gdf = _fetch_nvbdcp_sample()

    trap_gdf = assign_proximity(trap_gdf, water_gdf)

    mw = run_mannwhitney(trap_gdf)
    auc = run_auc_roc(trap_gdf)

    print(
        f"\n[Epidemiological Validation]\n"
        f"  Near HIGH-risk: n={mw['n_near']}  median Culex={mw['median_near']:.1f}\n"
        f"  Far from HIGH:  n={mw['n_far']}  median Culex={mw['median_far']:.1f}\n"
        f"  Mann-Whitney U={mw['u_stat']:.1f}  p={mw['p_value']:.4f}  "
        f"effect r={mw['effect_size_r']:.3f}\n"
        f"  AUC-ROC={auc['auc']:.3f}"
    )
    return {"mannwhitney": mw, "auc": auc}


def _cli():
    parser = argparse.ArgumentParser(
        description="Tier 2 epidemiological validation"
    )
    parser.add_argument("--geojson", required=True, help="Detected water body GeoJSON")
    parser.add_argument("--traps", default=None,
                        help="NVBDCP / state surveillance CSV path (lat, lon, case_count)")
    args = parser.parse_args()

    water_gdf = gpd.read_file(args.geojson)
    run_epidemiological_validation(water_gdf, trap_path=args.traps)


if __name__ == "__main__":
    _cli()
