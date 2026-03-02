"""Tier 3 Temporal Validation — "Do we give useful lead time?"

Tests whether newly-detected water area precedes malaria / Japanese Encephalitis
case surges by 2–4 weeks (consistent with Anopheles/Culex lifecycle + reporting lag).

Data sources:
  • Sentinel-2 archive (2017–present) — new_water_area per week
  • NVBDCP / state health dept — district-level malaria or JE case counts by week

Usage (standalone):
    python benchmark/temporal_correlation.py \\
        --new-water-csv data/new_water_weekly.csv \\
        --disease-csv data/nvbdcp_malaria_weekly.csv

Expected: Pearson/Spearman r > 0.5 at 2–4 week lag.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ── Data loading ──────────────────────────────────────────────────────────────

def load_weekly_series(path: str, date_col: str, value_col: str) -> dict[datetime, float]:
    """Load a weekly time series from a two-column CSV.

    Args:
        path:      CSV file path.
        date_col:  Column name for ISO-format dates (YYYY-MM-DD or YYYY-Www).
        value_col: Column name for numeric values.

    Returns:
        Dict mapping datetime (start of week) → float value.
    """
    series: dict[datetime, float] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            date_str = row[date_col].strip()
            try:
                # Try ISO date first, then ISO week format
                try:
                    dt = datetime.strptime(date_str, "%Y-%m-%d")
                except ValueError:
                    dt = datetime.strptime(date_str + "-1", "%G-W%V-%u")
                series[dt] = float(row[value_col])
            except (ValueError, KeyError):
                continue
    return series


def _synthetic_series(n_weeks: int = 52 * 5) -> tuple[dict, dict]:
    """Generate synthetic new-water and malaria/JE case series for Pune.

    Models India post-monsoon seasonality:
      - New-water peaks at weeks 40–50 (Oct–Dec, post-monsoon trapped water)
      - Malaria/JE cases peak ~3 weeks after new-water appearance
    """
    np.random.seed(0)
    start = datetime(2019, 1, 7)
    water: dict[datetime, float] = {}
    disease: dict[datetime, float] = {}

    for i in range(n_weeks):
        dt = start + timedelta(weeks=i)
        week_of_year = dt.timetuple().tm_yday // 7
        # Post-monsoon peak: centred around week 43 (late October)
        # Also a smaller pre-monsoon peak around week 18 (May)
        post_monsoon = max(0.0, 5 * np.sin(2 * np.pi * (week_of_year - 35) / 52))
        pre_monsoon  = max(0.0, 2 * np.sin(2 * np.pi * (week_of_year - 10) / 52))
        w = post_monsoon + pre_monsoon + np.random.exponential(0.3)
        water[dt] = w
        # Malaria/JE cases with 3-week lag + reporting noise
        lag_dt = dt - timedelta(weeks=3)
        lag_w = water.get(lag_dt, 0.0)
        disease[dt] = max(0, lag_w * 2 + np.random.poisson(0.5))

    return water, disease


# ── Cross-correlation analysis ────────────────────────────────────────────────

def _align_series(
    s1: dict[datetime, float],
    s2: dict[datetime, float],
) -> tuple[np.ndarray, np.ndarray, list[datetime]]:
    """Align two weekly series to their shared date range.

    Returns arrays in chronological order, and the shared date list.
    """
    common_dates = sorted(set(s1) & set(s2))
    if not common_dates:
        return np.array([]), np.array([]), []
    a1 = np.array([s1[d] for d in common_dates], dtype=np.float64)
    a2 = np.array([s2[d] for d in common_dates], dtype=np.float64)
    return a1, a2, common_dates


def cross_correlate(
    water_series: dict[datetime, float],
    wnv_series: dict[datetime, float],
    max_lag_weeks: int = 8,
) -> dict:
    """Compute Pearson and Spearman correlations at various lags.

    Tests water-area lead times of 0–max_lag_weeks weeks ahead of WNV cases.
    A positive lag means water predicts WNV cases that many weeks later.

    Args:
        water_series:   Weekly new-water area (km²) keyed by datetime.
        wnv_series:     Weekly WNV human case count keyed by datetime.
        max_lag_weeks:  Maximum lead time to test.

    Returns:
        Dict with keys:
            lags         : list[int]    — tested lag values (weeks)
            pearson_r    : list[float]
            pearson_p    : list[float]
            spearman_r   : list[float]
            spearman_p   : list[float]
            best_lag     : int          — lag with highest |Pearson r|
            best_pearson : float
    """
    from scipy.stats import pearsonr, spearmanr

    lags = list(range(0, max_lag_weeks + 1))
    pearson_r, pearson_p = [], []
    spearman_r, spearman_p = [], []

    water_arr, wnv_arr, dates = _align_series(water_series, wnv_series)
    if len(dates) < 10:
        return {
            "lags": lags,
            "pearson_r": [float("nan")] * len(lags),
            "pearson_p": [float("nan")] * len(lags),
            "spearman_r": [float("nan")] * len(lags),
            "spearman_p": [float("nan")] * len(lags),
            "best_lag": 0,
            "best_pearson": float("nan"),
        }

    # Shift water series forward by lag (water at t → WNV at t+lag)
    for lag in lags:
        if lag == 0:
            w = water_arr
            c = wnv_arr
        else:
            w = water_arr[:-lag]
            c = wnv_arr[lag:]

        if len(w) < 5:
            pearson_r.append(float("nan"))
            pearson_p.append(float("nan"))
            spearman_r.append(float("nan"))
            spearman_p.append(float("nan"))
            continue

        pr, pp = pearsonr(w, c)
        sr, sp = spearmanr(w, c)
        pearson_r.append(round(float(pr), 4))
        pearson_p.append(round(float(pp), 4))
        spearman_r.append(round(float(sr), 4))
        spearman_p.append(round(float(sp), 4))

    valid_pr = [(abs(r), i) for i, r in enumerate(pearson_r) if r == r]  # exclude NaN
    best_lag_idx = max(valid_pr, key=lambda x: x[0])[1] if valid_pr else 0
    best_lag = lags[best_lag_idx]
    best_pr = pearson_r[best_lag_idx] if pearson_r else float("nan")

    return {
        "lags": lags,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "best_lag": best_lag,
        "best_pearson": best_pr,
    }


# ── Entry point ───────────────────────────────────────────────────────────────

def run_temporal_validation(
    water_csv: str | None = None,
    disease_csv: str | None = None,
    wnv_csv: str | None = None,  # legacy alias kept for backward compatibility
) -> dict:
    """Full Tier 3 temporal correlation analysis.

    Args:
        water_csv:   CSV with columns date, new_water_km2 (weekly new-water area).
        disease_csv: CSV with columns date, case_count (weekly malaria/JE cases).
        wnv_csv:     Legacy alias for disease_csv (Sacramento/WNV usage).

    Returns:
        cross-correlation result dict from cross_correlate().
    """
    # Support legacy wnv_csv parameter
    if disease_csv is None and wnv_csv is not None:
        disease_csv = wnv_csv

    if water_csv and os.path.exists(water_csv):
        water_series = load_weekly_series(water_csv, "date", "new_water_km2")
        print(f"Loaded {len(water_series)} water-area weeks from {water_csv}.")
    else:
        print("  No water CSV provided — using synthetic Pune post-monsoon data.")
        water_series, _ = _synthetic_series()

    if disease_csv and os.path.exists(disease_csv):
        # Try 'case_count' column first, fall back to 'wnv_cases' for legacy files
        try:
            disease_series = load_weekly_series(disease_csv, "date", "case_count")
        except (KeyError, StopIteration):
            disease_series = load_weekly_series(disease_csv, "date", "wnv_cases")
        print(f"Loaded {len(disease_series)} disease-case weeks from {disease_csv}.")
    else:
        print("  No disease CSV provided — using synthetic malaria/JE data.")
        _, disease_series = _synthetic_series()

    result = cross_correlate(water_series, disease_series)

    print("\n[Temporal Correlation — New Water Area → Malaria/JE Cases]")
    print(f"{'Lag (wk)':>10}  {'Pearson r':>10}  {'p':>8}  {'Spearman r':>12}  {'p':>8}")
    for i, lag in enumerate(result["lags"]):
        pr = result["pearson_r"][i]
        pp = result["pearson_p"][i]
        sr = result["spearman_r"][i]
        sp = result["spearman_p"][i]
        pr_s = f"{pr:.3f}" if pr == pr else "n/a"
        pp_s = f"{pp:.4f}" if pp == pp else "n/a"
        sr_s = f"{sr:.3f}" if sr == sr else "n/a"
        sp_s = f"{sp:.4f}" if sp == sp else "n/a"
        marker = " <<<" if lag == result["best_lag"] else ""
        print(f"{lag:>10}  {pr_s:>10}  {pp_s:>8}  {sr_s:>12}  {sp_s:>8}{marker}")

    print(
        f"\nBest lag: {result['best_lag']} weeks  "
        f"Pearson r = {result['best_pearson']:.3f}"
    )
    return result


def _cli():
    parser = argparse.ArgumentParser(
        description="Tier 3 temporal correlation: new water vs WNV cases"
    )
    parser.add_argument("--new-water-csv", default=None,
                        help="Weekly new-water area CSV (columns: date, new_water_km2)")
    parser.add_argument("--disease-csv", default=None,
                        help="Weekly malaria/JE case CSV (columns: date, case_count)")
    parser.add_argument("--wnv-csv", default=None,
                        help="Legacy alias for --disease-csv (Sacramento WNV data)")
    parser.add_argument("--max-lag", type=int, default=8,
                        help="Maximum lag in weeks to test (default: 8)")
    args = parser.parse_args()

    run_temporal_validation(
        water_csv=args.new_water_csv,
        disease_csv=args.disease_csv,
        wnv_csv=args.wnv_csv,
    )


if __name__ == "__main__":
    _cli()
