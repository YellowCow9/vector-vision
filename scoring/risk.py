"""India-specific Anopheles mosquito breeding risk scoring (Pune focus).

Replaces the Sacramento/Culex binary tier scoring with a calibrated continuous
score for malaria (Anopheles) detection in Pune's peri-urban landscape.

Risk Score S ∈ [0, 100]
────────────────────────────────────────────────────────────────────────────
S = 100 × (
    0.35 × pop_proximity(centroid)        # Who is at risk?
  + 0.30 × temporal_risk(is_new, phase)   # When is the water present?
  + 0.20 × persistence_quality(pers)      # How stable is the breeding site?
  + 0.10 × size_factor(area_m2)           # How large is the habitat?
  + 0.05 × water_clarity(ndvi)            # Is it Anopheles-preferred clean water?
)

Risk tier thresholds (calibrate once Pune field data is available):
    S ≥ 65  → HIGH    (priority field inspection)
    35 ≤ S < 65 → MEDIUM
    S < 35  → LOW

Monsoon phases (Pune) and temporal risk weights:
    post_monsoon   (Oct–Dec): 1.00  ← highest risk: trapped water post-recession
    pre_monsoon    (Apr–May): 0.85  ← residual stagnant water, high Anopheles activity
    dry            (Jan–Mar): 0.70  ← less common but still actionable
    active_monsoon (Jun–Sep): 0.40  ← lots of new water, most drains quickly

Water clarity interpretation (Anopheles-specific):
    Anopheles prefers open, sunlit, low-vegetation water.
    INVERTED relative to old Sacramento Culex scoring where high NDVI = risk.
    Low NDVI inside body → higher clarity score → higher Anopheles suitability.
"""

from __future__ import annotations

import math
import os
from datetime import datetime
from typing import Optional

import numpy as np
import geopandas as gpd

from config import (
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    RISK_WEIGHT_POP_PROXIMITY,
    RISK_WEIGHT_TEMPORAL,
    RISK_WEIGHT_PERSISTENCE,
    RISK_WEIGHT_SIZE,
    RISK_WEIGHT_WATER_CLARITY,
    WORLDPOP_SATURATION_DENSITY,
    WORLDPOP_BUFFER_M,
    CITIES,
)

# ── Monsoon phase calendar ────────────────────────────────────────────────────

_PHASE_WEIGHT: dict[str, float] = {
    "post_monsoon":   1.00,  # Oct–Dec: trapped water = peak transmission season
    "pre_monsoon":    0.85,  # Apr–May: residual stagnant, Anopheles rebuilding
    "dry":            0.70,  # Jan–Mar: less common but actionable
    "active_monsoon": 0.40,  # Jun–Sep: lots of water, mostly drains fast
}


def get_monsoon_phase(date: datetime, city_key: str = "pune") -> str:
    """Return the monsoon phase for the given date and city.

    Uses per-city monsoon_start / monsoon_end from the CITIES config.
    Returns one of: "pre_monsoon", "active_monsoon", "post_monsoon", "dry".
    """
    city = CITIES.get(city_key, CITIES["pune"])
    m, d = date.month, date.day

    ms_m, ms_d = city["monsoon_start"]
    me_m, me_d = city["monsoon_end"]

    if (m, d) >= (ms_m, ms_d) and (m, d) <= (me_m, me_d):
        return "active_monsoon"

    # Outside active monsoon window
    if m <= 3:
        return "dry"
    if 4 <= m <= 5:
        return "pre_monsoon"
    # Post-monsoon (after withdrawal through December, wraps into Jan which is dry)
    return "post_monsoon"


# ── Sub-factor implementations ────────────────────────────────────────────────

def _pop_proximity_from_worldpop(
    centroid_lon: float,
    centroid_lat: float,
    worldpop_path: str,
    buffer_m: float = WORLDPOP_BUFFER_M,
    saturation_density: float = WORLDPOP_SATURATION_DENSITY,
) -> float:
    """Sample population density within buffer_m of a centroid from WorldPop raster.

    WorldPop India 100m raster stores population count per 100×100m pixel.
    Multiply by 100 to convert to ppl/km². Normalize by saturation_density.

    Returns:
        float in [0, 1] — 0.0 = uninhabited fringe; 1.0 = dense residential (≥8000 ppl/km²)
    """
    import rasterio
    from rasterio.transform import rowcol
    from rasterio.windows import Window
    from rasterio.warp import transform as warp_transform

    try:
        with rasterio.open(worldpop_path) as src:
            # Convert WGS84 centroid to raster CRS if needed
            if src.crs and src.crs.to_epsg() != 4326:
                xs, ys = warp_transform(
                    "EPSG:4326", src.crs, [centroid_lon], [centroid_lat]
                )
                cx, cy = xs[0], ys[0]
            else:
                cx, cy = centroid_lon, centroid_lat

            row, col = rowcol(src.transform, cx, cy)

            # Approximate pixel radius: WorldPop 100m ≈ 0.000833 deg/pixel at equator
            res_x = abs(src.res[0])
            m_per_deg = 111_000 * math.cos(math.radians(centroid_lat))
            pixel_radius = max(1, int(buffer_m / (res_x * m_per_deg)))

            row_min = max(0, row - pixel_radius)
            row_max = min(src.height - 1, row + pixel_radius + 1)
            col_min = max(0, col - pixel_radius)
            col_max = min(src.width - 1, col + pixel_radius + 1)

            if row_min >= row_max or col_min >= col_max:
                return 0.5  # centroid outside raster bounds — neutral

            window = Window(col_min, row_min, col_max - col_min, row_max - row_min)
            data = src.read(1, window=window).astype(np.float32)

            nodata = src.nodata
            if nodata is not None:
                data[data == nodata] = np.nan
            data[data < 0] = np.nan

            # WorldPop 100m: count per pixel → ×100 → ppl/km²
            mean_count = float(np.nanmean(data)) if np.any(np.isfinite(data)) else 0.0
            density_per_km2 = mean_count * 100.0
            return min(1.0, density_per_km2 / saturation_density)

    except Exception:
        return 0.5  # graceful fallback — neutral score


def _temporal_risk(is_new_water: bool, phase: str) -> float:
    """Temporal risk sub-factor ∈ [0, 1].

    New water scores the full phase weight. Persistent water scores 25% of
    the phase weight — still actionable but lower operational urgency.
    """
    phase_w = _PHASE_WEIGHT.get(phase, 0.70)
    if is_new_water:
        return phase_w
    return 0.25 * phase_w


def _persistence_quality(pers: float) -> float:
    """Persistence quality sub-factor ∈ [0, 1] — inverted-U bell curve.

    Formula: 4 × p × (1 − p), peaks at pers=0.5.

    Rationale:
      pers ≈ 0   → ephemeral water, drains too fast for a 10-day breeding cycle
      pers ≈ 0.5 → medium persistence = optimal: stable but not managed
      pers ≈ 1   → permanent managed features (rivers, reservoirs) = not actionable
    """
    p = max(0.0, min(1.0, pers))
    return 4.0 * p * (1.0 - p)


def _size_factor(area_m2: float) -> float:
    """Size sub-factor ∈ [0, 1] — log-scaled with cap at 25,000 m².

    400 m²   (minimum, 4 pixels)     → 0.0
    25,000 m² (2.5 ha, ideal pond)   → 1.0  (capped)
    > 25,000 m²                      → 1.0  (not penalised for being large)
    """
    if area_m2 <= 400.0:
        return 0.0
    log_range = math.log10(25_000.0 / 400.0)  # ≈ 1.795
    return min(1.0, math.log10(area_m2 / 400.0) / log_range)


def _water_clarity(ndvi: float) -> float:
    """Water clarity sub-factor ∈ [0, 1] for Anopheles suitability.

    Anopheles prefers open, sunlit, low-vegetation water.
    INVERTED compared to Culex/Sacramento scoring where algae = risk.

      ndvi ≤ 0         → 1.0  (clear open water, ideal Anopheles habitat)
      0 < ndvi ≤ 0.2   → linear decline to 0.0
      ndvi > 0.2       → 0.0  (dense algae/vegetation = Culex habitat, not Anopheles)
    """
    if np.isnan(ndvi):
        return 0.5  # unknown — neutral
    if ndvi <= 0.0:
        return 1.0
    if ndvi <= 0.2:
        return 1.0 - (ndvi / 0.2)
    return 0.0


def _mean_in_polygon(arr: np.ndarray, mask: np.ndarray) -> float:
    """Return the mean of arr pixels where mask is True."""
    values = arr[mask.astype(bool)]
    if values.size == 0:
        return float("nan")
    return float(np.nanmean(values))


# ── Main scoring function ─────────────────────────────────────────────────────

def score_water_bodies(
    gdf: gpd.GeoDataFrame,
    labels: np.ndarray,
    persistence: np.ndarray,
    ndvi: np.ndarray,
    new_water_mask: np.ndarray,
    acquisition_date: Optional[datetime] = None,
    city_key: str = "pune",
    worldpop_path: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """Assign risk scores and tiers to detected water body polygons (India/Pune).

    Args:
        gdf:              GeoDataFrame from water_body_polygons() with columns
                          label, area_m2, shape_type, geometry.
        labels:           (H, W) int32 label array matching the raster.
        persistence:      (H, W) float32 persistence score in [0, 1].
        ndvi:             (H, W) float32 NDVI for the most recent acquisition.
        new_water_mask:   (H, W) uint8 new-water flag from flag_new_water().
        acquisition_date: datetime of the latest Sentinel-2 scene (for monsoon phase).
                          Defaults to current UTC date if None.
        city_key:         City key in CITIES config (default "pune").
        worldpop_path:    Path to WorldPop India 100m GeoTIFF.
                          If None or file not found, pop proximity defaults to 0.5.

    Returns:
        GeoDataFrame with additional columns:
            risk_score         : float  [0, 100] — continuous weighted score
            risk_tier          : str    — "HIGH" / "MEDIUM" / "LOW"
            persistence_score  : float  [0, 1]
            is_new_water       : bool
            algae_signal       : float  — mean NDVI inside body (water clarity indicator)
            monsoon_phase      : str    — e.g. "post_monsoon"
            pop_proximity_score: float  [0, 1] — population density factor
    """
    if gdf.empty:
        for col in (
            "risk_score", "risk_tier", "persistence_score",
            "is_new_water", "algae_signal", "monsoon_phase", "pop_proximity_score",
        ):
            gdf[col] = []
        return gdf

    if acquisition_date is None:
        acquisition_date = datetime.utcnow()

    phase = get_monsoon_phase(acquisition_date, city_key)
    use_worldpop = bool(worldpop_path and os.path.exists(worldpop_path))

    # Compute centroids in a metric CRS for accuracy, then convert to WGS84
    # for WorldPop raster sampling. Avoids "geographic CRS centroid" UserWarning.
    try:
        utm_crs = gdf.estimate_utm_crs()
        centroid_list = list(gdf.to_crs(utm_crs).geometry.centroid.to_crs("EPSG:4326"))
    except Exception:
        gdf_wgs84 = (
            gdf.to_crs("EPSG:4326")
            if gdf.crs and str(gdf.crs) != "EPSG:4326"
            else gdf
        )
        centroid_list = list(gdf_wgs84.geometry.centroid)

    risk_scores = []
    risk_tiers = []
    persistence_scores = []
    is_new_water_flags = []
    algae_signals = []
    pop_proximity_scores = []

    for i, (_, row) in enumerate(gdf.iterrows()):
        lbl = int(row["label"])
        pixel_mask = labels == lbl

        # ── Persistence score ─────────────────────────────────────────────────
        p_score = _mean_in_polygon(persistence, pixel_mask)
        p_score = 0.0 if np.isnan(p_score) else float(p_score)

        # ── New-water flag ────────────────────────────────────────────────────
        # ≥10% of this body's pixels are newly flagged → is_new_water.
        # The 10% threshold prevents single edge pixels from mis-classifying
        # large permanent features (rivers, reservoirs) as newly appeared.
        new_px = int(new_water_mask[pixel_mask].sum())
        total_px = int(pixel_mask.sum())
        is_new = (total_px > 0) and (new_px / total_px >= 0.10)

        # ── NDVI (water clarity / algae signal) ───────────────────────────────
        ndvi_mean = _mean_in_polygon(ndvi, pixel_mask)

        # ── Population proximity ──────────────────────────────────────────────
        centroid = centroid_list[i]
        if use_worldpop:
            pop_prox = _pop_proximity_from_worldpop(
                centroid.x, centroid.y, worldpop_path
            )
        else:
            pop_prox = 0.5  # neutral fallback when WorldPop raster not provided

        # ── Sub-factor scores ─────────────────────────────────────────────────
        f_pop  = pop_prox
        f_temp = _temporal_risk(is_new, phase)
        f_pers = _persistence_quality(p_score)
        f_size = _size_factor(float(row.get("area_m2", 400)))
        f_clar = _water_clarity(ndvi_mean)

        # ── Weighted risk score ───────────────────────────────────────────────
        S = 100.0 * (
            RISK_WEIGHT_POP_PROXIMITY  * f_pop
            + RISK_WEIGHT_TEMPORAL     * f_temp
            + RISK_WEIGHT_PERSISTENCE  * f_pers
            + RISK_WEIGHT_SIZE         * f_size
            + RISK_WEIGHT_WATER_CLARITY * f_clar
        )
        S = round(float(S), 2)

        # ── Risk tier ─────────────────────────────────────────────────────────
        if S >= RISK_HIGH_THRESHOLD:
            tier = "HIGH"
        elif S >= RISK_MEDIUM_THRESHOLD:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        risk_scores.append(S)
        risk_tiers.append(tier)
        persistence_scores.append(round(p_score, 4))
        is_new_water_flags.append(is_new)
        algae_signals.append(
            round(float(ndvi_mean), 4) if not np.isnan(ndvi_mean) else float("nan")
        )
        pop_proximity_scores.append(round(pop_prox, 4))

    out = gdf.copy()
    out["risk_score"]          = risk_scores
    out["risk_tier"]           = risk_tiers
    out["persistence_score"]   = persistence_scores
    out["is_new_water"]        = is_new_water_flags
    out["algae_signal"]        = algae_signals
    out["monsoon_phase"]       = phase          # same for all rows in a single acquisition
    out["pop_proximity_score"] = pop_proximity_scores
    return out
