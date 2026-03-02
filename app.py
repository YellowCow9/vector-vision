"""VectorVision — Mosquito Breeding Site Dashboard (India / Pune pivot)

Streamlit app that runs the full Sentinel-2 pipeline interactively:
  1. Search + harvest Sentinel-2 acquisitions
  2. Detect water bodies + compute persistence
  3. Score risk tiers using India-specific weighted scoring (Anopheles/malaria focus)
  4. Visualise on interactive map + charts
  5. Run benchmark metrics (geo validation, temporal correlation)

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import glob
import io
import json
import os
import sys
import tempfile
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VectorVision — Mosquito Risk",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Helpers ──────────────────────────────────────────────────────────────────

CACHE_DIR = os.path.join(os.path.dirname(__file__), "output", "sentinel_cache")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

# City presets: label → (bbox_str, start_date, end_date, city_key)
_CITY_PRESETS = {
    "Pune (India)": (
        "73.7,18.4,74.0,18.7",
        datetime(2023, 10, 1),
        datetime(2023, 12, 31),
        "pune",
    ),
    "Bangalore (India)": (
        "77.4,12.8,77.8,13.1",
        datetime(2023, 11, 1),
        datetime(2024, 1, 31),
        "bangalore",
    ),
    "Custom": (
        "73.7,18.4,74.0,18.7",
        datetime(2023, 10, 1),
        datetime(2023, 12, 31),
        "pune",
    ),
}


def _cached_dates() -> list[str]:
    files = glob.glob(os.path.join(CACHE_DIR, "mndwi_*.npy"))
    return sorted(
        os.path.basename(f).replace("mndwi_", "").replace(".npy", "")
        for f in files
    )


def _cache_exists() -> bool:
    return len(_cached_dates()) >= 2


@st.cache_data(show_spinner=False)
def run_detection_cached(
    cache_dir: str,
    n_dates: int,
    city_key: str = "pune",
    worldpop_path: str = "",
):
    """Run water body detection + risk scoring. Cached by (cache_dir, n_dates, city_key, worldpop_path)."""
    import glob
    from datetime import datetime as _dt
    from data.water_index import binary_water_mask
    from detection.water_body import detect_water_bodies, water_body_polygons
    from detection.persistence import (
        build_persistence_stack, compute_persistence_score, flag_new_water,
    )
    from scoring.risk import score_water_bodies
    from data.spectral import compute_ndvi
    import geopandas as gpd

    mndwi_files = sorted(glob.glob(os.path.join(cache_dir, "mndwi_*.npy")))

    water_by_date: dict[_dt, np.ndarray] = {}
    mndwi_by_date: dict[str, np.ndarray] = {}
    meta_latest = None

    for path in mndwi_files:
        date_str = os.path.basename(path).replace("mndwi_", "").replace(".npy", "")
        dt = _dt.strptime(date_str, "%Y-%m-%d")
        mndwi = np.load(path)
        scl_path = path.replace("mndwi_", "scl_")
        scl = np.load(scl_path) if os.path.exists(scl_path) else np.zeros_like(mndwi, dtype=np.uint8)

        water = binary_water_mask(mndwi, scl).astype(np.float32)
        water[np.isnan(mndwi)] = np.nan
        water_by_date[dt] = water
        mndwi_by_date[date_str] = mndwi

        meta_path = path.replace("mndwi_", "meta_")
        if os.path.exists(meta_path):
            meta_latest = np.load(meta_path, allow_pickle=True).item()

    if meta_latest is None or not water_by_date:
        return None, None, None

    stack = build_persistence_stack(water_by_date)
    persistence = compute_persistence_score(stack)

    sorted_dates = sorted(water_by_date)
    if len(sorted_dates) >= 3:
        recent_stack = np.stack([water_by_date[d] for d in sorted_dates[-2:]], axis=0)
        baseline_stack = np.stack([water_by_date[d] for d in sorted_dates[:-2]], axis=0)
        new_water = flag_new_water(recent_stack, baseline_stack)
    else:
        new_water = np.zeros(stack.shape[1:], dtype=np.uint8)

    latest_path = mndwi_files[-1]
    date_str_latest = os.path.basename(latest_path).replace("mndwi_", "").replace(".npy", "")
    acquisition_date = _dt.strptime(date_str_latest, "%Y-%m-%d")

    mndwi_latest = np.load(latest_path)
    scl_latest_path = latest_path.replace("mndwi_", "scl_")
    scl_latest = (
        np.load(scl_latest_path)
        if os.path.exists(scl_latest_path)
        else np.zeros_like(mndwi_latest, dtype=np.uint8)
    )

    nir_path = latest_path.replace("mndwi_", "nir_")
    red_path = latest_path.replace("mndwi_", "red_")
    nir = np.load(nir_path) if os.path.exists(nir_path) else None
    red = np.load(red_path) if os.path.exists(red_path) else None
    ndvi_latest = (
        compute_ndvi(red, nir)
        if (nir is not None and red is not None)
        else np.zeros_like(mndwi_latest)
    )

    labels = detect_water_bodies(mndwi_latest, scl_latest)
    transform = meta_latest["transform"]
    crs = meta_latest["crs"]

    gdf = water_body_polygons(labels, transform, crs)

    if gdf.empty:
        return gdf, persistence, mndwi_by_date

    gdf = score_water_bodies(
        gdf, labels, persistence, ndvi_latest, new_water,
        acquisition_date=acquisition_date,
        city_key=city_key,
        worldpop_path=worldpop_path if worldpop_path else None,
    )
    return gdf, persistence, mndwi_by_date


@st.cache_data(show_spinner=False)
def load_geo_validation_cached(geojson_path: str, bbox_str: str):
    from benchmark.geo_validation import run_geo_validation
    import geopandas as gpd
    gdf = gpd.read_file(geojson_path)
    bbox = [float(x) for x in bbox_str.split(",")]
    # use_nhd=False for India (NHD is US-only; will silently return empty)
    return run_geo_validation(gdf, bbox, use_osm=True, use_nhd=False)


@st.cache_data(show_spinner=False)
def load_temporal_validation_cached():
    from benchmark.temporal_correlation import run_temporal_validation
    return run_temporal_validation()


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🦟 VectorVision")
    st.caption("Sentinel-2 Malaria Breeding Site Detection — India")
    st.divider()

    # ── City selector ─────────────────────────────────────────────────────────
    st.subheader("City")
    city_sel = st.selectbox(
        "Select city preset",
        list(_CITY_PRESETS.keys()),
        index=0,
        help="Presets load the correct bounding box and post-monsoon date range",
    )
    default_bbox_str, default_start, default_end, city_key = _CITY_PRESETS[city_sel]

    st.subheader("Area of Interest")
    bbox_str = st.text_input(
        "Bounding box (lon_min,lat_min,lon_max,lat_max)",
        value=default_bbox_str,
        help="WGS84 coordinates. Use city preset or enter manually.",
    )
    try:
        bbox = [float(x) for x in bbox_str.split(",")]
        bbox_valid = len(bbox) == 4
    except ValueError:
        bbox_valid = False
        st.error("Invalid bbox format")

    st.subheader("Date Range")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start", value=default_start)
    with col2:
        end_date = st.date_input("End", value=default_end)

    max_cloud = st.slider(
        "Max cloud cover %", 0, 60, 40,
        help="India monsoon: 40–50% recommended to get sufficient acquisitions",
    )

    st.subheader("WorldPop Raster (optional)")
    worldpop_path = st.text_input(
        "WorldPop India 100m GeoTIFF path",
        value="",
        placeholder="/path/to/ind_ppp_2020_100m.tif",
        help=(
            "Download from worldpop.org (India 100m unconstrained). "
            "Enables population-proximity scoring. Without it, population factor defaults to 0.5 (neutral)."
        ),
    )

    st.divider()

    run_harvest = st.button(
        "🛰️ Fetch Sentinel-2 Data",
        use_container_width=True,
        type="primary",
        disabled=not bbox_valid,
    )
    run_detect = st.button(
        "🔍 Detect & Score Water Bodies",
        use_container_width=True,
        disabled=not _cache_exists(),
    )

    st.divider()
    st.subheader("Cached Scenes")
    dates = _cached_dates()
    if dates:
        st.success(f"{len(dates)} acquisitions loaded")
        for d in dates:
            st.caption(f"• {d}")
    else:
        st.warning("No cached data. Click 'Fetch Sentinel-2 Data'.")

# ── Harvest handler ───────────────────────────────────────────────────────────

if run_harvest:
    if not bbox_valid:
        st.error("Fix the bounding box before fetching.")
        st.stop()

    st.info("Connecting to Planetary Computer…")
    progress_bar = st.progress(0)
    log_box = st.empty()

    try:
        from data.fetch import open_catalog
        from data.sentinel import search_sentinel2, load_sentinel2_bands
        from data.water_index import compute_mndwi, apply_cloud_mask

        catalog = open_catalog()
        date_range = (start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
        items = search_sentinel2(catalog, bbox, date_range, max_cloud=max_cloud)

        if not items:
            st.warning("No scenes found. Try a wider date range or higher cloud threshold.")
        else:
            st.success(f"Found **{len(items)}** Sentinel-2 scenes. Downloading…")
            os.makedirs(CACHE_DIR, exist_ok=True)

            for i, item in enumerate(items):
                date_str = item.datetime.strftime("%Y-%m-%d")
                log_box.info(f"Loading {item.id} ({date_str})…")
                try:
                    bands = load_sentinel2_bands(item, bbox_wgs84=bbox)
                    mndwi = compute_mndwi(bands["green"], bands["swir1"])
                    mndwi_masked = apply_cloud_mask(mndwi, bands["scl"])

                    np.save(os.path.join(CACHE_DIR, f"mndwi_{date_str}.npy"), mndwi_masked)
                    np.save(os.path.join(CACHE_DIR, f"scl_{date_str}.npy"), bands["scl"])
                    np.save(os.path.join(CACHE_DIR, f"green_{date_str}.npy"), bands["green"])
                    np.save(os.path.join(CACHE_DIR, f"nir_{date_str}.npy"), bands["nir"])
                    np.save(os.path.join(CACHE_DIR, f"red_{date_str}.npy"), bands["red"])
                    np.save(
                        os.path.join(CACHE_DIR, f"meta_{date_str}.npy"),
                        {"transform": bands["transform"], "crs": str(bands["crs"])},
                        allow_pickle=True,
                    )
                    water_px = int((mndwi_masked > 0).sum())
                    log_box.success(
                        f"✓ {date_str} — shape {mndwi_masked.shape}, "
                        f"{water_px:,} water px"
                    )
                except Exception as exc:
                    log_box.error(f"✗ {date_str}: {exc}")

                progress_bar.progress((i + 1) / len(items))

            st.success("Harvest complete! Click 'Detect & Score Water Bodies'.")
            st.rerun()

    except Exception as exc:
        st.error(f"Harvest failed: {exc}")
        st.stop()

# ── Detection + main UI ───────────────────────────────────────────────────────

if not _cache_exists():
    st.title("🦟 VectorVision — Malaria Breeding Site Monitor")
    st.markdown("""
    ### Get started
    1. Select a **city preset** in the sidebar (Pune recommended for Phase 1)
    2. Adjust the **date range** — post-monsoon (Oct–Dec) is the highest-risk window
    3. Click **Fetch Sentinel-2 Data** to download satellite imagery
    4. Click **Detect & Score Water Bodies** to run the analysis

    ---
    **How it works:** Sentinel-2 multispectral imagery (free, 3–5 day revisit) is
    analysed using the Modified Normalised Difference Water Index (MNDWI) to detect
    standing water. Bodies are scored using a weighted formula combining population
    proximity, monsoon phase, persistence, size, and water clarity.

    **Why this matters:** *Anopheles* mosquitoes (malaria vector) breed in open,
    sunlit standing water ≥ ~20 m across. Newly trapped post-monsoon water (7–10 days
    old) near residential areas is the highest-risk category — this tool flags those
    sites for municipal vector control teams.

    **Target diseases:** Malaria (*Anopheles*), Japanese Encephalitis (*Culex*),
    Lymphatic Filariasis (*Culex*). Dengue (*Aedes*) is not detectable via satellite
    (container breeding sites are too small).
    """)
    st.stop()

# Run detection if requested or if results don't exist yet
geojson_path = os.path.join(OUTPUT_DIR, "mosquito_risk.geojson")

if run_detect or (not os.path.exists(geojson_path)):
    with st.spinner("Running water body detection and risk scoring…"):
        gdf, persistence, mndwi_by_date = run_detection_cached(
            CACHE_DIR, len(_cached_dates()), city_key, worldpop_path
        )
        if gdf is not None and not gdf.empty:
            from output.geojson_writer import write_geojson, write_risk_kml
            write_geojson(gdf, geojson_path)
            write_risk_kml(gdf, os.path.join(OUTPUT_DIR, "mosquito_risk.kml"))
else:
    with st.spinner("Loading results…"):
        gdf, persistence, mndwi_by_date = run_detection_cached(
            CACHE_DIR, len(_cached_dates()), city_key, worldpop_path
        )

if gdf is None or gdf.empty:
    st.warning("No water bodies detected. The AOI may have no standing water, or try adjusting the MNDWI threshold.")
    st.stop()

# Project to WGS-84 for display; compute centroids in metric CRS first
gdf_wgs = gdf.to_crs("EPSG:4326") if gdf.crs and str(gdf.crs) != "EPSG:4326" else gdf
_centroid_utm = gdf.to_crs(gdf.estimate_utm_crs()).geometry.centroid.to_crs("EPSG:4326")
gdf_wgs = gdf_wgs.copy()
gdf_wgs["lon"] = _centroid_utm.x
gdf_wgs["lat"] = _centroid_utm.y

# ── Dashboard layout ──────────────────────────────────────────────────────────

from config import CITIES as _CITIES
_city_name = _CITIES.get(city_key, {}).get("name", city_key.title())

st.title("🦟 VectorVision — Malaria Breeding Site Monitor")
st.caption(
    f"{_city_name} · {len(_cached_dates())} Sentinel-2 acquisitions analysed"
    + (f" · {gdf_wgs['monsoon_phase'].iloc[0].replace('_', ' ').title()} window"
       if "monsoon_phase" in gdf_wgs.columns and not gdf_wgs.empty else "")
)

# ── KPI row ──────────────────────────────────────────────────────────────────
tier_counts = gdf_wgs["risk_tier"].value_counts().to_dict() if "risk_tier" in gdf_wgs.columns else {}
high_n = tier_counts.get("HIGH", 0)
med_n = tier_counts.get("MEDIUM", 0)
low_n = tier_counts.get("LOW", 0)
total_water_ha = gdf_wgs["area_m2"].sum() / 10_000 if "area_m2" in gdf_wgs.columns else 0
new_water_n = int(gdf_wgs["is_new_water"].sum()) if "is_new_water" in gdf_wgs.columns else 0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("🔴 HIGH Risk", high_n, help="Priority inspection: new water near residences or post-monsoon")
k2.metric("🟡 MEDIUM Risk", med_n, help="Seasonal water with moderate risk score")
k3.metric("🟢 LOW Risk", low_n, help="Ephemeral, managed, or isolated water")
k4.metric("🌊 Total Water Area", f"{total_water_ha:.1f} ha")
k5.metric("⚠️ New Water (10d)", new_water_n, help="Appeared in last 2 acquisitions (~10-day window)")

st.divider()

# ── Main tabs ────────────────────────────────────────────────────────────────
tab_map, tab_table, tab_charts, tab_benchmark = st.tabs([
    "🗺️ Map", "📋 Water Bodies", "📊 Analysis", "🔬 Benchmark"
])

# ─── Map tab ─────────────────────────────────────────────────────────────────
with tab_map:
    col_map, col_legend = st.columns([4, 1])

    with col_legend:
        st.markdown("**Risk tier**")
        st.markdown("🔴 **HIGH** — New water near residences or post-monsoon trapped")
        st.markdown("🟡 **MEDIUM** — Moderate persistence + proximity score")
        st.markdown("🟢 **LOW** — Ephemeral, managed, or isolated")
        st.divider()
        st.markdown("**Shape**")
        st.markdown("⬤ compact (pond/tank)")
        st.markdown("━ linear (drain/canal)")
        st.divider()

        tier_filter = st.multiselect(
            "Show tiers", ["HIGH", "MEDIUM", "LOW"],
            default=["HIGH", "MEDIUM"],
        )
        min_area = st.number_input("Min area (m²)", value=0, step=100)

    with col_map:
        gdf_map = gdf_wgs.copy()
        if tier_filter:
            gdf_map = gdf_map[gdf_map["risk_tier"].isin(tier_filter)]
        if min_area > 0 and "area_m2" in gdf_map.columns:
            gdf_map = gdf_map[gdf_map["area_m2"] >= min_area]

        colour_map = {"HIGH": "#e63946", "MEDIUM": "#f4a261", "LOW": "#52b788"}
        size_map = {"HIGH": 14, "MEDIUM": 10, "LOW": 7}

        gdf_map["color"] = gdf_map["risk_tier"].map(colour_map).fillna("#cccccc")
        gdf_map["size"] = gdf_map["risk_tier"].map(size_map).fillna(7)
        gdf_map["area_ha"] = (gdf_map["area_m2"] / 10_000).round(2)
        gdf_map["persist_pct"] = (gdf_map["persistence_score"] * 100).round(1)

        hover_data = {
            "area_ha": True,
            "shape_type": True,
            "persist_pct": True,
            "is_new_water": True,
            "lat": False, "lon": False, "area_m2": False,
        }
        if "risk_score" in gdf_map.columns:
            hover_data["risk_score"] = True
        if "pop_proximity_score" in gdf_map.columns:
            hover_data["pop_proximity_score"] = True

        if not gdf_map.empty:
            fig_map = px.scatter_mapbox(
                gdf_map,
                lat="lat", lon="lon",
                color="risk_tier",
                color_discrete_map=colour_map,
                size="area_m2",
                size_max=20,
                hover_name="risk_tier",
                hover_data=hover_data,
                zoom=11,
                center={"lat": gdf_map["lat"].mean(), "lon": gdf_map["lon"].mean()},
                mapbox_style="carto-positron",
                title=f"Water Bodies ({len(gdf_map)} shown of {len(gdf_wgs)} total)",
            )
            fig_map.update_layout(
                height=600,
                margin={"r": 0, "t": 40, "l": 0, "b": 0},
                legend_title_text="Risk Tier",
            )
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info("No water bodies match the current filters.")

# ─── Table tab ───────────────────────────────────────────────────────────────
with tab_table:
    display_cols = [
        c for c in [
            "risk_tier", "risk_score", "shape_type", "area_m2",
            "persistence_score", "is_new_water", "algae_signal",
            "pop_proximity_score", "monsoon_phase", "lat", "lon",
        ]
        if c in gdf_wgs.columns
    ]
    df_display = gdf_wgs[display_cols].copy()
    if "area_m2" in df_display.columns:
        df_display["area_ha"] = (df_display["area_m2"] / 10_000).round(3)
        df_display = df_display.drop(columns=["area_m2"])
    if "persistence_score" in df_display.columns:
        df_display["persistence_score"] = df_display["persistence_score"].round(3)
    if "algae_signal" in df_display.columns:
        df_display["algae_signal"] = df_display["algae_signal"].round(3)

    sort_col = st.selectbox(
        "Sort by",
        [c for c in ["risk_score", "risk_tier", "area_ha", "persistence_score"] if c in df_display.columns],
        index=0,
    )
    if sort_col in df_display.columns:
        ascending = sort_col == "risk_tier"
        df_display = df_display.sort_values(sort_col, ascending=ascending)

    def _colour_tier(val):
        colours = {
            "HIGH":   "background-color: #ffd6d6",
            "MEDIUM": "background-color: #fff3cd",
            "LOW":    "background-color: #d6f5d6",
        }
        return colours.get(val, "")

    styled = df_display.style.applymap(_colour_tier, subset=["risk_tier"])
    st.dataframe(styled, use_container_width=True, height=500)

    # Download buttons
    csv_bytes = df_display.to_csv(index=False).encode()
    st.download_button(
        "⬇️ Download CSV", csv_bytes,
        file_name="mosquito_risk.csv", mime="text/csv",
    )
    if os.path.exists(geojson_path):
        with open(geojson_path, "rb") as f:
            st.download_button(
                "⬇️ Download GeoJSON", f.read(),
                file_name="mosquito_risk.geojson", mime="application/json",
            )
    kml_path = os.path.join(OUTPUT_DIR, "mosquito_risk.kml")
    if os.path.exists(kml_path):
        with open(kml_path, "rb") as f:
            st.download_button(
                "⬇️ Download KML (Google Earth)", f.read(),
                file_name="mosquito_risk.kml",
                mime="application/vnd.google-earth.kml+xml",
            )

# ─── Charts tab ──────────────────────────────────────────────────────────────
with tab_charts:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Risk Tier Distribution")
        tier_df = gdf_wgs["risk_tier"].value_counts().reset_index()
        tier_df.columns = ["tier", "count"]
        fig_pie = px.pie(
            tier_df, values="count", names="tier",
            color="tier",
            color_discrete_map={"HIGH": "#e63946", "MEDIUM": "#f4a261", "LOW": "#52b788"},
            hole=0.4,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        st.subheader("Risk Score Distribution")
        if "risk_score" in gdf_wgs.columns:
            fig_hist = px.histogram(
                gdf_wgs, x="risk_score", color="risk_tier",
                color_discrete_map={"HIGH": "#e63946", "MEDIUM": "#f4a261", "LOW": "#52b788"},
                nbins=40, barmode="overlay", opacity=0.7,
                labels={"risk_score": "Risk Score (0–100)"},
            )
            fig_hist.add_vline(x=65, line_dash="dash", line_color="red",
                               annotation_text="HIGH threshold (65)")
            fig_hist.add_vline(x=35, line_dash="dash", line_color="orange",
                               annotation_text="MEDIUM threshold (35)")
            st.plotly_chart(fig_hist, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        st.subheader("Persistence Score Distribution")
        if "persistence_score" in gdf_wgs.columns:
            fig_persist = px.histogram(
                gdf_wgs, x="persistence_score", color="risk_tier",
                color_discrete_map={"HIGH": "#e63946", "MEDIUM": "#f4a261", "LOW": "#52b788"},
                nbins=20, barmode="overlay", opacity=0.7,
                labels={"persistence_score": "Persistence Score (0–1)"},
            )
            fig_persist.add_vline(x=0.5, line_dash="dash", line_color="purple",
                                   annotation_text="Peak quality (0.5)")
            st.plotly_chart(fig_persist, use_container_width=True)

    with c4:
        st.subheader("Water Area by Acquisition Date")
        if mndwi_by_date:
            dates_sorted = sorted(mndwi_by_date.keys())
            water_areas = []
            for d in dates_sorted:
                mndwi = mndwi_by_date[d]
                water_px = int((mndwi > 0).sum())
                area_ha = water_px * 100 / 10_000  # 100 m² per pixel → ha
                water_areas.append({"date": d, "water_area_ha": area_ha})
            df_ts = pd.DataFrame(water_areas)
            fig_ts = px.line(
                df_ts, x="date", y="water_area_ha",
                markers=True,
                labels={"date": "Acquisition Date", "water_area_ha": "Water Area (ha)"},
                title="Detected Water Area over Time",
            )
            fig_ts.update_traces(line_color="#1d6fa4", marker_color="#e63946")
            st.plotly_chart(fig_ts, use_container_width=True)

    st.subheader("Shape Type vs Risk Tier")
    if "shape_type" in gdf_wgs.columns:
        ct = pd.crosstab(gdf_wgs["shape_type"], gdf_wgs["risk_tier"])
        fig_bar = px.bar(
            ct.reset_index().melt(id_vars="shape_type"),
            x="shape_type", y="value", color="risk_tier",
            color_discrete_map={"HIGH": "#e63946", "MEDIUM": "#f4a261", "LOW": "#52b788"},
            barmode="group",
            labels={"shape_type": "Shape Type", "value": "Count", "risk_tier": "Risk Tier"},
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# ─── Benchmark tab ───────────────────────────────────────────────────────────
with tab_benchmark:
    st.subheader("Benchmark Results")
    st.markdown("""
    Three validation tiers assess pipeline quality:
    - **Tier 1 — Geo Validation**: do detected water bodies match OSM reference data?
    - **Tier 2 — Epidemiological**: do HIGH-risk sites correlate with vector surveillance data?
    - **Tier 3 — Temporal Correlation**: does new-water area predict malaria/JE case surges 2–4 weeks later?
    """)

    b1, b2, b3 = st.tabs(["Tier 1: Geo", "Tier 2: Epidemiology", "Tier 3: Temporal"])

    with b1:
        run_geo = st.button("Run Geo Validation (OSM)", key="geo_btn")
        if run_geo:
            if os.path.exists(geojson_path):
                with st.spinner("Fetching OSM reference water bodies…"):
                    try:
                        geo_results = load_geo_validation_cached(geojson_path, bbox_str)
                        for source, metrics in geo_results.items():
                            st.markdown(f"### {source.upper()} Reference Dataset")
                            mc1, mc2, mc3 = st.columns(3)
                            mc1.metric("Spatial Precision",
                                       f"{metrics['spatial_precision']:.3f}",
                                       help="Fraction of our detections that overlap a reference polygon")
                            mc2.metric("Spatial Recall",
                                       f"{metrics['spatial_recall']:.3f}",
                                       help="Fraction of reference bodies covered by ≥1 detection")
                            mc3.metric("F1", f"{metrics['spatial_f1']:.3f}")
                            st.caption(
                                f"{metrics['n_confirmed_pred']:,} of {metrics['n_pred']:,} detections "
                                f"confirmed · {metrics['n_confirmed_gt']:,} of {metrics['n_gt']:,} "
                                f"reference bodies covered"
                            )
                    except Exception as exc:
                        st.error(f"Geo validation failed: {exc}")
            else:
                st.warning("Run detection first to generate GeoJSON.")

        st.markdown("""
        **What the numbers mean for Pune:**

        OSM captures **named permanent water** (lakes, reservoirs, rivers) but
        does **not** map ephemeral water, agricultural ditches, or peri-urban drains.
        In Pune's fringe areas, a large fraction of detected water is informal and
        unmapped — exactly the water that vector control needs to find.

        Low spatial precision vs. OSM is **expected**: we detect water not in
        any reference dataset.  High recall (≥30%) on named lakes like Khadakwasla,
        Pashan, or Sangamwadi confirms the detector is working correctly on
        larger permanent features while surfacing unmapped seasonal water.
        """)

    with b2:
        st.markdown("""
        **Epidemiological Validation — NVBDCP / State Surveillance Data**

        Upload a CSV from NVBDCP or state health surveillance with columns:
        `lat`, `lon`, `case_count` (malaria/JE cases by ward or locality).

        Without upload, synthetic Pune-area data is used to demonstrate the method.
        """)
        trap_file = st.file_uploader("Upload surveillance CSV (optional)", type=["csv"])
        run_epi = st.button("Run Epidemiological Validation", key="epi_btn")

        if run_epi:
            with st.spinner("Running Mann-Whitney U test…"):
                try:
                    import geopandas as gpd
                    water_gdf = gpd.read_file(geojson_path) if os.path.exists(geojson_path) else gdf_wgs

                    trap_path = None
                    if trap_file:
                        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                            tmp.write(trap_file.read())
                            trap_path = tmp.name

                    from benchmark.epidemiological import (
                        load_trap_csv, assign_proximity,
                        run_mannwhitney, run_auc_roc, _fetch_nvbdcp_sample,
                    )
                    trap_gdf = load_trap_csv(trap_path) if trap_path else _fetch_nvbdcp_sample()
                    trap_gdf = assign_proximity(trap_gdf, water_gdf)
                    mw = run_mannwhitney(trap_gdf)
                    auc = run_auc_roc(trap_gdf)

                    ec1, ec2, ec3, ec4 = st.columns(4)
                    ec1.metric("Near HIGH-risk sites", mw["n_near"])
                    ec2.metric("Far from HIGH-risk", mw["n_far"])
                    ec3.metric("Mann-Whitney p", f"{mw['p_value']:.4f}" if mw["p_value"] == mw["p_value"] else "n/a")
                    ec4.metric("AUC-ROC", f"{auc['auc']:.3f}" if auc["auc"] == auc["auc"] else "n/a")

                    st.markdown(f"""
                    | | Near HIGH-risk (≤500m) | Far from HIGH-risk |
                    |---|---|---|
                    | n | {mw['n_near']} | {mw['n_far']} |
                    | Median case count | {mw['median_near']:.1f} | {mw['median_far']:.1f} |

                    **Effect size (rank-biserial r):** {mw['effect_size_r']}
                    """)

                    if mw["p_value"] < 0.05:
                        st.success("✅ Significant: areas near HIGH-risk sites have higher case counts (p < 0.05)")
                    else:
                        st.info("p ≥ 0.05 — not significant with this dataset (try real NVBDCP data)")

                except Exception as exc:
                    st.error(f"Epidemiological validation failed: {exc}")

    with b3:
        st.markdown("""
        **Temporal Correlation: New Water Area → Malaria/JE Cases**

        Tests whether newly-detected water area predicts malaria or JE case surges
        2–4 weeks later (consistent with Anopheles lifecycle + reporting lag).
        Upload weekly CSVs or use synthetic data to preview the method.
        """)
        water_csv = st.file_uploader("Weekly new-water CSV (date, new_water_km2)", type=["csv"], key="water_csv")
        disease_csv = st.file_uploader("Weekly malaria/JE cases CSV (date, case_count)", type=["csv"], key="disease_csv")
        run_temp = st.button("Run Temporal Correlation", key="temp_btn")

        if run_temp:
            with st.spinner("Computing cross-correlations…"):
                try:
                    from benchmark.temporal_correlation import (
                        cross_correlate, load_weekly_series, _synthetic_series,
                    )

                    if water_csv and disease_csv:
                        w_path = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
                        w_path.write(water_csv.read()); w_path.flush()
                        d_path = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
                        d_path.write(disease_csv.read()); d_path.flush()
                        water_series = load_weekly_series(w_path.name, "date", "new_water_km2")
                        disease_series = load_weekly_series(d_path.name, "date", "case_count")
                    else:
                        st.info("Using synthetic data (3-week lag by construction).")
                        water_series, disease_series = _synthetic_series()

                    result = cross_correlate(water_series, disease_series)

                    df_corr = pd.DataFrame({
                        "Lag (weeks)": result["lags"],
                        "Pearson r": result["pearson_r"],
                        "Spearman r": result["spearman_r"],
                        "p (Pearson)": result["pearson_p"],
                    })

                    fig_corr = go.Figure()
                    fig_corr.add_trace(go.Bar(
                        x=df_corr["Lag (weeks)"], y=df_corr["Pearson r"],
                        name="Pearson r",
                        marker_color=[
                            "#e63946" if i == result["best_lag"] else "#1d6fa4"
                            for i in result["lags"]
                        ],
                    ))
                    fig_corr.add_trace(go.Scatter(
                        x=df_corr["Lag (weeks)"], y=df_corr["Spearman r"],
                        name="Spearman r", mode="lines+markers",
                        line=dict(color="#f4a261", width=2),
                    ))
                    fig_corr.add_hline(y=0.5, line_dash="dash", line_color="green",
                                       annotation_text="r=0.5 target")
                    fig_corr.update_layout(
                        title=f"Cross-Correlation: New Water Area → Malaria/JE Cases (best lag = {result['best_lag']} weeks)",
                        xaxis_title="Lead time (weeks)",
                        yaxis_title="Correlation (r)",
                        yaxis_range=[-0.2, 1.05],
                    )
                    st.plotly_chart(fig_corr, use_container_width=True)

                    bc1, bc2, bc3 = st.columns(3)
                    bc1.metric("Best lag", f"{result['best_lag']} weeks")
                    bc2.metric("Pearson r at best lag", f"{result['best_pearson']:.3f}")
                    if result["best_pearson"] > 0.5:
                        bc3.metric("Lead time signal", "✅ Strong")
                    elif result["best_pearson"] > 0.3:
                        bc3.metric("Lead time signal", "⚠️ Moderate")
                    else:
                        bc3.metric("Lead time signal", "❌ Weak")

                    st.dataframe(
                        df_corr.style.highlight_max(subset=["Pearson r"], color="salmon"),
                        use_container_width=True,
                    )

                except Exception as exc:
                    st.error(f"Temporal validation failed: {exc}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "VectorVision · Sentinel-2 L2A imagery via Microsoft Planetary Computer · "
    "Target recipients: municipal vector control / public health departments · "
    "Malaria (Anopheles) + JE/Filariasis (Culex) focus · India Phase 1: Pune"
)
