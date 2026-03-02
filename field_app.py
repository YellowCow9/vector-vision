"""VectorVision — Field Dispatch Dashboard for Vector Control Teams

A simple, operationally-focused display for municipal health and vector
control staff. Shows pre-computed risk results; does not run the pipeline.

Run with:
    streamlit run field_app.py
"""

from __future__ import annotations

import glob
import io
import os
import sys
import xml.etree.ElementTree as ET
from datetime import datetime

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VectorVision Field Dispatch",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="collapsed",
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* KPI cards */
    [data-testid="metric-container"] {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 16px 12px 10px 16px;
        border-left: 4px solid #444;
    }
    [data-testid="metric-container"]:nth-child(1) { border-left-color: #e63946; }
    [data-testid="metric-container"]:nth-child(2) { border-left-color: #f4a261; }
    [data-testid="metric-container"]:nth-child(3) { border-left-color: #52b788; }
    [data-testid="metric-container"]:nth-child(4) { border-left-color: #4895ef; }
    [data-testid="metric-container"]:nth-child(5) { border-left-color: #ffd60a; }
    .stMetricLabel  { font-size: 0.78rem !important; color: #aaa !important; }
    .stMetricValue  { font-size: 1.9rem !important; font-weight: 700 !important; }

    /* Divider */
    hr { border-color: #333; margin: 0.8rem 0; }

    /* Table headers */
    thead tr th { background: #252535 !important; color: #ccc !important; }

    /* Reduce default top padding */
    .block-container { padding-top: 1.2rem; }
</style>
""", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_results(path: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    if gdf.crs and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")
    # Compute centroids in metric CRS, then back to WGS84
    try:
        utm = gdf.estimate_utm_crs()
        cents = gdf.to_crs(utm).geometry.centroid.to_crs("EPSG:4326")
    except Exception:
        cents = gdf.geometry.centroid
    gdf["lat"] = cents.y.round(5)
    gdf["lon"] = cents.x.round(5)
    gdf["area_ha"] = (gdf["area_m2"] / 10_000).round(3)
    return gdf


def _action_note(row) -> str:
    """Generate a plain-English field action instruction for a water body."""
    tier = row["risk_tier"]
    is_new = bool(row["is_new_water"])
    area_ha = float(row["area_ha"])
    pers = float(row["persistence_score"])

    if tier == "HIGH":
        if area_ha < 0.1:
            return "Drain or fill — small new pool, high urgency"
        elif area_ha < 1.0:
            return "Apply larvicide — new water body, inspect within 48 h"
        else:
            return "Urgent larviciding — large new water, coordinate with PMC"
    elif tier == "MEDIUM":
        if pers >= 0.8:
            return "Verify treatment status — semi-permanent body"
        else:
            return "Schedule inspection — seasonal water, moderate risk"
    else:
        return "Monitor only — managed or permanent feature"


def _build_kml(df: pd.DataFrame) -> str:
    """Generate a KML string from the dispatch table."""
    colour = {"HIGH": "ff0000ff", "MEDIUM": "ff00aaff", "LOW": "ff00ff00"}
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
        '<name>VectorVision — Field Dispatch</name>',
    ]
    for style_id, col in colour.items():
        lines += [
            f'<Style id="{style_id}">',
            f'  <IconStyle><color>{col}</color><scale>1.3</scale></IconStyle>',
            f'  <LabelStyle><color>{col}</color></LabelStyle>',
            '</Style>',
        ]
    for _, row in df.iterrows():
        tier = row.get("risk_tier", "LOW")
        lat = row["lat"]; lon = row["lon"]
        area = row["area_ha"]
        score = row.get("risk_score", "")
        note = row.get("action", "")
        new_flag = "YES" if row.get("is_new_water") else "no"
        desc = (f"<![CDATA[<b>Risk score:</b> {score:.1f}<br/>"
                f"<b>Area:</b> {area:.3f} ha<br/>"
                f"<b>New water:</b> {new_flag}<br/>"
                f"<b>Action:</b> {note}]]>")
        lines += [
            "<Placemark>",
            f"  <name>{tier} — {area:.2f} ha</name>",
            f"  <description>{desc}</description>",
            f"  <styleUrl>#{tier}</styleUrl>",
            f"  <Point><coordinates>{lon},{lat},0</coordinates></Point>",
            "</Placemark>",
        ]
    lines += ["</Document></kml>"]
    return "\n".join(lines)


# ── Find available result files ───────────────────────────────────────────────
geojson_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.geojson")), reverse=True)

if not geojson_files:
    st.title("🦟 VectorVision — Field Dispatch")
    st.error("No results found. Run the detection pipeline first (`python main.py --mode mosquito-detect`).")
    st.stop()

# ── File selector (sidebar) ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🦟 VectorVision")
    st.caption("Field Dispatch · Vector Control")
    st.divider()

    file_labels = {os.path.basename(f): f for f in geojson_files}
    selected_label = st.selectbox(
        "Result file",
        list(file_labels.keys()),
        index=0,
        help="Select detection run to display",
    )
    selected_path = file_labels[selected_label]

    st.divider()
    st.markdown("**Filters**")
    show_tiers = st.multiselect(
        "Risk tiers", ["HIGH", "MEDIUM", "LOW"],
        default=["HIGH", "MEDIUM"],
    )
    new_only = st.toggle("New water only", value=False)
    min_area_ha = st.number_input("Min area (ha)", value=0.0, step=0.05, format="%.2f")
    st.divider()
    st.caption(
        "VectorVision · Sentinel-2 L2A\n"
        "Malaria / JE breeding site detection\n"
        "Phase 1: Pune, Maharashtra"
    )

# ── Load and filter ───────────────────────────────────────────────────────────
with st.spinner("Loading results…"):
    gdf = load_results(selected_path)

gdf["action"] = gdf.apply(_action_note, axis=1)

# Apply filters
mask = gdf["risk_tier"].isin(show_tiers)
if new_only:
    mask &= gdf["is_new_water"].astype(bool)
if min_area_ha > 0:
    mask &= gdf["area_ha"] >= min_area_ha
gdf_view = gdf[mask].copy()

# ── Header ────────────────────────────────────────────────────────────────────
col_title, col_meta = st.columns([3, 2])
with col_title:
    st.markdown("## 🦟 VectorVision — Field Dispatch")
with col_meta:
    # Infer date from filename if possible
    fname = os.path.basename(selected_path)
    phase = gdf["monsoon_phase"].iloc[0].replace("_", " ").title() if "monsoon_phase" in gdf.columns and len(gdf) else ""
    st.markdown(
        f"<div style='text-align:right; color:#888; font-size:0.85rem; padding-top:12px'>"
        f"📍 Pune, Maharashtra &nbsp;|&nbsp; {phase} &nbsp;|&nbsp; "
        f"{len(gdf):,} water bodies detected"
        f"</div>",
        unsafe_allow_html=True,
    )

# ── KPI row ───────────────────────────────────────────────────────────────────
tier_counts = gdf["risk_tier"].value_counts()
high_n  = tier_counts.get("HIGH", 0)
med_n   = tier_counts.get("MEDIUM", 0)
low_n   = tier_counts.get("LOW", 0)
total_ha = gdf["area_ha"].sum()
new_n   = int(gdf["is_new_water"].astype(bool).sum())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("🔴 HIGH Risk Sites",   f"{high_n:,}",   help="Require field inspection this week")
k2.metric("🟡 MEDIUM Risk Sites", f"{med_n:,}",    help="Verify treatment schedule")
k3.metric("🟢 LOW Risk Sites",    f"{low_n:,}",    help="Managed/permanent water — monitor")
k4.metric("🌊 Total Water Area",  f"{total_ha:.0f} ha")
k5.metric("⚠️ New Water (10 d)",  f"{new_n:,}",    help="Appeared or grew in last 10 days — highest urgency")

st.divider()

# ── Two-column layout: map + quick-stats ──────────────────────────────────────
col_map, col_stats = st.columns([3, 1])

with col_stats:
    st.markdown("#### Legend")
    st.markdown(
        """
        <div style="line-height:2.2">
        🔴 <b>HIGH</b> — New water, post-monsoon<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Inspect within 48 h<br><br>
        🟡 <b>MEDIUM</b> — Seasonal / persistent<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Verify treatment schedule<br><br>
        🟢 <b>LOW</b> — Managed / permanent<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Monitor only
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # Mini breakdown for filtered view
    st.markdown("#### Showing now")
    if gdf_view.empty:
        st.info("No sites match filters.")
    else:
        vc = gdf_view["risk_tier"].value_counts()
        for tier, colour in [("HIGH","#e63946"),("MEDIUM","#f4a261"),("LOW","#52b788")]:
            n = vc.get(tier, 0)
            ha = gdf_view[gdf_view["risk_tier"]==tier]["area_ha"].sum()
            st.markdown(
                f"<span style='color:{colour}; font-weight:700'>{tier}</span>&nbsp; "
                f"{n:,} sites &nbsp;·&nbsp; {ha:.1f} ha",
                unsafe_allow_html=True,
            )

with col_map:
    colour_map = {"HIGH": "#e63946", "MEDIUM": "#f4a261", "LOW": "#52b788"}

    if gdf_view.empty:
        st.info("No sites match the current filters.")
    else:
        # Cap size for visual clarity — use log-area for marker size
        gdf_view["_sz"] = np.clip(np.log10(gdf_view["area_m2"] / 400 + 1) * 6, 4, 22)
        gdf_view["area_m2_disp"] = gdf_view["area_m2"].round(0)
        gdf_view["risk_score_disp"] = gdf_view["risk_score"].round(1) if "risk_score" in gdf_view.columns else 0
        gdf_view["pers_pct"] = (gdf_view["persistence_score"] * 100).round(0).astype(int).astype(str) + "%"

        fig = px.scatter_mapbox(
            gdf_view,
            lat="lat", lon="lon",
            color="risk_tier",
            color_discrete_map=colour_map,
            size="_sz",
            size_max=22,
            hover_name="action",
            hover_data={
                "risk_score_disp": True,
                "area_ha": True,
                "pers_pct": True,
                "is_new_water": True,
                "lat": True,
                "lon": True,
                "_sz": False,
                "area_m2_disp": False,
            },
            labels={
                "risk_score_disp": "Risk score",
                "area_ha": "Area (ha)",
                "pers_pct": "Persistence",
                "is_new_water": "New water",
                "lat": "Latitude",
                "lon": "Longitude",
            },
            zoom=10,
            center={
                "lat": gdf_view["lat"].median(),
                "lon": gdf_view["lon"].median(),
            },
            mapbox_style="open-street-map",
        )
        fig.update_layout(
            height=500,
            margin={"r": 0, "t": 0, "l": 0, "b": 0},
            legend=dict(
                title="Risk Tier",
                orientation="h",
                yanchor="bottom", y=0.01,
                xanchor="right", x=0.99,
                bgcolor="rgba(20,20,30,0.75)",
                font=dict(color="white"),
            ),
        )
        fig.update_traces(marker=dict(opacity=0.85))
        st.plotly_chart(fig, width="stretch")

st.divider()

# ── Dispatch table ────────────────────────────────────────────────────────────
st.markdown("### Priority Dispatch List")

tab_high, tab_medium, tab_all = st.tabs([
    f"🔴 HIGH ({high_n})",
    f"🟡 MEDIUM ({med_n})",
    f"All filtered ({len(gdf_view):,})",
])

_DISPLAY_COLS = {
    "risk_score": "Score",
    "area_ha": "Area (ha)",
    "persistence_score": "Persistence",
    "is_new_water": "New water",
    "lat": "Latitude",
    "lon": "Longitude",
    "action": "Field action",
}


def _render_table(df: gpd.GeoDataFrame | pd.DataFrame, max_rows: int = 200):
    if df.empty:
        st.info("No sites in this tier.")
        return

    cols = [c for c in _DISPLAY_COLS if c in df.columns]
    tbl = df[cols].copy().head(max_rows)
    tbl = tbl.rename(columns=_DISPLAY_COLS)

    if "Score" in tbl.columns:
        tbl["Score"] = tbl["Score"].round(1)
    if "Persistence" in tbl.columns:
        tbl["Persistence"] = (tbl["Persistence"] * 100).round(0).astype(int).astype(str) + "%"
    if "New water" in tbl.columns:
        tbl["New water"] = tbl["New water"].map({True: "⚠ YES", False: "no"})

    def _row_colour(row):
        tier_col = {
            "⚠ YES": "background-color: #2a1818",
        }
        styles = [""] * len(row)
        if row.get("New water") == "⚠ YES":
            styles = ["background-color: #2a1818"] * len(row)
        return styles

    styled = (
        tbl.reset_index(drop=True)
        .style
        .apply(_row_colour, axis=1)
        .format({"Score": "{:.1f}", "Area (ha)": "{:.3f}",
                 "Latitude": "{:.5f}", "Longitude": "{:.5f}"})
        .set_properties(**{"font-size": "0.82rem"})
    )
    st.dataframe(styled, width="stretch", height=420)


with tab_high:
    high_df = gdf[gdf["risk_tier"] == "HIGH"].sort_values("risk_score", ascending=False)
    _render_table(high_df)

with tab_medium:
    med_df = gdf[gdf["risk_tier"] == "MEDIUM"].sort_values("risk_score", ascending=False)
    _render_table(med_df)

with tab_all:
    _render_table(gdf_view.sort_values("risk_score", ascending=False))

st.divider()

# ── Downloads ─────────────────────────────────────────────────────────────────
st.markdown("### Download for Field Use")
dl1, dl2, dl3 = st.columns(3)

# CSV — HIGH only by default, all columns
high_export = gdf[gdf["risk_tier"] == "HIGH"].sort_values("risk_score", ascending=False)
export_cols = ["risk_tier", "risk_score", "area_ha", "persistence_score",
               "is_new_water", "lat", "lon", "action"]
export_cols = [c for c in export_cols if c in high_export.columns]

with dl1:
    csv_bytes = (
        high_export[export_cols]
        .reset_index(drop=True)
        .to_csv(index=False)
        .encode()
    )
    st.download_button(
        "⬇️ HIGH-risk sites (CSV)",
        csv_bytes,
        file_name="pune_high_risk_sites.csv",
        mime="text/csv",
        width="stretch",
        help="Spreadsheet of all HIGH-risk sites with GPS coordinates",
    )

with dl2:
    kml_str = _build_kml(
        high_export[export_cols].reset_index(drop=True)
        if not high_export.empty
        else pd.DataFrame(columns=export_cols)
    )
    st.download_button(
        "⬇️ HIGH-risk sites (KML)",
        kml_str.encode(),
        file_name="pune_high_risk_sites.kml",
        mime="application/vnd.google-earth.kml+xml",
        width="stretch",
        help="Open in Google Maps, Google Earth, or any GIS app",
    )

with dl3:
    all_export = gdf_view[export_cols].reset_index(drop=True) if export_cols else gdf_view
    kml_all = _build_kml(all_export)
    st.download_button(
        "⬇️ All filtered sites (KML)",
        kml_all.encode(),
        file_name="pune_all_filtered_sites.kml",
        mime="application/vnd.google-earth.kml+xml",
        width="stretch",
        help="All sites matching current sidebar filters",
    )

st.divider()

# ── Quick summary for field brief ─────────────────────────────────────────────
with st.expander("📋 Weekly Field Brief (copy/paste for WhatsApp or report)"):
    phase_str = gdf["monsoon_phase"].iloc[0].replace("_", " ").title() if len(gdf) else ""
    high_new = int(high_export["is_new_water"].astype(bool).sum()) if not high_export.empty else 0
    top5 = high_export.head(5)

    brief_lines = [
        f"🦟 VectorVision — Pune Weekly Brief",
        f"Period: {phase_str} | File: {fname}",
        f"",
        f"ALERT SUMMARY",
        f"  🔴 HIGH risk:   {high_n:,} sites  ({high_new} new water)",
        f"  🟡 MEDIUM risk: {med_n:,} sites",
        f"  🟢 LOW risk:    {low_n:,} sites",
        f"  Total water:    {total_ha:.0f} ha across AOI",
        f"",
        f"TOP 5 PRIORITY SITES (inspect within 48 h)",
    ]
    for i, (_, row) in enumerate(top5.iterrows(), 1):
        brief_lines.append(
            f"  {i}. {row['lat']:.4f}°N, {row['lon']:.4f}°E  |  "
            f"{row['area_ha']:.2f} ha  |  Score {row['risk_score']:.0f}  |  "
            f"{row['action']}"
        )
    brief_lines += [
        f"",
        f"Download KML file to navigate to all HIGH-risk sites in Google Maps.",
        f"Source: Sentinel-2 L2A · VectorVision pipeline",
    ]
    brief_text = "\n".join(brief_lines)
    st.code(brief_text, language=None)
    st.download_button(
        "⬇️ Download brief (.txt)",
        brief_text.encode(),
        file_name="pune_field_brief.txt",
        mime="text/plain",
    )
