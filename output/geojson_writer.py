"""Export risk-scored water body detections to GeoJSON and KML."""

from __future__ import annotations

import os

import geopandas as gpd

from config import OUTPUT_DIR

# Risk tier → KML ABGR colour (Google Earth format: aabbggrr)
_TIER_COLOUR = {
    "HIGH":   "ff0000ff",   # red
    "MEDIUM": "ff00aaff",   # orange-yellow
    "LOW":    "ff00ff00",   # green
}

_KML_HEADER = """\
<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
  <name>VectorVision — Mosquito Breeding Site Risk</name>
  <Style id="HIGH">
    <IconStyle><color>ff0000ff</color><scale>1.4</scale></IconStyle>
    <LabelStyle><color>ff0000ff</color></LabelStyle>
  </Style>
  <Style id="MEDIUM">
    <IconStyle><color>ff00aaff</color><scale>1.1</scale></IconStyle>
    <LabelStyle><color>ff00aaff</color></LabelStyle>
  </Style>
  <Style id="LOW">
    <IconStyle><color>ff00ff00</color><scale>0.8</scale></IconStyle>
    <LabelStyle><color>ff00ff00</color></LabelStyle>
  </Style>
"""

_KML_FOOTER = """\
</Document>
</kml>"""


def write_geojson(gdf: gpd.GeoDataFrame, path: str | None = None) -> str:
    """Write risk-scored water bodies to a GeoJSON file.

    Args:
        gdf:  GeoDataFrame from score_water_bodies().  Must have a geometry
              column and risk scoring columns.
        path: Output file path.  Defaults to OUTPUT_DIR/mosquito_risk.geojson.

    Returns:
        Absolute path of the written file.
    """
    if path is None:
        path = os.path.join(OUTPUT_DIR, "mosquito_risk.geojson")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    # Ensure output is in WGS-84 for standard GeoJSON
    out = gdf.copy()
    if out.crs is not None and out.crs.to_epsg() != 4326:
        out = out.to_crs(epsg=4326)

    out.to_file(path, driver="GeoJSON")
    tier_counts = out["risk_tier"].value_counts().to_dict() if "risk_tier" in out.columns else {}
    print(
        f"GeoJSON written: {path}  "
        f"({len(out)} water bodies  {tier_counts})"
    )
    return path


def write_risk_kml(gdf: gpd.GeoDataFrame, path: str | None = None) -> str:
    """Write risk-scored water bodies to a KML file with colour-coded tiers.

    Each water body is represented by a Placemark at its centroid.  Colour
    coding: red = HIGH, orange = MEDIUM, green = LOW.

    Args:
        gdf:  GeoDataFrame with risk columns (risk_tier, area_m2,
              persistence_score, is_new_water, algae_signal).
        path: Output file path.  Defaults to OUTPUT_DIR/mosquito_risk.kml.

    Returns:
        Absolute path of the written file.
    """
    if path is None:
        path = os.path.join(OUTPUT_DIR, "mosquito_risk.kml")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    # Project to WGS-84 for lat/lon coordinates
    out = gdf.copy()
    if out.crs is not None and out.crs.to_epsg() != 4326:
        out = out.to_crs(epsg=4326)

    placemarks = []
    for _, row in out.iterrows():
        tier = row.get("risk_tier", "LOW")
        centroid = row.geometry.centroid
        lon, lat = centroid.x, centroid.y

        area = row.get("area_m2", 0.0)
        persist = row.get("persistence_score", 0.0)
        new_w = row.get("is_new_water", False)
        algae = row.get("algae_signal", float("nan"))
        shape_type = row.get("shape_type", "")

        algae_str = f"{algae:.3f}" if algae == algae else "n/a"  # NaN check
        name = f"{tier} — {shape_type} {area:.0f} m²"

        description = (
            f"<![CDATA["
            f"<b>Risk tier:</b> {tier}<br/>"
            f"<b>Shape:</b> {shape_type}<br/>"
            f"<b>Area:</b> {area:.0f} m²<br/>"
            f"<b>Persistence:</b> {persist:.2f}<br/>"
            f"<b>New water:</b> {new_w}<br/>"
            f"<b>Algae signal (NDVI):</b> {algae_str}"
            f"]]>"
        )

        placemarks.append(
            f"  <Placemark>\n"
            f"    <name>{name}</name>\n"
            f"    <description>{description}</description>\n"
            f"    <styleUrl>#{tier}</styleUrl>\n"
            f"    <Point><coordinates>{lon},{lat},0</coordinates></Point>\n"
            f"  </Placemark>"
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write(_KML_HEADER)
        f.write("\n".join(placemarks))
        f.write("\n")
        f.write(_KML_FOOTER)

    tier_counts = out["risk_tier"].value_counts().to_dict() if "risk_tier" in out.columns else {}
    print(
        f"KML written: {path}  "
        f"({len(placemarks)} placemarks  {tier_counts})"
    )
    return path
