"""Export detected pool results to KML for use in Google Earth / Maps.

Detections must have 'lat' and 'lon' fields to be included.
Green pools are styled differently from clean pools.
"""

import os

from config import OUTPUT_KML, OUTPUT_DIR

_KML_HEADER = """\
<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
  <name>VectorVision — Green Pool Detections</name>
  <Style id="greenPool">
    <IconStyle>
      <color>ff00aa00</color>
      <scale>1.2</scale>
    </IconStyle>
  </Style>
  <Style id="cleanPool">
    <IconStyle>
      <color>ff0055ff</color>
      <scale>0.8</scale>
    </IconStyle>
  </Style>
"""

_KML_FOOTER = """\
</Document>
</kml>"""


def write_kml(detections: list, path: str = OUTPUT_KML) -> str:
    """
    Write detections with lat/lon to KML.

    Green pools → green icon (styleId=greenPool)
    Clean pools → blue icon  (styleId=cleanPool)

    Detections without lat/lon are skipped with a warning.

    Returns the path written.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    placemarks = []
    skipped = 0

    for d in detections:
        if "lat" not in d or "lon" not in d:
            skipped += 1
            continue

        is_green = d.get("is_green", False)
        style_id = "greenPool" if is_green else "cleanPool"
        label = "GREEN" if is_green else "clean"
        ndvi_str = f"{d.get('mean_ndvi', 0.0):.4f}"
        name = f"Tile {d.get('tile_id', '?')} — {label} (NDVI {ndvi_str})"

        placemarks.append(
            f"  <Placemark>\n"
            f"    <name>{name}</name>\n"
            f"    <styleUrl>#{style_id}</styleUrl>\n"
            f"    <Point><coordinates>{d['lon']},{d['lat']},0</coordinates></Point>\n"
            f"  </Placemark>"
        )

    with open(path, "w") as f:
        f.write(_KML_HEADER)
        f.write("\n".join(placemarks))
        f.write("\n")
        f.write(_KML_FOOTER)

    if skipped:
        print(f"  Note: {skipped} detections skipped (missing lat/lon — add georeferencing).")

    green_count = sum(1 for d in detections if d.get("is_green"))
    print(
        f"KML written: {path}  "
        f"({len(placemarks)} placemarks, {green_count} green)"
    )
    return path
