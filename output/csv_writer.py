"""Export detected pool results to CSV."""

import csv
import os

from config import OUTPUT_CSV, OUTPUT_DIR


def write_csv(detections: list, path: str = OUTPUT_CSV) -> str:
    """
    Write a list of detection dicts to CSV.

    Expected keys per row: tile_id, x1, y1, x2, y2, mean_ndvi, is_green.
    Optional keys (if georeferenced): lat, lon.

    Returns the path written.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not detections:
        print("No detections to write.")
        return path

    fieldnames = list(detections[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detections)

    green_count = sum(1 for d in detections if d.get("is_green"))
    print(
        f"CSV written: {path}  "
        f"({len(detections)} pools, {green_count} green)"
    )
    return path
