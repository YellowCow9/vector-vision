"""VectorVision — Pool Detection & Mosquito Breeding Site Pipeline
==================================================================

NAIP pool detection (original):
  python main.py --mode harvest           # fetch NAIP tile + save chips
  python main.py --mode train             # train U-Net
  python main.py --mode detect            # Gemini + NDVI classify + export CSV/KML
  python main.py --mode benchmark         # compare U-Net vs Gemini on val tiles
  python main.py --mode all               # run all steps in sequence

Sentinel-2 mosquito breeding site detection (new):
  python main.py --mode sentinel-harvest  # fetch Sentinel-2 + compute MNDWI
  python main.py --mode mosquito-detect   # water bodies + persistence + risk scoring

Options:
    --bbox        "lon_min,lat_min,lon_max,lat_max"  (default: config.NAIP_BBOX or SENTINEL2_BBOX)
    --date-range  "YYYY-MM-DD,YYYY-MM-DD"           (default: config.SENTINEL2_DATE_RANGE)
    --limit       Max tiles to harvest               (default: 250)
    --epochs      U-Net training epochs              (default: 15)
    --gemini-key  Gemini API key (or set GEMINI_API_KEY env var)
"""

import argparse
import os

from config import (
    NAIP_BBOX, TILE_LIMIT, TRAIN_EPOCHS, GEMINI_API_KEY as CONFIG_GEMINI_KEY,
    SENTINEL2_BBOX, SENTINEL2_DATE_RANGE, SENTINEL2_MAX_CLOUD,
)


# ── Mode handlers ────────────────────────────────────────────────────────────

def cmd_harvest(args):
    from data.fetch import open_catalog, search_naip, sign_item
    from data.tile import harvest_chips

    catalog = open_catalog()
    bbox = [float(x) for x in args.bbox.split(",")] if args.bbox else NAIP_BBOX
    items = search_naip(catalog, bbox=bbox)

    if not items:
        print("No NAIP items found for the given bounding box. Try a different bbox.")
        return

    # Use the most recent item
    item = items[0]
    signed_url = sign_item(item)
    print(f"NAIP item: {item.id}")
    harvest_chips(signed_url, limit=args.limit)


def cmd_train(args):
    from model.train import train
    history = train(epochs=args.epochs)
    return history


def cmd_detect(args):
    from model.train import _discover_tile_ids
    from detection.prefilter import filter_tile_ids
    from detection.gemini import detect_pools_batch
    from classification.green_filter import classify_pools
    from output.csv_writer import write_csv
    from output.kml_writer import write_kml

    all_ids = _discover_tile_ids()
    if not all_ids:
        print("No tiles found. Run harvest first: python main.py --mode harvest")
        return []

    print(f"Found {len(all_ids)} tiles.")

    # Pre-filter with NDWI to reduce Gemini API calls
    filtered_ids = filter_tile_ids(all_ids)

    api_key = args.gemini_key or os.environ.get("GEMINI_API_KEY") or CONFIG_GEMINI_KEY
    if not api_key:
        print("ERROR: No Gemini API key found. Set GEMINI_API_KEY env var or pass --gemini-key.")
        return []

    print(f"\nRunning Gemini detection on {len(filtered_ids)} tiles...")
    boxes_by_tile = detect_pools_batch(filtered_ids, api_key=api_key)

    # NDVI classification per detected pool
    all_detections = []
    for tid, boxes in boxes_by_tile.items():
        detections = classify_pools(tid, boxes)
        all_detections.extend(detections)

    green = [d for d in all_detections if d["is_green"]]
    print(f"\nTotal pools detected: {len(all_detections)}")
    print(f"Green pools (algae):  {len(green)}")

    write_csv(all_detections)
    write_kml(all_detections)
    return all_detections


def cmd_sentinel_harvest(args):
    """Fetch Sentinel-2 acquisitions for a bbox/date-range and compute MNDWI."""
    from data.fetch import open_catalog
    from data.sentinel import search_sentinel2, load_sentinel2_bands
    from data.water_index import compute_mndwi, apply_cloud_mask
    import numpy as np, os

    catalog = open_catalog()
    bbox = [float(x) for x in args.bbox.split(",")] if args.bbox else SENTINEL2_BBOX
    date_range = tuple(args.date_range.split(",")) if args.date_range else SENTINEL2_DATE_RANGE

    items = search_sentinel2(catalog, bbox, date_range, max_cloud=SENTINEL2_MAX_CLOUD)
    if not items:
        print("No Sentinel-2 items found. Try widening the date range or bbox.")
        return

    out_dir = os.path.join("output", "sentinel_cache")
    os.makedirs(out_dir, exist_ok=True)

    for item in items:
        date_str = item.datetime.strftime("%Y-%m-%d")
        print(f"\nLoading bands for {item.id} ({date_str})...")
        try:
            bands = load_sentinel2_bands(item, bbox_wgs84=bbox)
        except Exception as exc:
            print(f"  ERROR loading bands: {exc}")
            continue

        mndwi = compute_mndwi(bands["green"], bands["swir1"])
        mndwi_masked = apply_cloud_mask(mndwi, bands["scl"])

        np.save(os.path.join(out_dir, f"mndwi_{date_str}.npy"), mndwi_masked)
        np.save(os.path.join(out_dir, f"scl_{date_str}.npy"), bands["scl"])
        np.save(os.path.join(out_dir, f"green_{date_str}.npy"), bands["green"])
        np.save(os.path.join(out_dir, f"nir_{date_str}.npy"), bands["nir"])
        np.save(os.path.join(out_dir, f"red_{date_str}.npy"), bands["red"])
        np.save(os.path.join(out_dir, f"meta_{date_str}.npy"),
                {"transform": bands["transform"], "crs": str(bands["crs"])},
                allow_pickle=True)

        valid_px = int((~np.isnan(mndwi_masked)).sum())
        water_px = int((mndwi_masked > 0).sum())
        print(
            f"  Shape: {mndwi_masked.shape}  "
            f"valid pixels: {valid_px:,}  "
            f"water pixels (MNDWI>0): {water_px:,}"
        )

    print(f"\nSentinel harvest complete. {len(items)} scenes saved to {out_dir}/")


def cmd_mosquito_detect(args):
    """Detect water bodies, compute persistence, score risk, write GeoJSON + KML."""
    import os, glob
    from datetime import datetime
    import numpy as np
    from data.water_index import binary_water_mask
    from detection.water_body import detect_water_bodies, water_body_polygons
    from detection.persistence import (
        build_persistence_stack, compute_persistence_score, flag_new_water,
    )
    from scoring.risk import score_water_bodies
    from output.geojson_writer import write_geojson, write_risk_kml
    import rasterio

    cache_dir = os.path.join("output", "sentinel_cache")
    mndwi_files = sorted(glob.glob(os.path.join(cache_dir, "mndwi_*.npy")))

    if not mndwi_files:
        print(
            "No cached MNDWI files found. "
            "Run: python main.py --mode sentinel-harvest first."
        )
        return

    print(f"Found {len(mndwi_files)} cached acquisition(s).")

    water_by_date: dict[datetime, np.ndarray] = {}
    meta_latest = None

    for path in mndwi_files:
        date_str = os.path.basename(path).replace("mndwi_", "").replace(".npy", "")
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        mndwi = np.load(path)
        scl_path = path.replace("mndwi_", "scl_")
        scl = np.load(scl_path) if os.path.exists(scl_path) else np.zeros_like(mndwi, dtype=np.uint8)

        water = binary_water_mask(mndwi, scl).astype(np.float32)
        # Preserve NaN for cloud-masked pixels
        water[np.isnan(mndwi)] = np.nan
        water_by_date[dt] = water

        # Keep most recent scene's meta for georeferencing
        meta_path = path.replace("mndwi_", "meta_")
        if os.path.exists(meta_path):
            meta_latest = np.load(meta_path, allow_pickle=True).item()

    if meta_latest is None:
        print("ERROR: No metadata found. Cannot georeference output.")
        return

    # Build persistence stack + score
    stack = build_persistence_stack(water_by_date)
    persistence = compute_persistence_score(stack)

    # New-water: compare last 2 acquisitions vs. remainder as baseline
    sorted_dates = sorted(water_by_date)
    recent_keys = sorted_dates[-2:]
    baseline_keys = sorted_dates[:-2]

    if len(baseline_keys) >= 1:
        recent_stack = np.stack([water_by_date[d] for d in recent_keys], axis=0)
        baseline_stack = np.stack([water_by_date[d] for d in baseline_keys], axis=0)
        new_water = flag_new_water(recent_stack, baseline_stack)
    else:
        # Insufficient history — no new-water flagging
        new_water = np.zeros(stack.shape[1:], dtype=np.uint8)

    # Detect water bodies on most recent acquisition
    latest_mndwi_path = mndwi_files[-1]
    latest_scl_path = latest_mndwi_path.replace("mndwi_", "scl_")
    latest_nir_path = latest_mndwi_path.replace("mndwi_", "nir_")
    latest_red_path = latest_mndwi_path.replace("mndwi_", "red_")

    mndwi_latest = np.load(latest_mndwi_path)
    scl_latest = np.load(latest_scl_path) if os.path.exists(latest_scl_path) else np.zeros_like(mndwi_latest, dtype=np.uint8)
    nir_latest = np.load(latest_nir_path) if os.path.exists(latest_nir_path) else None
    red_latest = np.load(latest_red_path) if os.path.exists(latest_red_path) else None

    from data.spectral import compute_ndvi
    if nir_latest is not None and red_latest is not None:
        ndvi_latest = compute_ndvi(red_latest, nir_latest)
    else:
        ndvi_latest = np.zeros_like(mndwi_latest)

    labels = detect_water_bodies(mndwi_latest, scl_latest)
    transform = meta_latest["transform"]
    crs = meta_latest["crs"]

    gdf = water_body_polygons(labels, transform, crs)
    print(f"Detected {len(gdf)} water bodies.")

    # Determine acquisition date from latest filename for monsoon phase scoring
    latest_date_str = os.path.basename(latest_mndwi_path).replace("mndwi_", "").replace(".npy", "")
    from datetime import datetime as _dt
    acquisition_date = _dt.strptime(latest_date_str, "%Y-%m-%d")

    city_key = getattr(args, "city", "pune")
    worldpop_path = getattr(args, "worldpop", None)

    gdf = score_water_bodies(
        gdf, labels, persistence, ndvi_latest, new_water,
        acquisition_date=acquisition_date,
        city_key=city_key,
        worldpop_path=worldpop_path,
    )
    if "risk_tier" in gdf.columns:
        print(gdf["risk_tier"].value_counts().to_string())
    if "risk_score" in gdf.columns:
        print(f"Mean risk score: {gdf['risk_score'].mean():.1f}  "
              f"Max: {gdf['risk_score'].max():.1f}")

    write_geojson(gdf)
    write_risk_kml(gdf)


def cmd_benchmark(args):
    from benchmark import run_benchmark
    from model.train import _discover_tile_ids
    from config import TRAIN_SPLIT

    all_ids = _discover_tile_ids()
    if not all_ids:
        print("No tiles found. Run harvest first: python main.py --mode harvest")
        return

    split = int(len(all_ids) * TRAIN_SPLIT)
    val_ids = all_ids[split:] or all_ids[-10:]
    run_benchmark(val_ids, gemini_api_key=args.gemini_key)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="VectorVision — Green Pool Detection Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "harvest", "train", "detect", "benchmark",
                 "sentinel-harvest", "mosquito-detect"],
        default="all",
        help="Pipeline step to run (default: all)",
    )
    parser.add_argument(
        "--bbox", type=str, default=None,
        help="Bounding box as 'lon_min,lat_min,lon_max,lat_max'"
    )
    parser.add_argument(
        "--limit", type=int, default=TILE_LIMIT,
        help=f"Max tiles to harvest (default: {TILE_LIMIT})"
    )
    parser.add_argument(
        "--epochs", type=int, default=TRAIN_EPOCHS,
        help=f"U-Net training epochs (default: {TRAIN_EPOCHS})"
    )
    parser.add_argument(
        "--gemini-key", type=str, default=None,
        help="Gemini API key (overrides GEMINI_API_KEY env var)"
    )
    parser.add_argument(
        "--date-range", type=str, default=None,
        help="Date range for Sentinel-2 as 'YYYY-MM-DD,YYYY-MM-DD'"
    )
    parser.add_argument(
        "--city", type=str, default="pune",
        choices=["pune", "bangalore"],
        help="City preset for risk scoring (default: pune)"
    )
    parser.add_argument(
        "--worldpop", type=str, default=None,
        help="Path to WorldPop India 100m GeoTIFF for population proximity scoring"
    )
    args = parser.parse_args()

    if args.mode == "harvest":
        cmd_harvest(args)

    elif args.mode == "train":
        cmd_train(args)

    elif args.mode == "detect":
        cmd_detect(args)

    elif args.mode == "benchmark":
        cmd_benchmark(args)

    elif args.mode == "sentinel-harvest":
        cmd_sentinel_harvest(args)

    elif args.mode == "mosquito-detect":
        cmd_mosquito_detect(args)

    elif args.mode == "all":
        print("=" * 50)
        print("Step 1/4 — Harvest NAIP chips")
        print("=" * 50)
        cmd_harvest(args)

        print("\n" + "=" * 50)
        print("Step 2/4 — Train U-Net")
        print("=" * 50)
        cmd_train(args)

        print("\n" + "=" * 50)
        print("Step 3/4 — Gemini detect + NDVI classify")
        print("=" * 50)
        cmd_detect(args)

        print("\n" + "=" * 50)
        print("Step 4/4 — Benchmark U-Net vs Gemini")
        print("=" * 50)
        cmd_benchmark(args)


if __name__ == "__main__":
    main()
