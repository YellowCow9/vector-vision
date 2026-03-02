"""Benchmark U-Net vs Gemini Vision API on the validation tile set.

Ground truth: Geometry Guard pseudo-labels (same labels used to train U-Net).

Metrics:
  1. Pixel IoU  — circular / for reference only (U-Net is trained on these labels)
  2. Centroid F1 + NDVI Confirmation Rate — representation-neutral fair benchmark

Usage:
    python benchmark.py                          # auto-discover val tiles
    python benchmark.py --tile-ids 40,41,42,...  # explicit tile list
    python benchmark.py --gemini-key YOUR_KEY    # override env var
    python benchmark.py --centroid-tolerance 50  # widen match window
"""

import argparse
import math
import os

import numpy as np
import torch

from config import (
    MODEL_CHECKPOINT_DIR, MASKS_DIR, NDVI_DIR,
    CENTROID_TOLERANCE, NDVI_WATER_CONFIRM, NDVI_FRAC_CONFIRM,
    TRAIN_SPLIT,
    GEMINI_API_KEY as CONFIG_GEMINI_KEY,
)
from model.unet import build_unet
from model.train import predict_tile, postprocess_mask, _discover_tile_ids
from detection.prefilter import filter_tile_ids
from detection.gemini import detect_pools_batch
from metrics.fair_benchmark import evaluate_tile, aggregate_results


# ── Helpers ─────────────────────────────────────────────────────────────────

def _load_gt_mask(tile_id: int) -> np.ndarray:
    return np.load(f"{MASKS_DIR}/tile_{tile_id}_mask.npy")


def _load_ndvi(tile_id: int) -> np.ndarray:
    return np.load(f"{NDVI_DIR}/tile_{tile_id}.npy")


_BBOX_KEYS = {"x1", "y1", "x2", "y2"}

def _bboxes_to_mask(bboxes: list, shape: tuple) -> np.ndarray:
    """Rasterize a list of bbox dicts into a binary mask of given (H, W) shape."""
    mask = np.zeros(shape, dtype=np.uint8)
    for b in bboxes:
        if not isinstance(b, dict) or not _BBOX_KEYS.issubset(b):
            continue  # skip malformed entries
        y1 = max(0, int(b["y1"]))
        y2 = min(shape[0], int(b["y2"]))
        x1 = max(0, int(b["x1"]))
        x2 = min(shape[1], int(b["x2"]))
        mask[y1:y2, x1:x2] = 1
    return mask


def pixel_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    intersection = int((pred & gt).sum())
    union = int((pred | gt).sum())
    return intersection / (union + 1e-10)


# ── Fair benchmark print helpers ─────────────────────────────────────────────

def _print_fair_table(per_tile: list, tolerance: float, ndvi_thresh: float, frac_thresh: float) -> None:
    """Print per-tile Centroid F1 + NDVI Confirmation Rate table."""
    print("\n" + "=" * 72)
    print("  FAIR BENCHMARK: Centroid F1 + NDVI Confirmation Rate")
    print(
        f"  Centroid tolerance: {tolerance:.0f}px  |  "
        f"NDVI water threshold: {ndvi_thresh}  |  "
        f"Fraction: {frac_thresh}"
    )
    print("=" * 72)
    hdr = f"{'Tile':>6}  {'GT':>4}  {'U-TP':>4} {'U-FP':>4} {'U-FN':>4}  {'G-TP':>4} {'G-FP':>4} {'G-FN':>4}  {'U-NDVI%':>8} {'G-NDVI%':>8}"
    print(hdr)
    print("\u2500" * 72)
    for t in per_tile:
        u_ndvi = t["unet_ndvi_confirmed"] / t["unet_n_detections"] * 100 if t["unet_n_detections"] > 0 else float("nan")
        g_ndvi = t["gemini_ndvi_confirmed"] / t["gemini_n_detections"] * 100 if t["gemini_n_detections"] > 0 else float("nan")
        u_ndvi_str = f"{u_ndvi:>7.1f}%" if not math.isnan(u_ndvi) else "    nan"
        g_ndvi_str = f"{g_ndvi:>7.1f}%" if not math.isnan(g_ndvi) else "    nan"
        print(
            f"{t['tile_id']:>6}  {t['gt_n_pools']:>4}  "
            f"{t['unet_tp']:>4} {t['unet_fp']:>4} {t['unet_fn']:>4}  "
            f"{t['gemini_tp']:>4} {t['gemini_fp']:>4} {t['gemini_fn']:>4}  "
            f"{u_ndvi_str}  {g_ndvi_str}"
        )
    print("\u2500" * 72)


def _print_summary(agg: dict) -> None:
    """Print aggregated Centroid F1 + NDVI Confirmation Rate summary."""
    u = agg["unet"]
    g = agg["gemini"]

    u_ndvi = u["ndvi_precision"]
    g_ndvi = g["ndvi_precision"]
    u_ndvi_str = f"{u_ndvi * 100:>5.1f}%" if not math.isnan(u_ndvi) else "   nan"
    g_ndvi_str = f"{g_ndvi * 100:>5.1f}%" if not math.isnan(g_ndvi) else "   nan"

    sep = "\u2500" * 54
    print(f"\n{'METRIC':<30}  {'U-Net':>10}  {'Gemini':>10}")
    print(sep)
    print(f"{'Centroid F1':<30}  {u['f1']:>10.4f}  {g['f1']:>10.4f}")
    print(f"{'  Precision':<30}  {u['precision']:>10.4f}  {g['precision']:>10.4f}")
    print(f"{'  Recall':<30}  {u['recall']:>10.4f}  {g['recall']:>10.4f}")
    ut = u["totals"]
    gt_ = g["totals"]
    tp_fp_fn_u = f"{ut['tp']}/{ut['fp']}/{ut['fn']}"
    tp_fp_fn_g = f"{gt_['tp']}/{gt_['fp']}/{gt_['fn']}"
    print(f"{'  TP / FP / FN':<30}  {tp_fp_fn_u:>10}  {tp_fp_fn_g:>10}")
    print(f"{'NDVI Confirmation Rate':<30}  {u_ndvi_str:>10}  {g_ndvi_str:>10}")
    confirmed_u = f"{ut['ndvi_confirmed']}/{ut['n_detections']}"
    confirmed_g = f"{gt_['ndvi_confirmed']}/{gt_['n_detections']}"
    print(f"{'  Confirmed / Total':<30}  {confirmed_u:>10}  {confirmed_g:>10}")

    print()
    f1_winner = "U-Net" if u["f1"] >= g["f1"] else "Gemini"
    if math.isnan(u_ndvi) and math.isnan(g_ndvi):
        ndvi_winner = "n/a"
    elif math.isnan(u_ndvi):
        ndvi_winner = "Gemini"
    elif math.isnan(g_ndvi):
        ndvi_winner = "U-Net"
    else:
        ndvi_winner = "U-Net" if u_ndvi >= g_ndvi else "Gemini"
    print(f"  Centroid F1 winner:            {f1_winner}")
    print(f"  NDVI Confirmation Rate winner: {ndvi_winner}")


# ── Main benchmark ──────────────────────────────────────────────────────────

def run_benchmark(
    tile_ids: list,
    gemini_api_key: str = None,
    centroid_tolerance: float = CENTROID_TOLERANCE,
) -> dict:
    """
    Evaluate U-Net and Gemini on the given tile IDs.

    Prints:
      - Per-tile pixel IoU table (circular — for reference only)
      - Per-tile Centroid F1 + NDVI Confirmation Rate table (fair benchmark)
      - Aggregated summary

    Returns:
        {
            "unet_mean_iou": float,
            "gemini_mean_iou": float,
            "fair": { "unet": {...}, "gemini": {...} }   # from aggregate_results()
        }
    """
    print("\n" + "=" * 72)
    print("  BENCHMARK: U-Net  vs.  Gemini Vision API")
    print("  Ground truth: Geometry Guard pseudo-labels")
    print("=" * 72)

    # ── Load U-Net ────────────────────────────────────────────────────
    model, device = build_unet()
    ckpt = os.path.join(MODEL_CHECKPOINT_DIR, "best_unet.pth")
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        print(f"U-Net: loaded checkpoint {ckpt}")
    else:
        print(f"U-Net: WARNING — no checkpoint at {ckpt}. Using random weights.")

    # ── Gemini detection ──────────────────────────────────────────────
    gemini_boxes: dict = {}
    api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY") or CONFIG_GEMINI_KEY
    if api_key:
        filtered = filter_tile_ids(tile_ids)
        print(f"\nRunning Gemini on {len(filtered)} pre-filtered tiles...")
        gemini_boxes = detect_pools_batch(filtered, api_key=api_key)
    else:
        print("\nNo Gemini API key found — Gemini results will be empty for all tiles.")

    # ── Pixel IoU loop (circular — for reference only) ────────────────
    unet_ious, gemini_ious = [], []
    iou_rows = []

    for tid in tile_ids:
        gt = _load_gt_mask(tid)

        unet_pred = postprocess_mask(predict_tile(model, tid, device))
        u_iou = pixel_iou(unet_pred, gt)

        boxes = gemini_boxes.get(tid, [])
        g_mask = _bboxes_to_mask(boxes, gt.shape)
        g_iou = pixel_iou(g_mask, gt)

        unet_ious.append(u_iou)
        gemini_ious.append(g_iou)
        iou_rows.append((tid, u_iou, g_iou, len(boxes)))

    # Print IoU table
    print(f"\n{'Tile':>6}  {'U-Net IoU':>10}  {'Gemini IoU':>10}  {'Winner':>8}  {'Gemini Boxes':>12}")
    print("  NOTE: Pixel IoU is circular for U-Net (trained on GT) — for reference only")
    print("\u2500" * 64)
    for tid, u_iou, g_iou, n_boxes in iou_rows:
        winner = "U-Net" if u_iou > g_iou else ("Gemini" if g_iou > u_iou else "tie")
        print(f"{tid:>6}  {u_iou:>10.4f}  {g_iou:>10.4f}  {winner:>8}  {n_boxes:>12}")
    print("\u2500" * 64)
    mean_u = sum(unet_ious) / len(unet_ious)
    mean_g = sum(gemini_ious) / len(gemini_ious)
    print(f"{'MEAN':>6}  {mean_u:>10.4f}  {mean_g:>10.4f}")

    # ── Fair benchmark loop ───────────────────────────────────────────
    per_tile_fair = []
    for tid in tile_ids:
        gt = _load_gt_mask(tid)
        ndvi = _load_ndvi(tid)
        unet_pred = postprocess_mask(predict_tile(model, tid, device))
        boxes = gemini_boxes.get(tid, [])

        result = evaluate_tile(
            tile_id=tid,
            gt_mask=gt,
            ndvi=ndvi,
            unet_mask=unet_pred,
            gemini_bboxes=boxes,
            tolerance=centroid_tolerance,
            ndvi_thresh=NDVI_WATER_CONFIRM,
            frac_thresh=NDVI_FRAC_CONFIRM,
        )
        per_tile_fair.append(result)

    agg = aggregate_results(per_tile_fair)

    _print_fair_table(per_tile_fair, centroid_tolerance, NDVI_WATER_CONFIRM, NDVI_FRAC_CONFIRM)
    _print_summary(agg)

    return {
        "unet_mean_iou": mean_u,
        "gemini_mean_iou": mean_g,
        "fair": agg,
    }


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark U-Net vs Gemini")
    parser.add_argument(
        "--tile-ids", type=str, default=None,
        help="Comma-separated list of tile IDs to evaluate (default: validation split)"
    )
    parser.add_argument("--gemini-key", type=str, default=None)
    parser.add_argument(
        "--centroid-tolerance", type=float, default=CENTROID_TOLERANCE,
        help=f"Max centroid distance (px) for a valid match (default: {CENTROID_TOLERANCE})"
    )
    args = parser.parse_args()

    if args.tile_ids:
        ids = [int(x) for x in args.tile_ids.split(",")]
    else:
        all_ids = _discover_tile_ids()
        if not all_ids:
            print("No tiles found. Run harvest first: python main.py --mode harvest")
            raise SystemExit(1)
        split = int(len(all_ids) * TRAIN_SPLIT)
        ids = all_ids[split:] or all_ids[-10:]

    run_benchmark(ids, gemini_api_key=args.gemini_key, centroid_tolerance=args.centroid_tolerance)
