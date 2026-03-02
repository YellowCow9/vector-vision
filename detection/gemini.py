"""Gemini Vision API pool detection wrapper.

Uses the google-genai SDK (v1 API).
Requires: pip install google-genai
          GEMINI_API_KEY environment variable (or pass api_key= explicitly)
"""

import io
import json
import os
from typing import Optional

import numpy as np
from PIL import Image

try:
    from google import genai
    from google.genai import types as genai_types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

from config import GEMINI_MODEL, GEMINI_POOL_PROMPT, RGB_DIR


def _get_client(api_key: Optional[str] = None):
    """Return a configured Gemini client."""
    if not GENAI_AVAILABLE:
        raise ImportError(
            "google-genai is not installed. Run: pip install google-genai"
        )
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set. "
            "Export it as an environment variable or pass api_key= explicitly."
        )
    return genai.Client(api_key=key)


def _rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    """Convert a (H, W, 3) uint8 array to PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _parse_response(raw: str, tile_id: int) -> list:
    """Extract JSON bbox list from Gemini text response."""
    text = raw.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1].lstrip("json").strip() if len(parts) > 1 else text
    try:
        boxes = json.loads(text)
        if not isinstance(boxes, list):
            boxes = []
    except json.JSONDecodeError:
        print(f"  [tile {tile_id}] Could not parse response: {raw[:120]!r}")
        boxes = []
    return boxes


def detect_pools_in_tile(
    tile_id: int,
    client,
    rgb_dir: str = RGB_DIR,
    prompt: str = GEMINI_POOL_PROMPT,
    model: str = GEMINI_MODEL,
) -> list:
    """
    Send one RGB tile to Gemini and return detected pool bounding boxes.

    Returns list of dicts: [{"x1": int, "y1": int, "x2": int, "y2": int}, ...]
    """
    rgb = np.load(f"{rgb_dir}/tile_{tile_id}.npy")
    img_bytes = _rgb_to_png_bytes(rgb)

    response = client.models.generate_content(
        model=model,
        contents=[
            genai_types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
            prompt,
        ],
    )
    return _parse_response(response.text, tile_id)


def detect_pools_batch(
    tile_ids: list,
    api_key: Optional[str] = None,
    rgb_dir: str = RGB_DIR,
) -> dict:
    """
    Run Gemini pool detection on a list of tile IDs.

    Returns dict mapping tile_id → list of bbox dicts.
    """
    client = _get_client(api_key)
    results = {}

    for i, tid in enumerate(tile_ids):
        print(f"  Gemini [{i+1}/{len(tile_ids)}] tile {tid}...", end=" ", flush=True)
        try:
            boxes = detect_pools_in_tile(tid, client=client, rgb_dir=rgb_dir)
            print(f"{len(boxes)} pool(s) found.")
        except Exception as exc:
            print(f"ERROR: {exc}")
            boxes = []
        results[tid] = boxes

    return results
