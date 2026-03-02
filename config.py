"""Central configuration for all pipeline parameters."""

# ── Planetary Computer ──────────────────────────────────────────────────────
NAIP_COLLECTION = "naip"
NAIP_BBOX = [-119.70, 36.82, -119.68, 36.84]  # Fresno-area suburb, CA
NAIP_MAX_ITEMS = 10

# ── Sentinel-2 ───────────────────────────────────────────────────────────────
SENTINEL2_COLLECTION  = "sentinel-2-l2a"
SENTINEL2_MAX_CLOUD   = 40          # % cloud cover (raised to 40 for India monsoon cloud cover)
SENTINEL2_BANDS       = ["B03", "B04", "B08", "B11", "SCL"]
SENTINEL2_RESOLUTION  = 10          # metres per pixel (native 10 m bands)

# Default AOI — Pune, Maharashtra, India (post-monsoon peak risk window)
SENTINEL2_BBOX        = [73.7, 18.4, 74.0, 18.7]
SENTINEL2_DATE_RANGE  = ("2023-10-01", "2023-12-31")  # post-monsoon: highest Anopheles risk

# ── City Registry ─────────────────────────────────────────────────────────────
# Each city entry:
#   bbox             : [W, S, E, N] in WGS84
#   name             : human-readable label
#   monsoon_start    : (month, day) onset of active monsoon
#   monsoon_end      : (month, day) withdrawal of active monsoon
#   high_risk_window : ((month, day), (month, day)) post-monsoon trapped-water period
CITIES = {
    "pune": {
        "bbox": [73.7, 18.4, 74.0, 18.7],
        "name": "Pune, Maharashtra",
        "monsoon_start": (6, 1),     # June 1  — Southwest monsoon onset
        "monsoon_end":   (9, 30),    # September 30 — monsoon withdrawal
        "high_risk_window": ((10, 1), (12, 31)),  # post-monsoon: trapped water = peak malaria
    },
    "bangalore": {
        "bbox": [77.4, 12.8, 77.8, 13.1],
        "name": "Bangalore, Karnataka",
        "monsoon_start": (6, 1),
        "monsoon_end":   (10, 31),   # Southwest monsoon withdraws ~late October
        "high_risk_window": ((11, 1), (1, 31)),   # November–January
    },
}

# ── Water Detection ──────────────────────────────────────────────────────────
MNDWI_THRESHOLD       = 0.0         # > 0.0 = open water (strict)
WATER_MIN_AREA_M2     = 400         # 4 pixels at 10 m = 20 m × 20 m minimum
WATER_MAX_AREA_M2     = 20_000_000  # 20 km² upper bound (India has large tanks/reservoirs)

# ── Persistence / Temporal Risk ───────────────────────────────────────────────
PERSISTENCE_WINDOW_DAYS  = 30       # acquisitions in this window for persistence score
PERSISTENCE_HIGH         = 0.5      # ≥ 50% of acquisitions = persistent water
NEW_WATER_LOOKBACK_DAYS  = 10       # Anopheles lifecycle ~7–10 days in India's warmer climate
                                    # (shorter than Sacramento 14-day window)

# ── India Risk Score Calibration ─────────────────────────────────────────────
# Continuous score S ∈ [0, 100] — see scoring/risk.py for full weighted formula.
# Thresholds subject to calibration once Pune field data is available.
RISK_HIGH_THRESHOLD   = 65          # S ≥ 65  → HIGH  (priority field inspection)
RISK_MEDIUM_THRESHOLD = 35          # 35 ≤ S < 65 → MEDIUM;  S < 35 → LOW

# Factor weights (must sum to 1.0)
RISK_WEIGHT_POP_PROXIMITY  = 0.35   # Who is at risk? (WorldPop density)
RISK_WEIGHT_TEMPORAL       = 0.30   # When is the water present? (new water + monsoon phase)
RISK_WEIGHT_PERSISTENCE    = 0.20   # How stable is the breeding site? (bell-curve)
RISK_WEIGHT_SIZE           = 0.10   # How large is the habitat? (log-scaled)
RISK_WEIGHT_WATER_CLARITY  = 0.05   # Anopheles-preferred clear water? (inverted NDVI)

# ── WorldPop Population Density ───────────────────────────────────────────────
# WorldPop India 100m GeoTIFF: stores population count per 100×100m pixel.
# Download from: https://www.worldpop.org/geodata/summary?id=24777
WORLDPOP_SATURATION_DENSITY = 8_000   # ppl / km²  (medium-density Pune residential = saturation)
WORLDPOP_BUFFER_M           = 500     # radius (m) around water body centroid for pop sampling

# ── Benchmark ────────────────────────────────────────────────────────────────
CULEX_FLIGHT_RANGE_M  = 500         # buffer radius for trap/case correlation (m)
CENTROID_TOLERANCE_M  = 30          # match tolerance for geo validation (m)

# ── Tiling ──────────────────────────────────────────────────────────────────
TILE_SIZE = 512
STRIDE = 400
TILE_LIMIT = 250

# ── Spectral Thresholds ─────────────────────────────────────────────────────
NDVI_THRESHOLD = -0.25   # below this → water/pool (no vegetation)
NDWI_THRESHOLD = 0.0     # above this → open water  (Green - NIR) / (Green + NIR)

# Fair benchmark thresholds (looser than GT generation; accommodates bbox edges)
CENTROID_TOLERANCE = 30.0   # px; max centroid distance for a match (30m at 1m/pixel)
NDVI_WATER_CONFIRM = -0.10  # NDVI threshold for per-detection water confirmation
NDVI_FRAC_CONFIRM  = 0.20   # min fraction of detection pixels below NDVI_WATER_CONFIRM

# U-Net post-processing (mirrors geometry_guard filtering on raw predictions)
UNET_POST_DISK_RADIUS = 3   # morphological closing radius (px) to merge fragmented blobs

# ── Geometry Guard (pseudo-label generation) ────────────────────────────────
POOL_AREA_MIN = 40        # pixels
POOL_AREA_MAX = 1500      # pixels
POOL_CIRCULARITY_MIN = 0.3

# ── U-Net Training ──────────────────────────────────────────────────────────
UNET_IN_CHANNELS = 4          # R, G, B, NIR
UNET_ENCODER = "resnet34"
UNET_ENCODER_WEIGHTS = "imagenet"
UNET_CLASSES = 1
TRAIN_EPOCHS = 15
TRAIN_BATCH_SIZE = 4
TRAIN_LR = 0.0001
TRAIN_SPLIT = 0.8             # fraction used for training
HYBRID_LOSS_POS_WEIGHT = 15.0 # handles class imbalance (pools = rare pixels)

# ── Gemini API ──────────────────────────────────────────────────────────────
GEMINI_API_KEY = "AIzaSyASj2QtQX8E9ePbQS8nb_5nKmMFkDOpLn4"
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_POOL_PROMPT = (
    "You are analyzing an aerial NAIP satellite image at 1m/pixel resolution. "
    "Identify all swimming pools visible in the image. "
    "Return ONLY a JSON array of bounding boxes in the format: "
    '[{"x1": int, "y1": int, "x2": int, "y2": int}, ...] '
    "where coordinates are pixel positions within the image. "
    "If no pools are found, return an empty array []."
)

# ── Paths ───────────────────────────────────────────────────────────────────
CHIPS_DIR = "chips"
IMAGES_DIR = f"{CHIPS_DIR}/images"   # 4-channel (R, G, B, NIR) .npy chips
NDVI_DIR = f"{CHIPS_DIR}/ndvi"       # NDVI .npy chips
MASKS_DIR = f"{CHIPS_DIR}/masks"     # binary pseudo-label masks
RGB_DIR = f"{CHIPS_DIR}/rgb"         # uint8 RGB .npy chips (for Gemini)
MODEL_CHECKPOINT_DIR = "checkpoints"
OUTPUT_DIR = "output"

# ── Output ──────────────────────────────────────────────────────────────────
OUTPUT_CSV = f"{OUTPUT_DIR}/green_pools.csv"
OUTPUT_KML = f"{OUTPUT_DIR}/green_pools.kml"
