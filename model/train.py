"""Training and validation loop for the U-Net pool segmenter.

Fixes vs. the original Colab script:
  - DataLoader is created before the training loop (was missing)
  - Full validation pass added (model.eval() + torch.no_grad())
  - IoU and F1 metrics computed on val set each epoch
  - ReduceLROnPlateau scheduler to push loss lower automatically
  - Best checkpoint saved based on val IoU
"""

import os

import numpy as np
import torch
import torch.optim as optim
from skimage import measure, morphology
from torch.utils.data import DataLoader

from config import (
    TRAIN_EPOCHS, TRAIN_BATCH_SIZE, TRAIN_LR,
    TRAIN_SPLIT, HYBRID_LOSS_POS_WEIGHT,
    MODEL_CHECKPOINT_DIR, IMAGES_DIR,
    POOL_AREA_MIN, POOL_AREA_MAX, POOL_CIRCULARITY_MIN,
    UNET_POST_DISK_RADIUS,
)
from model.dataset import PoolDataset
from model.loss import HybridLoss
from model.unet import build_unet


# ── Metrics ────────────────────────────────────────────────────────────────

def iou_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    preds = (torch.sigmoid(logits) > threshold).float()
    intersection = (preds * targets).sum().item()
    union = (preds + targets).clamp(0, 1).sum().item()
    return intersection / (union + 1e-10)


def f1_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    preds = (torch.sigmoid(logits) > threshold).float()
    tp = (preds * targets).sum().item()
    fp = (preds * (1 - targets)).sum().item()
    fn = ((1 - preds) * targets).sum().item()
    return 2 * tp / (2 * tp + fp + fn + 1e-10)


# ── Data helpers ────────────────────────────────────────────────────────────

def _discover_tile_ids(images_dir: str = IMAGES_DIR) -> list:
    """Scan images_dir for saved tile .npy files and return sorted IDs."""
    ids = []
    if not os.path.isdir(images_dir):
        return ids
    for fname in os.listdir(images_dir):
        if fname.startswith("tile_") and fname.endswith(".npy"):
            try:
                ids.append(int(fname.replace("tile_", "").replace(".npy", "")))
            except ValueError:
                pass
    return sorted(ids)


def build_dataloaders(tile_ids: list = None, batch_size: int = TRAIN_BATCH_SIZE):
    """
    Split tile IDs into train/val sets and return (train_loader, val_loader).

    If tile_ids is None, IDs are auto-discovered from IMAGES_DIR.
    """
    if tile_ids is None:
        tile_ids = _discover_tile_ids()
    if not tile_ids:
        raise RuntimeError(
            f"No tiles found in '{IMAGES_DIR}'. "
            "Run the harvest step first (python main.py --mode harvest)."
        )

    split = int(len(tile_ids) * TRAIN_SPLIT)
    train_ids = tile_ids[:split]
    val_ids = tile_ids[split:]

    train_ds = PoolDataset(train_ids, augment=True)
    val_ds   = PoolDataset(val_ids,   augment=False)

    pin = torch.cuda.is_available()  # pin_memory only works on CUDA, not MPS
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=pin)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    print(f"Train: {len(train_ids)} tiles  |  Val: {len(val_ids)} tiles")
    return train_loader, val_loader


# ── Training loop ───────────────────────────────────────────────────────────

def train(
    epochs: int = TRAIN_EPOCHS,
    batch_size: int = TRAIN_BATCH_SIZE,
    lr: float = TRAIN_LR,
    pos_weight: float = HYBRID_LOSS_POS_WEIGHT,
    tile_ids: list = None,
    checkpoint_dir: str = MODEL_CHECKPOINT_DIR,
) -> dict:
    """
    Full training + validation loop.

    Saves the best checkpoint (by val IoU) to checkpoint_dir/best_unet.pth.

    Returns:
        History dict with keys: train_loss, val_loss, val_iou, val_f1.
        Each value is a list of per-epoch floats.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    model, device = build_unet()
    criterion = HybridLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5
    )

    train_loader, val_loader = build_dataloaders(tile_ids, batch_size)

    history = {"train_loss": [], "val_loss": [], "val_iou": [], "val_f1": []}
    best_val_iou = 0.0
    best_ckpt = os.path.join(checkpoint_dir, "best_unet.pth")

    print(f"\nTraining on {device} for {epochs} epochs")
    print("=" * 65)

    for epoch in range(epochs):

        # ── Train ─────────────────────────────────────────────────────
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_loss = running_loss / len(train_loader)

        # ── Validate ──────────────────────────────────────────────────
        model.eval()
        val_loss = val_iou = val_f1 = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, masks).item()
                val_iou  += iou_score(outputs, masks)
                val_f1   += f1_score(outputs, masks)

        n = len(val_loader)
        val_loss /= n
        val_iou  /= n
        val_f1   /= n

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_iou)
        history["val_f1"].append(val_f1)

        ckpt_marker = ""
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), best_ckpt)
            ckpt_marker = "  ← best"

        print(
            f"Epoch [{epoch+1:>2}/{epochs}]  "
            f"train={train_loss:.4f}  "
            f"val={val_loss:.4f}  "
            f"IoU={val_iou:.4f}  "
            f"F1={val_f1:.4f}"
            f"{ckpt_marker}"
        )

    print("=" * 65)
    print(f"Done. Best val IoU: {best_val_iou:.4f}  |  Checkpoint: {best_ckpt}")
    return history


# ── Inference helper ────────────────────────────────────────────────────────

def predict_tile(model, tile_id: int, device: torch.device, threshold: float = 0.5) -> np.ndarray:
    """
    Run the U-Net on a single saved tile.

    Returns a (H, W) binary uint8 prediction mask.
    """
    x = np.load(f"{IMAGES_DIR}/tile_{tile_id}.npy").astype(np.float32)
    x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(x_tensor)
        pred = (torch.sigmoid(logits) > threshold).cpu().numpy().squeeze()

    return pred.astype(np.uint8)


def postprocess_mask(mask: np.ndarray, disk_radius: int = UNET_POST_DISK_RADIUS) -> np.ndarray:
    """
    Clean up a raw U-Net prediction mask to mirror geometry_guard filtering.

    Steps:
      1. Morphological closing (disk_radius px) — bridges pixel gaps between
         fragments of the same pool, merging scattered islands into solid blobs.
      2. Area filter [POOL_AREA_MIN, POOL_AREA_MAX] — removes tiny noise blobs
         and implausibly large regions.
      3. Circularity filter >= POOL_CIRCULARITY_MIN — removes elongated
         non-pool shapes (roads, rooflines, shadows).

    This mirrors exactly what geometry_guard() applies to the raw NDVI mask
    when generating GT pseudo-labels, ensuring prediction and GT are filtered
    by the same criteria.

    Args:
        mask:        (H, W) uint8 or bool binary prediction mask.
        disk_radius: Closing structuring element radius in pixels.

    Returns:
        Filtered binary uint8 mask.
    """
    closed = morphology.binary_closing(mask.astype(bool), morphology.disk(disk_radius))
    labels = measure.label(closed)
    out = np.zeros_like(mask, dtype=np.uint8)
    for prop in measure.regionprops(labels):
        if POOL_AREA_MIN <= prop.area <= POOL_AREA_MAX:
            circ = (4 * np.pi * prop.area) / (prop.perimeter ** 2 + 1e-10)
            if circ >= POOL_CIRCULARITY_MIN:
                out[labels == prop.label] = 1
    return out
