"""PoolDataset — PyTorch Dataset for U-Net training."""

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from config import IMAGES_DIR, MASKS_DIR


class PoolDataset(Dataset):
    """
    Yields (4-channel image tensor, binary mask tensor) pairs.

    Images:  (4, H, W) float32 in [0, 1]  — R, G, B, NIR bands
    Masks:   (1, H, W) float32 binary     — 1 = pool, 0 = background

    Augmentations (when augment=True):
      - Random horizontal flip
      - Random vertical flip
      - Random 90-degree rotation (0, 90, 180, 270)
    """

    def __init__(self, indices: list, augment: bool = False):
        self.indices = indices
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        tile_id = self.indices[idx]

        x = np.load(f"{IMAGES_DIR}/tile_{tile_id}.npy").astype(np.float32)   # (4, H, W)
        y = np.load(f"{MASKS_DIR}/tile_{tile_id}_mask.npy").astype(np.float32) # (H, W)

        if self.augment:
            # Random horizontal flip (axis=2 for channels-first)
            if random.random() > 0.5:
                x = np.flip(x, axis=2).copy()
                y = np.flip(y, axis=1).copy()
            # Random vertical flip (axis=1 for channels-first)
            if random.random() > 0.5:
                x = np.flip(x, axis=1).copy()
                y = np.flip(y, axis=0).copy()
            # Random 90-degree rotation
            k = random.randint(0, 3)
            x = np.rot90(x, k, axes=(1, 2)).copy()
            y = np.rot90(y, k).copy()

        x_tensor = torch.from_numpy(x)                   # (4, H, W)
        y_tensor = torch.from_numpy(y).unsqueeze(0)      # (1, H, W)
        return x_tensor, y_tensor
