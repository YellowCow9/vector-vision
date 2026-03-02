"""Hybrid segmentation loss: BCE + Dice.

BCE with positive class weighting handles the class imbalance
(pools are a tiny fraction of pixels in any tile).

Dice loss directly optimizes for overlap, which correlates with IoU.
"""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        # Sum over spatial dims (H, W); keep batch and channel dims
        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class HybridLoss(nn.Module):
    """
    Weighted BCE + Dice loss for pool segmentation.

    pos_weight: scalar weight on positive class in BCE.
      A value of 15 means a missed pool pixel is penalized 15x more
      than a false alarm — appropriate when pools are ~1% of pixels.
    """

    def __init__(self, pos_weight: float = 15.0):
        super().__init__()
        self.dice = DiceLoss()
        self._pos_weight_val = pos_weight
        # BCE is initialized lazily to match the device of the first batch
        self._bce: nn.BCEWithLogitsLoss = None
        self._bce_device = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Lazy init / re-init if device changed (e.g., moved to GPU mid-run)
        if self._bce is None or self._bce_device != logits.device:
            pw = torch.tensor([self._pos_weight_val], device=logits.device)
            self._bce = nn.BCEWithLogitsLoss(pos_weight=pw)
            self._bce_device = logits.device

        return self._bce(logits, targets) + self.dice(logits, targets)
