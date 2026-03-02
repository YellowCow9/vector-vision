"""U-Net model factory.

Uses segmentation-models-pytorch with a ResNet34 encoder pre-trained
on ImageNet. The first conv layer is adapted to accept 4-channel input
(R, G, B, NIR) instead of the standard 3-channel RGB.
"""

import torch
import segmentation_models_pytorch as smp

from config import UNET_IN_CHANNELS, UNET_ENCODER, UNET_ENCODER_WEIGHTS, UNET_CLASSES


def build_unet(device: torch.device = None):
    """
    Build and return (model, device).

    The model uses:
      - ResNet34 encoder, pre-trained on ImageNet
      - 4 input channels (R, G, B, NIR)
      - 1 output channel (binary pool mask)
      - Standard U-Net decoder with skip connections

    Returns:
        Tuple of (model, device).
    """
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    model = smp.Unet(
        encoder_name=UNET_ENCODER,
        encoder_weights=UNET_ENCODER_WEIGHTS,
        in_channels=UNET_IN_CHANNELS,
        classes=UNET_CLASSES,
    ).to(device)

    print(
        f"U-Net ready  |  encoder={UNET_ENCODER}  "
        f"in_channels={UNET_IN_CHANNELS}  device={device}"
    )
    return model, device


def load_checkpoint(checkpoint_path: str, device: torch.device = None):
    """Load a saved U-Net checkpoint and return (model, device)."""
    model, device = build_unet(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    return model, device
