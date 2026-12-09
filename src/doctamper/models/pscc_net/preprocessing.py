"""PSCC-Net input pipeline: RGB float32 / 255, no mean/std normalization, no resize."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps


def decode_rgb(image_bytes: bytes) -> np.ndarray:
    """Decode JPG/PNG bytes to RGB uint8 (EXIF orientation applied). Raises ValueError if corrupt."""
    if not image_bytes:
        raise ValueError("Invalid image bytes: empty input.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as err:
        raise ValueError(f"Invalid image bytes: failed to decode image ({err}).") from err
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError(f"Invalid decoded RGB image shape: {rgb.shape}")
    return rgb


def to_tensor(rgb: np.ndarray):
    """(H, W, 3) uint8 -> (3, H, W) float32 in [0, 1]."""
    import torch  # type: ignore

    return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255.0)
