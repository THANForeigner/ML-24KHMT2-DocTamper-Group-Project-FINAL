"""MVSS-Net RGB/BGR decoding and ImageNet normalization utilities."""

from __future__ import annotations

import io
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decode_rgb(image_bytes: bytes) -> Tuple[np.ndarray, str]:
    """Decode JPG/PNG/WEBP bytes to RGB uint8 with EXIF orientation applied.

    Raises:
        ValueError: If image_bytes is empty, truncated, or cannot be decoded.
    """
    if not image_bytes:
        raise ValueError("Invalid image bytes: empty input.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "UNKNOWN").upper()
            img.load()
            img = ImageOps.exif_transpose(img)
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as err:
        raise ValueError(f"Invalid image bytes: failed to decode image ({err}).") from err

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError(f"Invalid decoded RGB image shape: {rgb.shape}")
    return rgb, fmt


def normalize_image_chw(rgb: np.ndarray, color_order: str = "rgb") -> np.ndarray:
    """Convert (H, W, 3) uint8 RGB image to ImageNet-normalized (3, H, W) float32 array."""
    img = rgb[..., ::-1] if color_order.lower() == "bgr" else rgb
    arr = img.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32)


def prepare_tile_tensor(rgb_tile: np.ndarray, color_order: str = "rgb"):
    """Convert a (H, W, 3) uint8 RGB tile to a batched (1, 3, H, W) float32 torch.Tensor."""
    import torch  # type: ignore

    chw = normalize_image_chw(rgb_tile, color_order=color_order)
    return torch.from_numpy(chw).unsqueeze(0)
