"""PSCC-Net input pipeline: RGB float32 / 255, no mean/std normalization, no resize."""

from __future__ import annotations

import cv2
import numpy as np
import torch


def decode_rgb(image_bytes: bytes) -> np.ndarray:
    """Decode JPG/PNG bytes to RGB uint8 (EXIF orientation applied). Raises ValueError if corrupt."""
    if not image_bytes:
        raise ValueError("Invalid image bytes: empty input.")
    bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image bytes: OpenCV failed to decode image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 -> (3, H, W) float32 in [0, 1]."""
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().div_(255.0)
