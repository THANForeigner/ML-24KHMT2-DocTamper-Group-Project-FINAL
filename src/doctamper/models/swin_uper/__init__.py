"""Standalone Swin-UPer model package (torch imported lazily on model build/load)."""

from .adapter import DEFAULT_BACKBONE, SwinUPerAdapter
from .preprocessing import IMAGENET_MEAN, IMAGENET_STD, decode_rgb, normalize_rgb_chw

__all__ = [
    "DEFAULT_BACKBONE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "SwinUPerAdapter",
    "decode_rgb",
    "normalize_rgb_chw",
]
