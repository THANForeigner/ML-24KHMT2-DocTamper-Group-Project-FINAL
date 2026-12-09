"""Standalone PSCC-Net inference package (torch imported lazily on load)."""

from .adapter import PSCCAdapter
from .preprocessing import decode_rgb, to_tensor

__all__ = ["PSCCAdapter", "decode_rgb", "to_tensor"]
