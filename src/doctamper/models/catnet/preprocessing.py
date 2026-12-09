"""Paired RGB and quantized JPEG features derived from one byte stream for CAT-Net v2."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

_SHM_DIR = Path("/dev/shm") if Path("/dev/shm").is_dir() else None


@dataclass
class JPEGFeatures:
    rgb: np.ndarray
    bins: np.ndarray
    qtable: np.ndarray
    orientation: int = 1


def reencode_jpeg(image_bytes: bytes, quality: int = 100, subsampling: int = 0) -> bytes:
    with Image.open(BytesIO(image_bytes)) as image, BytesIO() as output:
        image.convert("RGB").save(output, "JPEG", quality=quality, subsampling=subsampling)
        return output.getvalue()


def extract_features(image_bytes: bytes) -> JPEGFeatures:
    import jpegio  # type: ignore

    with Image.open(BytesIO(image_bytes)) as image:
        if image.format != "JPEG" or image.mode not in {"L", "RGB"}:
            raise ValueError("CAT-Net requires grayscale or RGB JPEG data.")
        orientation = int(image.getexif().get(274, 1))
        rgb = np.array(image.convert("RGB"))
    with TemporaryDirectory(prefix="catnet-", dir=_SHM_DIR) as tmp:
        path = Path(tmp) / "image.jpg"
        path.write_bytes(image_bytes)
        jpeg = jpegio.read(str(path))
        coefs = np.asarray(jpeg.coef_arrays[0], dtype=np.int32)
        qtable = np.array(jpeg.quant_tables[jpeg.comp_info[0].quant_tbl_no], dtype=np.float32)
        height, width = rgb.shape[:2]
        if qtable.shape != (8, 8) or coefs.shape[0] < height or coefs.shape[1] < width:
            raise ValueError("Unexpected luminance sampling or quantization table.")
        bins = np.minimum(np.abs(coefs), 20).astype(np.uint8)
    return JPEGFeatures(rgb, bins, qtable, orientation)


def model_inputs(rgb, bins):
    import torch  # type: ignore

    normalized = (rgb.float().permute(0, 3, 1, 2) - 127.5) / 127.5
    batch, height, width = bins.shape
    volume = normalized.new_zeros((batch, 21, height, width))
    volume.scatter_(1, bins.long().unsqueeze(1), 1.0)
    return torch.cat((normalized, volume), dim=1)


def aligned_tile(features: JPEGFeatures, y: int, x: int, size: int = 512):
    if x % 8 or y % 8 or size % 8:
        raise ValueError("The tile must be aligned to the JPEG block grid.")
    rgb = features.rgb[y : y + size, x : x + size]
    bins = features.bins[y : y + size, x : x + size]
    if rgb.shape[:2] == bins.shape == (size, size):
        return rgb, bins
    padded_rgb = np.full((size, size, 3), 127.5, dtype=np.float32)
    padded_bins = np.zeros((size, size), dtype=np.uint8)
    padded_rgb[: rgb.shape[0], : rgb.shape[1]] = rgb
    padded_bins[: bins.shape[0], : bins.shape[1]] = bins
    return padded_rgb, padded_bins
