"""Standalone CAT-Net adapter. Dataset inference uses encoded coordinates."""

from io import BytesIO
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..base import ForgeryModelAdapter, validate_probability_map
from .model import build_model, load_weights, segmentation_logits
from .preprocessing import aligned_tile, extract_features, model_inputs, reencode_jpeg


def predict_tile(model, rgb, bins, qtable, device):
    rgb = torch.from_numpy(rgb).unsqueeze(0).to(device)
    bins = torch.from_numpy(bins).unsqueeze(0).to(device)
    qtable = torch.from_numpy(qtable).view(1, 1, 8, 8).to(device)
    return segmentation_logits(model, model_inputs(rgb, bins), qtable).softmax(1)[0, 1]


class CATNetAdapter(ForgeryModelAdapter):
    model_id = "catnet"

    def __init__(self, upstream=None):
        self.upstream = upstream
        self.model = None

    def load(self, checkpoint_path, device="cpu"):
        upstream = self.upstream or os.environ.get("CATNET_UPSTREAM")
        if not upstream:
            raise ValueError("Set CATNET_UPSTREAM to the verified official source directory.")
        self.device = torch.device(device)
        model = build_model(Path(upstream))
        self.load_report = load_weights(model, checkpoint_path)
        self.model = model.to(self.device).eval()
        return self

    @torch.inference_mode()
    def _predict(self, image_bytes):
        if self.model is None:
            raise RuntimeError("Load a CAT-Net checkpoint before inference.")
        warning = None
        with Image.open(BytesIO(image_bytes)) as image:
            width, height = image.size
            if max(width, height) > 4096 or not width or not height:
                raise ValueError("Supported image dimensions are 1 to 4096 per side.")
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Supported input formats are JPEG and PNG.")
            orientation = int(image.getexif().get(274, 1))
            if image.format == "PNG":
                image_bytes = reencode_jpeg(image_bytes, 100)
                warning = "PNG đã được mã hóa thành JPEG QF=100 (4:4:4) để chạy CAT-Net."
        features = extract_features(image_bytes)
        if (height, width) == (512, 512):
            prob = predict_tile(
                self.model, features.rgb, features.bins, features.qtable, self.device
            ).cpu().numpy()
            return validate_probability_map(prob, (height, width)), warning, orientation
        total = np.zeros((height, width), dtype=np.float32)
        coverage = np.zeros_like(total)
        for y in range(0, max(1, height - 512 + 383), 384):
            for x in range(0, max(1, width - 512 + 383), 384):
                rgb, bins = aligned_tile(features, y, x)
                prob = predict_tile(self.model, rgb, bins, features.qtable, self.device).cpu().numpy()
                h, w = min(512, height - y), min(512, width - x)
                total[y:y+h, x:x+w] += prob[:h, :w]
                coverage[y:y+h, x:x+w] += 1
        return validate_probability_map(total / coverage, (height, width)), warning, orientation

    def predict_proba(self, image_bytes):
        return self._predict(image_bytes)[0]

    def predict_with_warning(self, image_bytes):
        prob, warning, orientation = self._predict(image_bytes)
        transforms = {
            2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
            4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
            6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90,
        }
        if orientation in transforms:
            prob = np.asarray(Image.fromarray(prob).transpose(transforms[orientation]))
        return prob, warning
