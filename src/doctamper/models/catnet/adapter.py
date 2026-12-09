"""Standalone CAT-Net v2 adapter (lazy torch/jpegio import; JPEG 8x8 grid aligned)."""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from PIL import Image

from ..base import ForgeryModelAdapter, validate_probability_map
from .preprocessing import aligned_tile, extract_features, model_inputs, reencode_jpeg

DEFAULT_UPSTREAM_DIR = Path(__file__).resolve().parents[4] / "external" / "CAT-Net"


def predict_tile(model, rgb, bins, qtable, device):
    import torch  # type: ignore
    from .model import segmentation_logits

    rgb_t = torch.from_numpy(rgb).unsqueeze(0).to(device)
    bins_t = torch.from_numpy(bins).unsqueeze(0).to(device)
    qtable_t = torch.from_numpy(qtable).view(1, 1, 8, 8).to(device)
    with torch.inference_mode():
        return segmentation_logits(model, model_inputs(rgb_t, bins_t), qtable_t).softmax(1)[0, 1]


class CATNetAdapter(ForgeryModelAdapter):
    """Standalone CAT-Net v2 adapter (RGB + DCT + Q-table streams)."""

    model_id: str = "catnet"

    def __init__(self, upstream: Optional[str | Path] = None) -> None:
        self.upstream = upstream
        self.model: Any = None
        self.device: Any = None
        self.load_report: dict[str, Any] = {}

    def _resolve_upstream(self) -> Path:
        raw = self.upstream or os.environ.get("CATNET_UPSTREAM") or DEFAULT_UPSTREAM_DIR
        path = Path(raw)
        if not path.is_dir():
            raise ValueError(
                f"CAT-Net upstream directory not found at '{path}'. "
                "Set CATNET_UPSTREAM or pass upstream=<path> to the verified CAT-Net source directory."
            )
        return path

    def load(self, checkpoint_path: str | Path, device: str = "cpu") -> "CATNetAdapter":
        import torch  # type: ignore
        from .model import build_model, load_weights

        upstream = self._resolve_upstream()
        self.device = torch.device(
            device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        model = build_model(upstream)
        self.load_report = load_weights(model, checkpoint_path)
        self.model = model.to(self.device).eval()
        return self

    def _predict(self, image_bytes: bytes) -> Tuple[np.ndarray, Optional[str], int]:
        if self.model is None:
            raise RuntimeError("Load a CAT-Net checkpoint before inference.")
        if not image_bytes:
            raise ValueError("Invalid image bytes: empty input.")

        warning: Optional[str] = None
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                image.load()
                width, height = image.size
                if max(width, height) > 4096 or not width or not height:
                    raise ValueError("Supported image dimensions are 1 to 4096 per side.")
                if image.format not in {"JPEG", "PNG"}:
                    raise ValueError("Supported input formats are JPEG and PNG.")
                orientation = int(image.getexif().get(274, 1))
                if image.format == "PNG":
                    image_bytes = reencode_jpeg(image_bytes, 100)
                    warning = "PNG đã được mã hóa thành JPEG QF=100 (4:4:4) để chạy CAT-Net."
        except ValueError:
            raise
        except Exception as err:
            raise ValueError(f"Invalid image bytes: failed to decode image ({err}).") from err

        features = extract_features(image_bytes)
        if (height, width) == (512, 512):
            prob = predict_tile(
                self.model, features.rgb, features.bins, features.qtable, self.device
            ).cpu().numpy()
            return validate_probability_map(prob.astype(np.float32), (height, width)), warning, orientation

        total = np.zeros((height, width), dtype=np.float32)
        coverage = np.zeros_like(total)
        for y in range(0, max(1, height - 512 + 383), 384):
            for x in range(0, max(1, width - 512 + 383), 384):
                rgb, bins = aligned_tile(features, y, x)
                prob = predict_tile(self.model, rgb, bins, features.qtable, self.device).cpu().numpy()
                h, w = min(512, height - y), min(512, width - x)
                total[y : y + h, x : x + w] += prob[:h, :w]
                coverage[y : y + h, x : x + w] += 1.0
        return (
            validate_probability_map((total / coverage).astype(np.float32), (height, width)),
            warning,
            orientation,
        )

    def predict_proba(self, image_bytes: bytes) -> np.ndarray:
        return self._predict(image_bytes)[0]

    def predict_with_warning(self, image_bytes: bytes) -> Tuple[np.ndarray, Optional[str]]:
        prob, warning, orientation = self._predict(image_bytes)
        transforms = {
            2: Image.Transpose.FLIP_LEFT_RIGHT,
            3: Image.Transpose.ROTATE_180,
            4: Image.Transpose.FLIP_TOP_BOTTOM,
            5: Image.Transpose.TRANSPOSE,
            6: Image.Transpose.ROTATE_270,
            7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90,
        }
        if orientation in transforms:
            prob = np.asarray(Image.fromarray(prob).transpose(transforms[orientation]), dtype=np.float32)
        return prob, warning
