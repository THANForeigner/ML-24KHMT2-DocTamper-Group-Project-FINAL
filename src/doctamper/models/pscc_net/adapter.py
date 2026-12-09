"""Standalone PSCC-Net adapter (no trainer or notebook imports; lazy torch import)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from ..base import ForgeryModelAdapter, validate_probability_map
from .preprocessing import decode_rgb, to_tensor

DEFAULT_REPO_DIR = Path(__file__).resolve().parents[4] / "external" / "PSCC-Net"


def _tile_starts(length: int, tile: int, stride: int) -> List[int]:
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


class PSCCAdapter(ForgeryModelAdapter):
    """load() takes either upstream's `checkpoint/` directory or a fine-tuned best.pth file.

    Upstream source is found via repo_dir, else $PSCC_NET_DIR, else <project>/external/PSCC-Net.
    Images other than 512x512 are padded and processed as 512 tiles (stride 384), probabilities averaged.
    """

    model_id = "pscc_net"

    def __init__(
        self,
        repo_dir: Optional[str | Path] = None,
        crop_size: int = 512,
        tile_size: int = 512,
        stride: int = 384,
    ):
        self.repo_dir = Path(repo_dir or os.environ.get("PSCC_NET_DIR") or DEFAULT_REPO_DIR)
        self.crop_size = int(crop_size)
        self.tile_size = int(tile_size)
        self.stride = int(stride)
        self.model: Any = None
        self.device: Any = None

    def load(self, checkpoint_path: str | Path, device: str = "cpu") -> "PSCCAdapter":
        import torch  # type: ignore
        from .model import build_pscc_net, load_official_weights

        path = Path(checkpoint_path)
        checkpoint = None
        if not path.is_dir():
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(checkpoint, dict) and "crop_size" in checkpoint:
                self.crop_size = int(checkpoint["crop_size"])
        model = build_pscc_net(self.repo_dir, self.crop_size)
        if checkpoint is None:
            load_official_weights(model, path)
        else:
            state = (
                checkpoint.get("model")
                or checkpoint.get("state_dict")
                or checkpoint.get("model_state_dict")
                or checkpoint
            )
            clean_state = {k.removeprefix("module."): v for k, v in state.items()}
            model.load_state_dict(clean_state, strict=True)

        self.device = torch.device(
            device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.model = model.to(self.device).eval()
        return self

    def _infer_tile(self, rgb: np.ndarray) -> np.ndarray:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        x = to_tensor(rgb).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            mask = F.interpolate(
                self.model(x)[0], size=x.shape[2:], mode="bilinear", align_corners=True
            )
            return mask[0, 0].clamp(0.0, 1.0).cpu().numpy().astype(np.float32)

    def predict_proba(self, image_bytes: bytes) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load(checkpoint_path, device) first.")
        rgb = decode_rgb(image_bytes)
        h, w = rgb.shape[:2]
        size = self.tile_size
        padded = np.pad(
            rgb, ((0, max(0, size - h)), (0, max(0, size - w)), (0, 0)), mode="symmetric"
        )

        acc = np.zeros(padded.shape[:2], dtype=np.float32)
        count = np.zeros_like(acc)
        for y in _tile_starts(padded.shape[0], size, self.stride):
            for x in _tile_starts(padded.shape[1], size, self.stride):
                acc[y : y + size, x : x + size] += self._infer_tile(
                    padded[y : y + size, x : x + size]
                )
                count[y : y + size, x : x + size] += 1.0
        prob = np.clip(acc / count, 0.0, 1.0)[:h, :w].astype(np.float32)
        return validate_probability_map(prob, expected_shape=(h, w))
