"""Standalone MVSS-Net ForgeryModelAdapter (no external repo or trainer imports)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, List, Optional, Tuple

import numpy as np

try:
    from ..base import ForgeryModelAdapter, validate_probability_map
    from .preprocessing import decode_rgb, prepare_tile_tensor
except ImportError:  # pragma: no cover
    from doctamper.models.base import ForgeryModelAdapter, validate_probability_map  # type: ignore
    from preprocessing import decode_rgb, prepare_tile_tensor  # type: ignore


def _tile_origins(length: int, tile_size: int, stride: int) -> List[int]:
    if length <= tile_size:
        return [0]
    origins = list(range(0, length - tile_size + 1, stride))
    if origins[-1] != length - tile_size:
        origins.append(length - tile_size)
    return origins


class MVSSNetAdapter(ForgeryModelAdapter):
    """Inference adapter for MVSS-Net (ResNet50 + Sobel ESB + BayarConv + DAHead)."""

    model_id: str = "mvss_net"

    def __init__(
        self,
        tile_size: int = 512,
        stride: int = 384,
        sobel: bool = True,
        constrain: bool = True,
        color_order: str = "rgb",
        use_amp: bool = False,
    ) -> None:
        self.tile_size = int(tile_size)
        self.stride = int(stride)
        self.sobel = bool(sobel)
        self.constrain = bool(constrain)
        self.color_order = str(color_order)
        self.use_amp = bool(use_amp)
        self.model: Any = None
        self.device: Any = None

    def load(self, checkpoint_path: str | Path, device: str = "cpu") -> "MVSSNetAdapter":
        """Load MVSS-Net checkpoint onto device (CPU fallback if CUDA unavailable)."""
        import torch  # type: ignore

        try:
            from .model import build_mvss_net
        except ImportError:  # pragma: no cover
            from model import build_mvss_net  # type: ignore

        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"MVSS-Net checkpoint not found: {ckpt_path}")

        self.device = torch.device(
            device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            state_dict = (
                ckpt.get("state_dict")
                or ckpt.get("model_state_dict")
                or ckpt.get("model")
                or ckpt
            )
        else:
            state_dict = ckpt

        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported MVSS-Net checkpoint payload in {ckpt_path}")

        clean_state = {
            k.removeprefix("module."): (v.float() if v.is_floating_point() else v)
            for k, v in state_dict.items()
        }
        has_sobel = any(k.startswith("sobel_x1.") for k in clean_state)
        has_constrain = any(k.startswith("constrain_conv.") for k in clean_state)
        has_aux = any(k.startswith("head.conv_p3.") for k in clean_state)

        self.sobel = has_sobel
        self.constrain = has_constrain

        model = build_mvss_net(
            pretrained_base=False,
            nclass=1,
            sobel=has_sobel,
            constrain=has_constrain,
            n_input=3,
            aux=has_aux,
        )
        model.load_state_dict(clean_state, strict=True)
        self.model = model.to(self.device).eval()
        return self

    def _infer_tile(self, rgb_tile: np.ndarray) -> np.ndarray:
        import torch  # type: ignore

        tensor = prepare_tile_tensor(rgb_tile, color_order=self.color_order).to(self.device)
        with torch.inference_mode():
            if self.use_amp and self.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    _, seg_logits = self.model(tensor)
            else:
                _, seg_logits = self.model(tensor)
            prob = torch.sigmoid(seg_logits.float())[0, 0]
            return prob.clamp(0.0, 1.0).cpu().numpy().astype(np.float32)

    def predict_with_metadata(self, image_bytes: bytes) -> Tuple[np.ndarray, dict[str, Any]]:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load(checkpoint_path, device) first.")

        t_pre0 = time.perf_counter()
        img_rgb, img_fmt = decode_rgb(image_bytes)
        preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0
        h, w = img_rgb.shape[:2]

        t_mod0 = time.perf_counter()
        if h == self.tile_size and w == self.tile_size:
            prob_full = self._infer_tile(img_rgb)
            tiles_evaluated = 1
        else:
            pad_h = max(0, self.tile_size - h)
            pad_w = max(0, self.tile_size - w)
            img_pad = (
                np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
                if (pad_h > 0 or pad_w > 0)
                else img_rgb
            )
            H, W = img_pad.shape[:2]
            ys = _tile_origins(H, self.tile_size, self.stride)
            xs = _tile_origins(W, self.tile_size, self.stride)
            prob_acc = np.zeros((H, W), dtype=np.float32)
            cnt_acc = np.zeros((H, W), dtype=np.float32)
            tiles_evaluated = 0
            for y in ys:
                for x in xs:
                    p_tile = self._infer_tile(img_pad[y : y + self.tile_size, x : x + self.tile_size])
                    prob_acc[y : y + self.tile_size, x : x + self.tile_size] += p_tile
                    cnt_acc[y : y + self.tile_size, x : x + self.tile_size] += 1.0
                    tiles_evaluated += 1
            prob_full = (prob_acc / np.maximum(cnt_acc, 1.0))[:h, :w].astype(np.float32)

        model_ms = (time.perf_counter() - t_mod0) * 1000.0
        prob_full = validate_probability_map(
            np.clip(prob_full, 0.0, 1.0).astype(np.float32),
            expected_shape=(h, w),
        )
        return prob_full, {
            "format": img_fmt,
            "rgb": img_rgb,
            "tiles_evaluated": tiles_evaluated,
            "preprocess_ms": preprocess_ms,
            "model_ms": model_ms,
            "device": str(self.device),
            "warning": None,
        }

    def predict_proba(self, image_bytes: bytes) -> np.ndarray:
        prob_map, _ = self.predict_with_metadata(image_bytes)
        return prob_map

    def predict_with_warning(self, image_bytes: bytes) -> Tuple[np.ndarray, Optional[str]]:
        prob_map, meta = self.predict_with_metadata(image_bytes)
        return prob_map, meta.get("warning")
