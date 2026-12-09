"""Standalone Swin-UPer ForgeryModelAdapter (independent of training notebooks)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, List, Optional, Tuple

import numpy as np

DEFAULT_BACKBONE = "swin_base_patch4_window7_224"

try:
    from ..base import ForgeryModelAdapter, validate_probability_map
    from .preprocessing import decode_rgb, prepare_tile_tensor
except ImportError:  # pragma: no cover - standalone script execution inside models/swin_uper/
    from doctamper.models.base import ForgeryModelAdapter, validate_probability_map  # type: ignore
    from preprocessing import decode_rgb, prepare_tile_tensor  # type: ignore


def _resolve_build_fn():
    try:
        from .model import build_swin_uper_model
    except ImportError:  # pragma: no cover
        from model import build_swin_uper_model  # type: ignore
    return build_swin_uper_model


def _tile_origins(length: int, tile_size: int, stride: int) -> List[int]:
    """Compute sorted unique tile start coordinates covering [0, length)."""
    if length <= tile_size:
        return [0]
    origins = list(range(0, length - tile_size + 1, stride))
    if origins[-1] != length - tile_size:
        origins.append(length - tile_size)
    return origins


class SwinUPerAdapter(ForgeryModelAdapter):
    """Inference adapter for Swin-UPer fine-tuned on Vietnam Document Forgery V02."""

    model_id: str = "swin_uper"

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        fpn_dim: int = 512,
        tile_size: int = 512,
        stride: int = 384,
        use_aux_head: bool = True,
        use_amp: bool = False,
    ) -> None:
        self.backbone_name = str(backbone_name)
        self.fpn_dim = int(fpn_dim)
        self.tile_size = int(tile_size)
        self.stride = int(stride)
        self.use_aux_head = bool(use_aux_head)
        self.use_amp = bool(use_amp)
        self.arch_config: dict[str, Any] = {}
        self.model: Any = None
        self.device: Any = None

    def load(self, checkpoint_path: str | Path, device: str = "cpu") -> "SwinUPerAdapter":
        """Load Swin-UPer checkpoint onto device (CPU fallback if CUDA unavailable)."""
        import torch  # type: ignore

        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Swin-UPer checkpoint not found: {ckpt_path}")

        self.device = torch.device(
            device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        if isinstance(ckpt, dict):
            arch_cfg = ckpt.get("arch_config") or ckpt.get("model_arch") or {}
            state_dict = (
                ckpt.get("model_state_dict")
                or ckpt.get("state_dict")
                or ckpt.get("model")
                or ckpt
            )
        else:
            arch_cfg = {}
            state_dict = ckpt

        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported checkpoint payload in {ckpt_path}")

        clean_state = {
            k.replace("module.", "", 1): (v.float() if v.is_floating_point() else v)
            for k, v in state_dict.items()
        }
        has_aux_keys = any(k.startswith("aux_head.") for k in clean_state)

        backbone_name = str(arch_cfg.get("backbone_name", self.backbone_name))
        img_size = int(arch_cfg.get("img_size", self.tile_size))
        fpn_dim = int(arch_cfg.get("fpn_dim", self.fpn_dim))
        num_classes = int(arch_cfg.get("num_classes", 1))
        drop_path_rate = float(arch_cfg.get("drop_path_rate", 0.3))
        dropout = float(arch_cfg.get("dropout", 0.1))
        pool_scales = tuple(arch_cfg.get("pool_scales", (1, 2, 3, 6)))
        use_aux_head = bool(arch_cfg.get("use_aux_head", has_aux_keys))

        self.backbone_name = backbone_name
        self.tile_size = img_size
        self.fpn_dim = fpn_dim
        self.use_aux_head = use_aux_head

        build_swin_uper_model = _resolve_build_fn()
        model = build_swin_uper_model(
            backbone_name=backbone_name,
            pretrained=False,
            img_size=img_size,
            fpn_dim=fpn_dim,
            num_classes=num_classes,
            drop_path_rate=drop_path_rate,
            dropout=dropout,
            pool_scales=pool_scales,
            use_aux_head=use_aux_head,
            grad_checkpointing=False,
        )
        model.load_state_dict(clean_state, strict=True)
        self.arch_config = model.get_architecture_config()
        self.model = model.to(self.device).eval()
        return self

    def _infer_tile(self, rgb_tile: np.ndarray) -> np.ndarray:
        import torch  # type: ignore

        tensor = prepare_tile_tensor(rgb_tile).to(self.device)
        with torch.inference_mode():
            if self.use_amp and self.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = self.model(tensor)
            else:
                logits = self.model(tensor)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            if logits.shape[1] == 1:
                prob = torch.sigmoid(logits.float())[0, 0]
            else:
                prob = torch.softmax(logits.float(), dim=1)[0, 1]
            return prob.clamp(0.0, 1.0).cpu().numpy().astype(np.float32)

    def predict_with_metadata(self, image_bytes: bytes) -> Tuple[np.ndarray, dict[str, Any]]:
        """Run Swin-UPer inference and return validated (prob_map, metadata)."""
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
            if pad_h > 0 or pad_w > 0:
                img_pad = np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
            else:
                img_pad = img_rgb

            H, W = img_pad.shape[:2]
            ys = _tile_origins(H, self.tile_size, self.stride)
            xs = _tile_origins(W, self.tile_size, self.stride)

            prob_acc = np.zeros((H, W), dtype=np.float32)
            cnt_acc = np.zeros((H, W), dtype=np.float32)
            tiles_evaluated = 0
            for y in ys:
                for x in xs:
                    p_tile = self._infer_tile(
                        img_pad[y : y + self.tile_size, x : x + self.tile_size]
                    )
                    prob_acc[y : y + self.tile_size, x : x + self.tile_size] += p_tile
                    cnt_acc[y : y + self.tile_size, x : x + self.tile_size] += 1.0
                    tiles_evaluated += 1

            prob_full = (prob_acc / np.maximum(cnt_acc, 1.0))[:h, :w].astype(np.float32)

        model_ms = (time.perf_counter() - t_mod0) * 1000.0
        prob_full = validate_probability_map(
            np.clip(prob_full, 0.0, 1.0).astype(np.float32),
            expected_shape=(h, w),
        )
        meta: dict[str, Any] = {
            "format": img_fmt,
            "rgb": img_rgb,
            "tiles_evaluated": tiles_evaluated,
            "preprocess_ms": preprocess_ms,
            "model_ms": model_ms,
            "device": str(self.device),
            "warning": None,
        }
        return prob_full, meta

    def predict_proba(self, image_bytes: bytes) -> np.ndarray:
        """Return tampered probability map (H, W), float32, finite, in [0, 1]."""
        prob_map, _ = self.predict_with_metadata(image_bytes)
        return prob_map

    def predict_with_warning(self, image_bytes: bytes) -> Tuple[np.ndarray, Optional[str]]:
        """RGB-only architecture accepts JPG/PNG directly without re-encoding warnings."""
        prob_map, meta = self.predict_with_metadata(image_bytes)
        return prob_map, meta.get("warning")
