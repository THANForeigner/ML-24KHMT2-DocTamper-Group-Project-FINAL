"""End-to-end document forgery inference via ForgeryModelAdapter and PNG overlay rendering."""

from __future__ import annotations

import base64
from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .config import DEFAULT_CHECKPOINTS_DIR, DEFAULT_UPSTREAM_DIR, TILE_SIZE, TILE_STRIDE
from .model import load_dtd_adapter
from .models.base import validate_probability_map
from .preprocessing import (
    PreparedDocument,
    compute_tile_origins,
    decode_and_validate_image,
    normalize_rgb_chw,
    pad_to_min_tile,
    validate_upload_metadata,
)


@dataclass
class InspectionResult:
    model_id: str
    run_id: str | None
    checkpoint_id: str
    checkpoint_name: str
    checkpoint_file: str
    checkpoint_sha256: str | None
    device: str
    width: int
    height: int
    source_format: str
    dct_source: str
    warning: str | None
    file_size_bytes: int
    tiles_evaluated: int
    threshold: float
    overlay_alpha: float
    suspected_pixel_count: int
    total_pixel_count: int
    suspected_area_percent: float
    max_probability: float
    mean_suspected_probability: float
    flag_above_01pct: bool
    preprocess_ms: float
    model_ms: float
    render_ms: float
    total_ms: float
    original_png_b64: str
    overlay_png_b64: str
    heatmap_png_b64: str
    mask_png_b64: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _encode_png_b64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _prob_to_heatmap_rgb(prob_map: np.ndarray) -> np.ndarray:
    """Map probability [0, 1] to a high-contrast forensic amber/crimson colormap."""
    p = np.clip(prob_map, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.5, 0.8, 1.0], dtype=np.float32)
    r = np.interp(p, stops, [23, 17, 217, 201, 245])
    g = np.interp(p, stops, [44, 102, 130, 59, 223])
    b = np.interp(p, stops, [53, 94, 43, 43, 128])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def render_forensic_visuals(
    rgb: np.ndarray,
    prob_map: np.ndarray,
    threshold: float = 0.5,
    overlay_alpha: float = 0.55,
) -> tuple[str, str, str, str]:
    """Render original, translucent tamper overlay, probability heatmap, and binary mask PNGs."""
    base_img = Image.fromarray(rgb, mode="RGB")
    heatmap_rgb = _prob_to_heatmap_rgb(prob_map)
    heatmap_img = Image.fromarray(heatmap_rgb, mode="RGB")

    # Protocol binarization: strict > threshold (matches docs/experiment_protocol.md)
    binary_mask = (prob_map > threshold).astype(np.uint8)
    mask_img = Image.fromarray(binary_mask * 255, mode="L")

    alpha = float(np.clip(overlay_alpha, 0.1, 0.9))
    blend_weight = np.where(prob_map > threshold, alpha, np.clip(prob_map * alpha * 0.45, 0.0, 0.2))
    blend_weight = blend_weight[..., None]
    highlight_color = np.array([201, 59, 43], dtype=np.float32).reshape(1, 1, 3)
    overlay_arr = (
        rgb.astype(np.float32) * (1.0 - blend_weight) + highlight_color * blend_weight
    ).clip(0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(overlay_arr, mode="RGB")

    return (
        _encode_png_b64(base_img),
        _encode_png_b64(overlay_img),
        _encode_png_b64(heatmap_img),
        _encode_png_b64(mask_img),
    )


def run_dtd_probability_map(
    model: Any,
    doc: PreparedDocument,
    device: str,
) -> tuple[np.ndarray, int]:
    """Run raw PyTorch DTD model over 512x512 tiles and stitch probability map."""
    import torch  # type: ignore

    rgb_pad, dct_pad = pad_to_min_tile(doc.rgb, doc.dct, tile_size=TILE_SIZE)
    pad_h, pad_w = rgb_pad.shape[:2]

    ys = compute_tile_origins(pad_h, tile_size=TILE_SIZE, stride=TILE_STRIDE)
    xs = compute_tile_origins(pad_w, tile_size=TILE_SIZE, stride=TILE_STRIDE)

    prob_accum = np.zeros((pad_h, pad_w), dtype=np.float32)
    weight_accum = np.zeros((pad_h, pad_w), dtype=np.float32)

    qtb_tensor = torch.from_numpy(doc.qtb).long().unsqueeze(0).unsqueeze(0).to(device)
    tile_count = 0

    with torch.no_grad():
        for y0 in ys:
            for x0 in xs:
                rgb_tile = rgb_pad[y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE]
                dct_tile = dct_pad[y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE]

                img_tensor = (
                    torch.from_numpy(normalize_rgb_chw(rgb_tile)).unsqueeze(0).to(device)
                )
                dct_tensor = torch.from_numpy(dct_tile).long().unsqueeze(0).to(device)

                if device == "cuda":
                    with torch.amp.autocast("cuda"):
                        logits = model(img_tensor, dct_tensor, qtb_tensor)
                else:
                    logits = model(img_tensor, dct_tensor, qtb_tensor)

                probs = torch.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()
                prob_accum[y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE] += probs
                weight_accum[y0 : y0 + TILE_SIZE, x0 : x0 + TILE_SIZE] += 1.0
                tile_count += 1

    stitched = prob_accum / np.maximum(weight_accum, 1.0)
    return stitched[: doc.original_height, : doc.original_width].astype(np.float32), tile_count


def inspect_document(
    raw_bytes: bytes,
    checkpoint_id: str,
    filename: str | None = None,
    content_type: str | None = None,
    threshold: float = 0.5,
    overlay_alpha: float = 0.55,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    upstream_dir: Path = DEFAULT_UPSTREAM_DIR,
) -> InspectionResult:
    """Validate, run ForgeryModelAdapter inference via Model Registry, and render visuals."""
    t_total0 = time.perf_counter()

    # 1. Validate format, size, and pixel dimensions up front (returns 400 on bad input).
    validate_upload_metadata(filename, content_type, raw_bytes)
    img, source_format = decode_and_validate_image(raw_bytes)

    # 2. Ensure real model adapter, checkpoint, and ML runtime are available (returns 503 if missing).
    adapter, ckpt_status, device = load_dtd_adapter(
        checkpoint_id,
        checkpoints_dir=checkpoints_dir,
        upstream_dir=upstream_dir,
    )

    # 3. Delegate inference to the standardized ForgeryModelAdapter contract.
    is_dct_model = ckpt_status.model_id in ("dtd", "catnet")
    default_dct_source = (
        ("native_jpeg" if source_format == "JPEG" else "non_jpeg_reencoded_qf100")
        if is_dct_model
        else "rgb_only"
    )
    if hasattr(adapter, "predict_with_metadata"):
        prob_map, meta = adapter.predict_with_metadata(raw_bytes)
        rgb = meta["rgb"]
        dct_source = str(meta.get("dct_policy", default_dct_source))
        warning = meta.get("warning")
        tile_count = int(meta.get("tiles_evaluated", 1))
        preprocess_ms = float(meta.get("preprocess_ms", 0.0))
        model_ms = float(meta.get("model_ms", 0.0))
    else:
        t_mod0 = time.perf_counter()
        prob_map, warning = adapter.predict_with_warning(raw_bytes)
        model_ms = (time.perf_counter() - t_mod0) * 1000.0
        rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
        dct_source = default_dct_source
        tile_count = 1
        preprocess_ms = 0.0

    height, width = rgb.shape[:2]
    prob_map = validate_probability_map(prob_map, expected_shape=(height, width))

    t_ren0 = time.perf_counter()
    orig_b64, overlay_b64, heatmap_b64, mask_b64 = render_forensic_visuals(
        rgb, prob_map, threshold=threshold, overlay_alpha=overlay_alpha
    )
    render_ms = (time.perf_counter() - t_ren0) * 1000.0
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    binary = prob_map > threshold
    suspected_pixels = int(binary.sum())
    total_pixels = int(prob_map.size)
    suspected_pct = (suspected_pixels / total_pixels * 100.0) if total_pixels else 0.0
    mean_suspected = float(prob_map[binary].mean()) if suspected_pixels > 0 else 0.0

    return InspectionResult(
        model_id=ckpt_status.model_id,
        run_id=ckpt_status.run_id,
        checkpoint_id=ckpt_status.id,
        checkpoint_name=ckpt_status.name,
        checkpoint_file=ckpt_status.filename,
        checkpoint_sha256=ckpt_status.checkpoint_sha256,
        device=device,
        width=width,
        height=height,
        source_format=source_format,
        dct_source=dct_source,
        warning=warning,
        file_size_bytes=len(raw_bytes),
        tiles_evaluated=tile_count,
        threshold=float(threshold),
        overlay_alpha=float(overlay_alpha),
        suspected_pixel_count=suspected_pixels,
        total_pixel_count=total_pixels,
        suspected_area_percent=round(suspected_pct, 4),
        max_probability=round(float(prob_map.max()), 4),
        mean_suspected_probability=round(mean_suspected, 4),
        flag_above_01pct=suspected_pct > 0.1,
        preprocess_ms=round(preprocess_ms, 2),
        model_ms=round(model_ms, 2),
        render_ms=round(render_ms, 2),
        total_ms=round(total_ms, 2),
        original_png_b64=orig_b64,
        overlay_png_b64=overlay_b64,
        heatmap_png_b64=heatmap_b64,
        mask_png_b64=mask_b64,
    )
