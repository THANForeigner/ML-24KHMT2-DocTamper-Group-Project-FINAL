"""Unit tests for standalone Swin-UPer preprocessing, adapter tiling, registry, and checkpoint reload."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from doctamper.models import (
    ForgeryModelAdapter,
    SwinUPerAdapter,
    clear_adapter_cache,
    get_adapter_class,
    list_registered_models,
)
from doctamper.models.base import validate_probability_map
from doctamper.models.swin_uper.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    decode_rgb,
    normalize_rgb_chw,
)

try:
    import timm  # noqa: F401
    import torch  # noqa: F401

    HAS_TORCH_TIMM = True
except ImportError:
    HAS_TORCH_TIMM = False


def _encode_image(h: int, w: int, fmt: str = "PNG", exif_orientation: int | None = None) -> bytes:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    save_kwargs = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        save_kwargs["exif"] = exif
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def test_swin_uper_registered_and_subclasses_base() -> None:
    clear_adapter_cache()
    assert "swin_uper" in list_registered_models()
    assert get_adapter_class("swin_uper") is SwinUPerAdapter
    assert issubclass(SwinUPerAdapter, ForgeryModelAdapter)
    adapter = SwinUPerAdapter()
    assert adapter.model_id == "swin_uper"


def test_predict_before_load_raises() -> None:
    adapter = SwinUPerAdapter()
    with pytest.raises(RuntimeError, match="Model not loaded"):
        adapter.predict_proba(_encode_image(64, 64, fmt="JPEG"))


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"not an image payload",
        _encode_image(64, 64, fmt="JPEG")[:24],
    ],
)
def test_corrupt_bytes_raise_value_error(payload: bytes) -> None:
    adapter = SwinUPerAdapter()
    adapter.model = object()  # bypass load guard to test decoding validation
    with pytest.raises(ValueError):
        adapter.predict_proba(payload)


def test_normalize_rgb_chw_exact_values() -> None:
    rgb = np.full((16, 20, 3), 255, dtype=np.uint8)
    chw = normalize_rgb_chw(rgb)
    assert chw.shape == (3, 16, 20)
    assert chw.dtype == np.float32
    expected = (1.0 - IMAGENET_MEAN) / IMAGENET_STD
    for c in range(3):
        np.testing.assert_allclose(chw[c], expected[c], atol=1e-6)


@pytest.mark.parametrize("h,w", [(512, 512), (300, 200), (700, 1100), (64, 900)])
def test_tiling_preserves_exact_size_and_pixel_alignment(h: int, w: int) -> None:
    adapter = SwinUPerAdapter(tile_size=512, stride=384)
    adapter.model = object()
    adapter.device = "cpu"
    seen_shapes = []

    def fake_tile(tile: np.ndarray) -> np.ndarray:
        seen_shapes.append(tile.shape)
        return tile[..., 0].astype(np.float32) / 255.0

    adapter._infer_tile = fake_tile  # type: ignore[method-assign]
    data = _encode_image(h, w, fmt="PNG")
    prob, warning = adapter.predict_with_warning(data)
    prob = validate_probability_map(prob, expected_shape=(h, w))

    assert warning is None
    assert set(seen_shapes) == {(512, 512, 3)}
    rgb, fmt = decode_rgb(data)
    assert fmt == "PNG"
    np.testing.assert_allclose(prob, rgb[..., 0].astype(np.float32) / 255.0, atol=1e-6)


def test_exif_orientation_applied_on_decode_and_predict() -> None:
    # 200x400 raw JPEG with EXIF Orientation=6 (90 deg CW) -> transposed shape (400, 200)
    jpg_exif = _encode_image(200, 400, fmt="JPEG", exif_orientation=6)
    rgb, fmt = decode_rgb(jpg_exif)
    assert fmt == "JPEG"
    assert rgb.shape == (400, 200, 3)

    adapter = SwinUPerAdapter(tile_size=512, stride=384)
    adapter.model = object()
    adapter.device = "cpu"
    adapter._infer_tile = lambda tile: np.full((512, 512), 0.25, dtype=np.float32)  # type: ignore[method-assign]
    prob = validate_probability_map(adapter.predict_proba(jpg_exif), expected_shape=(400, 200))
    np.testing.assert_allclose(prob, 0.25, atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH_TIMM, reason="torch and timm required for full model test")
def test_swin_uper_forward_backward_and_checkpoint_reload(tmp_path: Path) -> None:
    import torch
    from doctamper.models.swin_uper.model import build_swin_uper_model

    torch.manual_seed(42)
    model = build_swin_uper_model(
        backbone_name="swin_tiny_patch4_window7_224",
        pretrained=False,
        img_size=512,
        fpn_dim=128,
        use_aux_head=True,
    )
    model.train()
    x = torch.randn(2, 3, 512, 512)
    y = torch.randint(0, 2, (2, 1, 512, 512)).float()

    main_logits, aux_logits = model(x, return_aux=True)
    assert main_logits.shape == (2, 1, 512, 512)
    assert aux_logits.shape == (2, 1, 512, 512)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(main_logits, y) + (
        0.4 * torch.nn.functional.binary_cross_entropy_with_logits(aux_logits, y)
    )
    assert torch.isfinite(loss)
    loss.backward()
    grad_norm = sum(
        float(p.grad.detach().abs().sum().item())
        for p in model.parameters()
        if p.grad is not None
    )
    assert np.isfinite(grad_norm) and grad_norm > 0.0

    # Verify differential LR + no-decay parameter groups cover all trainable params
    param_groups = model.get_param_groups(backbone_lr=3e-5, decoder_lr=3e-4, weight_decay=0.01)
    grouped_count = sum(len(g["params"]) for g in param_groups)
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert grouped_count == total_trainable

    # Save checkpoint and verify deterministic reload via standalone SwinUPerAdapter
    ckpt_path = tmp_path / "best.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "arch_config": model.get_architecture_config(),
            "epoch": 1,
            "best_val_f1": 0.5,
        },
        ckpt_path,
    )

    jpg_bytes = _encode_image(512, 512, fmt="JPEG")
    adapter1 = SwinUPerAdapter().load(ckpt_path, device="cpu")
    adapter2 = SwinUPerAdapter().load(ckpt_path, device="cpu")

    prob1 = validate_probability_map(adapter1.predict_proba(jpg_bytes), expected_shape=(512, 512))
    prob2 = validate_probability_map(adapter2.predict_proba(jpg_bytes), expected_shape=(512, 512))
    assert np.max(np.abs(prob1 - prob2)) <= 1e-5

    # Verify FP16-stored per-epoch checkpoint also reloads cleanly in FP32
    ep_ckpt_path = tmp_path / "epoch_001.pth"
    fp16_state = {
        k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()
    }
    torch.save(
        {
            "model_state_dict": fp16_state,
            "arch_config": model.get_architecture_config(),
            "epoch": 1,
        },
        ep_ckpt_path,
    )
    adapter_ep = SwinUPerAdapter().load(ep_ckpt_path, device="cpu")
    prob_ep = validate_probability_map(
        adapter_ep.predict_proba(jpg_bytes), expected_shape=(512, 512)
    )
    assert np.max(np.abs(prob_ep - prob1)) < 5e-3
