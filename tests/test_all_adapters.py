"""Comprehensive unit tests across all 5 registered ForgeryModelAdapter implementations."""

from __future__ import annotations

import io
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from doctamper.models import (
    CATNetAdapter,
    DTDAdapter,
    ForgeryModelAdapter,
    MVSSNetAdapter,
    PSCCAdapter,
    SwinUPerAdapter,
    clear_adapter_cache,
    get_adapter_class,
    list_registered_models,
)
from doctamper.models.base import validate_probability_map
from doctamper.models.catnet.preprocessing import JPEGFeatures, aligned_tile
from doctamper.models.mvss_net.preprocessing import decode_rgb as mvss_decode_rgb
from doctamper.models.pscc_net.preprocessing import decode_rgb as pscc_decode_rgb

REPO_ROOT = Path(__file__).resolve().parents[1]
MVSS_CKPT = REPO_ROOT / "checkpoints" / "mvss_net" / "best.pth"
MVSS_UPSTREAM = REPO_ROOT / "external" / "MVSS-Net"

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _encode(h: int, w: int, fmt: str = "PNG", exif_orientation: int | None = None) -> bytes:
    arr = np.random.default_rng(11).integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    kwargs = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        kwargs["exif"] = exif
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def test_all_five_protocol_models_registered() -> None:
    clear_adapter_cache()
    expected = {
        "catnet": CATNetAdapter,
        "dtd": DTDAdapter,
        "mvss_net": MVSSNetAdapter,
        "pscc_net": PSCCAdapter,
        "swin_uper": SwinUPerAdapter,
    }
    assert set(list_registered_models()) >= set(expected.keys())
    for model_id, cls in expected.items():
        assert get_adapter_class(model_id) is cls
        assert issubclass(cls, ForgeryModelAdapter)
        instance = cls()
        assert instance.model_id == model_id


@pytest.mark.parametrize(
    "adapter_cls",
    [CATNetAdapter, DTDAdapter, MVSSNetAdapter, PSCCAdapter, SwinUPerAdapter],
)
def test_all_adapters_reject_predict_before_load(adapter_cls) -> None:
    adapter = adapter_cls()
    with pytest.raises(RuntimeError):
        adapter.predict_proba(_encode(64, 64, fmt="JPEG"))


@pytest.mark.parametrize(
    "adapter_cls",
    [CATNetAdapter, MVSSNetAdapter, PSCCAdapter, SwinUPerAdapter],
)
@pytest.mark.parametrize("payload", [b"", b"not-an-image", _encode(64, 64, fmt="JPEG")[:20]])
def test_corrupt_inputs_raise_value_error(adapter_cls, payload: bytes) -> None:
    adapter = adapter_cls()
    adapter.model = object()
    adapter.device = "cpu"
    with pytest.raises(ValueError):
        adapter.predict_proba(payload)


@pytest.mark.parametrize("adapter_cls,decoder", [(MVSSNetAdapter, mvss_decode_rgb), (PSCCAdapter, pscc_decode_rgb)])
@pytest.mark.parametrize("h,w", [(512, 512), (300, 200), (700, 1100), (64, 900)])
def test_mvss_and_pscc_tiling_exact_shape_and_alignment(adapter_cls, decoder, h: int, w: int) -> None:
    adapter = adapter_cls(tile_size=512, stride=384)
    adapter.model = object()
    adapter.device = "cpu"
    seen = []

    def fake_tile(tile: np.ndarray) -> np.ndarray:
        seen.append(tile.shape)
        return tile[..., 0].astype(np.float32) / 255.0

    adapter._infer_tile = fake_tile  # type: ignore[method-assign]
    data = _encode(h, w, fmt="PNG")
    prob, warn = adapter.predict_with_warning(data)
    prob = validate_probability_map(prob, expected_shape=(h, w))
    assert warn is None
    assert set(seen) == {(512, 512, 3)}
    decoded = decoder(data)
    rgb = decoded[0] if isinstance(decoded, tuple) else decoded
    np.testing.assert_allclose(prob, rgb[..., 0].astype(np.float32) / 255.0, atol=1e-6)


@pytest.mark.parametrize("adapter_cls", [MVSSNetAdapter, PSCCAdapter])
def test_mvss_and_pscc_exif_orientation(adapter_cls) -> None:
    jpg_exif = _encode(200, 400, fmt="JPEG", exif_orientation=6)
    adapter = adapter_cls(tile_size=512, stride=384)
    adapter.model = object()
    adapter.device = "cpu"
    adapter._infer_tile = lambda tile: np.full((512, 512), 0.4, dtype=np.float32)  # type: ignore[method-assign]
    prob = validate_probability_map(adapter.predict_proba(jpg_exif), expected_shape=(400, 200))
    np.testing.assert_allclose(prob, 0.4, atol=1e-6)


def test_catnet_aligned_tile_grid_guard_and_padding() -> None:
    feats = JPEGFeatures(
        rgb=np.full((300, 400, 3), 200, dtype=np.uint8),
        bins=np.ones((300, 400), dtype=np.uint8),
        qtable=np.ones((8, 8), dtype=np.float32),
    )
    rgb_tile, bins_tile = aligned_tile(feats, 0, 0, size=512)
    assert rgb_tile.shape == (512, 512, 3)
    assert bins_tile.shape == (512, 512)
    with pytest.raises(ValueError, match="JPEG block grid"):
        aligned_tile(feats, 4, 0, size=512)


@pytest.mark.skipif(not (HAS_TORCH and MVSS_CKPT.is_file()), reason="torch and mvss_net/best.pth required")
def test_mvss_net_real_checkpoint_strict_load_and_parity() -> None:
    import torch

    adapter1 = MVSSNetAdapter().load(MVSS_CKPT, device="cpu")
    adapter2 = MVSSNetAdapter().load(MVSS_CKPT, device="cpu")
    jpg = _encode(512, 512, fmt="JPEG")
    p1 = validate_probability_map(adapter1.predict_proba(jpg), expected_shape=(512, 512))
    p2 = validate_probability_map(adapter2.predict_proba(jpg), expected_shape=(512, 512))
    assert float(np.max(np.abs(p1 - p2))) <= 1e-5

    # Bit-for-bit parity check against upstream dong03/MVSS-Net when cloned locally
    if (MVSS_UPSTREAM / "models" / "mvssnet.py").is_file():
        if str(MVSS_UPSTREAM) not in sys.path:
            sys.path.insert(0, str(MVSS_UPSTREAM))
        from models.mvssnet import get_mvss  # type: ignore

        upstream_model = get_mvss(
            backbone="resnet50",
            pretrained_base=False,
            nclass=1,
            sobel=True,
            constrain=True,
            n_input=3,
        )
        ckpt = torch.load(MVSS_CKPT, map_location="cpu", weights_only=False)
        sd = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
        upstream_model.load_state_dict(sd, strict=True)
        upstream_model.eval()

        torch.manual_seed(0)
        x = torch.randn(1, 3, 512, 512)
        with torch.inference_mode():
            _, seg_ours = adapter1.model(x)
            _, seg_up = upstream_model(x)
        max_diff = float((seg_ours - seg_up).abs().max().item())
        assert max_diff < 1e-5, f"MVSS-Net mismatch vs upstream: {max_diff}"
