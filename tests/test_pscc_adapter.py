"""PSCC-Net adapter tests. Weight-dependent tests need external/PSCC-Net (or PSCC_NET_DIR)."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from doctamper.models.base import validate_probability_map
from doctamper.models.pscc_net.adapter import PSCCAdapter

REPO = Path(os.environ.get("PSCC_NET_DIR", Path(__file__).parents[1] / "external" / "PSCC-Net"))
needs_repo = pytest.mark.skipif(not REPO.exists(), reason="PSCC-Net upstream source not available")


def _encode(h: int, w: int, ext: str = ".jpg") -> bytes:
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.imencode(ext, img)[1].tobytes()


@pytest.mark.parametrize("h,w", [(512, 512), (300, 200), (700, 1100), (1, 900)])
def test_tiling_keeps_original_size(h, w):
    adapter = PSCCAdapter()
    adapter.model = torch.nn.Identity()
    seen = []

    def fake_tile(tile):
        seen.append(tile.shape)
        return tile[..., 0].astype(np.float32) / 255.0

    adapter._infer_tile = fake_tile
    data = _encode(h, w, ".png")
    prob = validate_probability_map(adapter.predict_proba(data), expected_shape=(h, w))
    assert set(seen) == {(512, 512, 3)}
    # Averaging overlapped tiles must reproduce a per-pixel function exactly (no shifted tiles).
    red = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[..., 2]
    np.testing.assert_allclose(prob, red.astype(np.float32) / 255.0, atol=1e-6)


@pytest.mark.parametrize("data", [b"", b"not an image", _encode(64, 64)[:20]])
def test_corrupt_input_raises_value_error(data):
    adapter = PSCCAdapter()
    adapter.model = torch.nn.Identity()
    with pytest.raises(ValueError):
        adapter.predict_proba(data)


def test_predict_before_load_raises():
    with pytest.raises(RuntimeError):
        PSCCAdapter().predict_proba(_encode(64, 64))


@needs_repo
def test_official_weights_and_finetuned_file_reload(tmp_path: Path):
    official = PSCCAdapter(repo_dir=REPO, crop_size=256).load(REPO / "checkpoint")
    jpg = _encode(512, 512)
    prob = validate_probability_map(official.predict_proba(jpg), expected_shape=(512, 512))

    ckpt = tmp_path / "best.pth"
    torch.save({"model": official.model.state_dict(), "crop_size": 256}, ckpt)
    # Default crop_size is 512; the value stored in the checkpoint must win.
    reloaded = PSCCAdapter(repo_dir=REPO).load(ckpt)
    assert reloaded.crop_size == 256
    np.testing.assert_allclose(reloaded.predict_proba(jpg), prob, atol=1e-5)
