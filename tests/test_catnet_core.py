from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
from doctamper.models.catnet.checkpoint import read_checkpoint, save_checkpoint
from doctamper.models.catnet.losses import segmentation_loss
from doctamper.models.catnet.model import load_weights, segmentation_logits
from doctamper.models.catnet.preprocessing import JPEGFeatures, aligned_tile, extract_features, model_inputs


def test_model_inputs_and_padding():
    rgb = np.full((7, 9, 3), 255, dtype=np.uint8)
    bins = np.full((8, 16), 20, dtype=np.uint8)
    feat = JPEGFeatures(rgb, bins, np.ones((8, 8), dtype=np.float32))
    input_rgb, input_bins = aligned_tile(feat, 0, 0, 16)
    value = model_inputs(torch.from_numpy(input_rgb[None]), torch.from_numpy(input_bins[None]))
    assert value.shape == (1, 24, 16, 16)
    assert torch.all(value[0, :3, :7, :9] == 1)
    assert torch.all(value[0, :3, 7:, :] == 0)
    assert value[0, 23, 0, 0] == 1
    assert value[0, 3, 15, 15] == 1
    with pytest.raises(ValueError, match="JPEG block grid"):
        aligned_tile(feat, 1, 0, 16)


def test_losses_and_empty_foreground():
    for objective in ("ce_lovasz", "ce_dice"):
        logits = torch.zeros(1, 2, 8, 8, requires_grad=True)
        labels = torch.zeros(1, 8, 8, dtype=torch.long)
        value = segmentation_loss(logits, labels, objective)
        value.backward()
        assert value.isfinite()
        assert logits.grad.isfinite().all()
        assert logits.grad[0, 1, 0, 0] > 0


def test_ce_lovasz_batch_equals_per_image_mean():
    torch.manual_seed(42)
    logits = torch.randn(2, 2, 8, 8)
    labels = torch.randint(0, 2, (2, 8, 8))
    batched = segmentation_loss(logits, labels, "ce_lovasz")
    single = 0.5 * (
        segmentation_loss(logits[:1], labels[:1], "ce_lovasz")
        + segmentation_loss(logits[1:], labels[1:], "ce_lovasz")
    )
    torch.testing.assert_close(batched, single)


def test_checkpoint_is_atomically_replaced_and_strict(tmp_path):
    path = tmp_path / "last.pth"
    sample = torch.nn.Conv2d(2, 2, 1)
    save_checkpoint(path, {"state_dict": sample.state_dict(), "epoch": 1})
    save_checkpoint(path, {"state_dict": sample.state_dict(), "epoch": 2})
    assert read_checkpoint(path)["epoch"] == 2
    assert load_weights(sample, path)["parameter_coverage"] == 1
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match="shape_mismatch"):
        load_weights(torch.nn.Conv2d(3, 2, 1), path)


def test_load_legacy_numpy_checkpoint_metadata(tmp_path):
    source = torch.nn.Conv2d(2, 2, 1)
    saved = BytesIO()
    torch.save({"state_dict": source.state_dict(), "best_perf": np.float64(0.75)}, saved)
    path = tmp_path / "legacy.pth.tar"
    with ZipFile(saved) as modern, ZipFile(path, "w") as legacy:
        for name in modern.namelist():
            content = modern.read(name)
            if name.endswith("/data.pkl"):
                content = content.replace(b"cnumpy._core.multiarray\nscalar\n",
                                          b"cnumpy.core.multiarray\nscalar\n")
                assert b"cnumpy.core.multiarray\nscalar\n" in content
            legacy.writestr(name, content)
    loaded = torch.nn.Conv2d(2, 2, 1)
    assert load_weights(loaded, path)["parameter_coverage"] == 1
    torch.testing.assert_close(loaded.weight, source.weight)


def test_synchronized_quantized_jpeg():
    pytest.importorskip("jpegio")
    with BytesIO() as stream:
        Image.new("RGB", (16, 16), (128, 128, 128)).save(stream, "JPEG", quality=80, subsampling=0)
        data = stream.getvalue()
    features = extract_features(data)
    assert features.rgb.shape == (16, 16, 3)
    assert features.bins.dtype == np.uint8
    assert not features.bins.any()
    with Image.open(BytesIO(data)) as image:
        expected = np.array(image.quantization[0]).reshape(8, 8)
    np.testing.assert_array_equal(features.qtable, expected)


def test_pinned_full_graph_uses_both_streams():
    from doctamper.models.catnet.bootstrap import prepare_source
    from doctamper.models.catnet.model import build_model

    upstream = os.environ.get("CATNET_TEST_UPSTREAM")
    if not upstream:
        pytest.skip("Set CATNET_TEST_UPSTREAM to the pinned source directory.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    root = prepare_source(Path(upstream), upstream, online=False)
    model = build_model(root).eval()
    inputs = model_inputs(torch.full((1, 64, 64, 3), 140), torch.zeros(1, 64, 64))
    quant = torch.full((1, 1, 8, 8), 10.0)
    logits = segmentation_logits(model, inputs, quant)
    assert logits.shape == (1, 2, 64, 64)
    logits.square().mean().backward()
    assert model.conv1.weight.grad is not None
    assert any(p.grad is not None for n, p in model.named_parameters() if n.startswith("dc_layer0"))
