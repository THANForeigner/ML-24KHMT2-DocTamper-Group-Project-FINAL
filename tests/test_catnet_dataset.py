import numpy as np
import pandas as pd
from PIL import Image
import pytest

pytest.importorskip("torch")
from doctamper.models.catnet.dataset import TamperedDataset, read_mask


def test_validation_mask_threshold_boundaries(tmp_path):
    path = tmp_path / "roi.png"
    Image.fromarray(np.array([[0, 127], [128, 255]], dtype=np.uint8)).save(path)
    np.testing.assert_array_equal(read_mask(path), [[0, 0], [1, 1]])


def test_training_loader_only_reads_tampered_from_requested_split(tmp_path):
    mask_path = tmp_path / "mask.png"
    Image.new("L", (2, 2), color=255).save(mask_path)
    rows = []
    for split in ("train", "val", "test"):
        image_path = tmp_path / f"{split}.jpg"
        image_path.write_bytes(split.encode("ascii"))
        rows.append({
            "split": split,
            "tampered_path": image_path.name,
            "mask_path": mask_path.name,
            "original_path": "intentionally-absent.jpg",
        })
    manifest = pd.DataFrame(rows)
    train = TamperedDataset(tmp_path, manifest, "train")
    assert len(train) == 1
    assert train[0][0] == b"train"
    assert TamperedDataset(tmp_path, manifest, "val")[0][0] == b"val"
    with pytest.raises(ValueError, match="only supports train or val"):
        TamperedDataset(tmp_path, manifest, "test")
