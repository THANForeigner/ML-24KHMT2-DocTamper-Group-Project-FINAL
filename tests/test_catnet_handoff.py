from io import BytesIO
import hashlib
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("torch")
from doctamper.models.catnet.evaluation import file_record, verified_file


def test_evaluation_lock_rejects_tampered_checkpoint(tmp_path):
    checkpoint = tmp_path / "best.pth"
    checkpoint.write_bytes(b"small fixture for the file-integrity contract")
    record = file_record(tmp_path, checkpoint)
    assert verified_file(tmp_path, record) == checkpoint
    checkpoint.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="hash mismatch"):
        verified_file(tmp_path, record)


def test_evaluation_lock_rejects_paths_outside_bundle(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    with pytest.raises(ValueError, match="invalid locked path"):
        verified_file(bundle, {"path": "../outside.pth", "sha256": ""})


def test_notebooks_use_identical_versioned_source():
    nbformat = pytest.importorskip("nbformat")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    try:
        from build_catnet_notebooks import notebook

        training, testing = [
            nbformat.reads(json.dumps(notebook(kind)), as_version=4) for kind in ("Training", "Test")
        ]
    finally:
        sys.path.pop(0)
    notebooks_sources = []
    for value in (training, testing):
        nbformat.validate(value)
        sources = {}
        for cell in value.cells:
            if cell.cell_type == "code":
                if cell.source.startswith("%%writefile "):
                    target, _, source = cell.source.partition("\n")
                    path = target.removeprefix("%%writefile /kaggle/working/catnet-source/")
                    assert source == (root / path).read_text(encoding="utf-8").rstrip("\n") + "\n"
                    sources[path] = source
                    if path.endswith(".py"):
                        compile(source, path, "exec")
                else:
                    compile(cell.source, "<catnet-notebook>", "exec")
        notebooks_sources.append(sources)
    assert notebooks_sources[0] == notebooks_sources[1]
    assert "src/doctamper/models/catnet/trainer.py" in notebooks_sources[0]
    assert "render_report" in training.cells[-1].source
    assert "run_test" in testing.cells[-1].source
    assert "run_training" not in testing.cells[-1].source


def test_mirror_mismatch_does_not_publish_checkpoint(tmp_path, monkeypatch):
    from doctamper.models.catnet import bootstrap

    candidate = b"fixture, not an actual model"
    monkeypatch.setattr(bootstrap, "urlopen", lambda *args, **kwargs: BytesIO(candidate))
    monkeypatch.setattr(bootstrap, "OFFICIAL_BAIDU_SIZE", len(candidate))
    monkeypatch.setattr(bootstrap, "MIRROR_SHA256", hashlib.sha256(candidate).hexdigest())
    with pytest.raises(ValueError, match="does not match the publisher"):
        bootstrap.verify_public_mirror(tmp_path)
    assert list(tmp_path.iterdir()) == []
