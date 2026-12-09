"""End-to-end tests for Stage 1 evaluation, audit, robustness, and verification pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from doctamper.eval import eval_suite
from doctamper.eval.dataset_audit import audit_dataset
from doctamper.eval.eval_suite import run_evaluation_suite
from doctamper.eval.metrics import (
    PixelConfusion,
    binarize_mask,
    binarize_prob,
    compute_pixel_confusion,
    compute_robustness_delta,
)
from doctamper.eval.robustness import generate_jpeg_robustness_sets
from doctamper.eval.verify_run import verify_run
from doctamper.models.base import ForgeryModelAdapter, validate_probability_map


class DummyAdapter(ForgeryModelAdapter):
    """Deterministic adapter returning higher probability inside the image center."""

    model_id = "dummy"

    def load(self, checkpoint_path: str | Path, device: str = "cpu") -> "DummyAdapter":
        return self

    def predict_proba(self, image_bytes: bytes) -> np.ndarray:
        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        prob = np.full((h, w), 0.1, dtype=np.float32)
        prob[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 0.85
        return prob


def test_strict_threshold_and_zero_denominator():
    mask = np.array([[0, 127], [128, 255]], dtype=np.uint8)
    assert binarize_mask(mask).tolist() == [[0, 0], [1, 1]]

    prob = np.array([[0.0, 0.5], [0.5001, 1.0]], dtype=np.float32)
    assert binarize_prob(prob).tolist() == [[0, 0], [1, 1]]

    # Zero positive predictions -> Precision/Recall/IoU/F1 all 0.0
    gt = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    pred = np.zeros((2, 2), dtype=np.uint8)
    conf = compute_pixel_confusion(gt, pred)
    assert (conf.tp, conf.fp, conf.fn, conf.tn) == (0, 0, 2, 2)
    assert conf.precision == 0.0
    assert conf.recall == 0.0
    assert conf.iou == 0.0
    assert conf.f1 == 0.0

    # Robustness delta when original F1 == 0 -> retention is None
    d0 = compute_robustness_delta(0.0, 0.0)
    assert d0["F1_drop"] == 0.0
    assert d0["F1_retention"] is None


def test_validate_probability_map_rejects_invalid():
    with pytest.raises(TypeError):
        validate_probability_map(np.zeros((8, 8), dtype=np.float64))
    with pytest.raises(ValueError):
        validate_probability_map(np.full((8, 8), 1.2, dtype=np.float32))
    with pytest.raises(ValueError):
        validate_probability_map(np.full((8, 8), np.nan, dtype=np.float32))
    with pytest.raises(ValueError):
        validate_probability_map(np.zeros((8, 8), dtype=np.float32), expected_shape=(16, 16))


def test_micro_average_not_macro():
    # Image 1: 10 TP, 0 FP, 0 FN (F1 = 1.0)
    # Image 2: 0 TP, 10 FP, 90 FN (F1 = 0.0)
    # Micro F1 = 20 / (20 + 10 + 90) = 20/120 = 1/6, NOT macro mean 0.5
    acc = PixelConfusion()
    acc.update(PixelConfusion(tp=10, fp=0, fn=0, tn=90))
    acc.update(PixelConfusion(tp=0, fp=10, fn=90, tn=0))
    assert np.isclose(acc.f1, 20.0 / 120.0)


def _create_synthetic_dataset(root: Path, size: int = 64) -> None:
    rng = np.random.default_rng(123)
    for split, n_per_type in (("train", 2), ("val", 1), ("test", 2)):
        for t_type in ("Generation", "CopyMove", "Splicing"):
            for sub in ("originals", "tampered", "roi_mask"):
                (root / split / t_type / sub).mkdir(parents=True, exist_ok=True)
            for i in range(n_per_type):
                name = f"{split}_{t_type}_{i}.jpg"
                orig = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
                tamp = orig.copy()
                tamp[size // 4 : (3 * size) // 4, size // 4 : (3 * size) // 4] = 200
                mask = np.zeros((size, size), dtype=np.uint8)
                # Slightly shifted GT so IoU is non-trivial (< 1.0)
                mask[size // 4 : (3 * size) // 4, size // 4 + i * 2 : (3 * size) // 4] = 255

                cv2.imwrite(str(root / split / t_type / "originals" / name), orig)
                cv2.imwrite(str(root / split / t_type / "tampered" / name), tamp)
                cv2.imwrite(str(root / split / t_type / "roi_mask" / name), mask)


def test_end_to_end_stage1_pipeline(tmp_path: Path):
    size = 64
    data_dir = tmp_path / "vietnam_v02"
    meta_dir = tmp_path / "data"
    rob_dir = tmp_path / "rob_jpeg"
    run_dir = tmp_path / "results" / "vietnam" / "dummy" / "run_01"
    _create_synthetic_dataset(data_dir, size=size)

    # Step 1: Audit & manifests
    audit_paths = audit_dataset(
        data_dir=data_dir,
        out_dir=meta_dir,
        expected_size=(size, size),
        rep_per_type=1,
        benchmark_n=4,
        seed=42,
    )
    df_audit = pd.read_csv(audit_paths["audit"])
    assert int(df_audit.loc[df_audit["Split"] == "Test", "Valid"].iloc[0]) == 6
    assert len(pd.read_csv(audit_paths["representative_ids"])) == 3
    assert len(pd.read_csv(audit_paths["benchmark_ids"])) == 4

    # Step 7 prep: Independent JPEG sets
    rob_manifest = generate_jpeg_robustness_sets(
        manifest_csv=audit_paths["manifest"],
        data_dir=data_dir,
        out_dir=rob_dir,
        qualities=(90, 80, 75),
    )
    assert len(pd.read_csv(rob_manifest)) == 6 * 3

    # Steps 6-8: Shared evaluation suite
    adapter = DummyAdapter().load("unused.pth", device="cpu")
    outputs = run_evaluation_suite(
        adapter=adapter,
        manifest_csv=audit_paths["manifest"],
        data_dir=data_dir,
        out_dir=run_dir,
        mode="finetuned",
        representative_csv=audit_paths["representative_ids"],
        robustness_dir=rob_dir,
    )
    assert outputs["metrics"].exists()
    assert outputs["per_sample"].exists()
    assert outputs["robustness_jpeg"].exists()
    assert outputs["robustness_delta"].exists()
    assert outputs["qualitative_cases"].exists()
    assert outputs["prediction_manifest"].exists()
    assert (run_dir / "figures" / "qualitative_representative_cases.png").exists()
    assert len(list((run_dir / "predictions").glob("*.npy"))) == 3

    # Add required provenance files and verify run -> PASS
    (run_dir / "README.md").write_text("# Dummy run\n")
    (run_dir / "model_config.json").write_text("{}\n")
    (run_dir / "environment.json").write_text("{}\n")

    rep_ok = verify_run(
        run_dir=run_dir,
        expected_test_samples=6,
        expected_pixels_per_image=size * size,
    )
    assert rep_ok.passed, f"Expected PASS, got errors: {rep_ok.errors}"

    # Tamper with reported F1 and confirm verifier catches the mismatch -> FAIL
    df_sum = pd.read_csv(outputs["metrics"])
    df_sum.loc[df_sum["Category"] == "All", "F1-score"] = 0.123456
    df_sum.to_csv(outputs["metrics"], index=False)

    rep_bad = verify_run(
        run_dir=run_dir,
        expected_test_samples=6,
        expected_pixels_per_image=size * size,
    )
    assert not rep_bad.passed
    assert any("Micro-average mismatch" in e for e in rep_bad.errors)


def test_qualitative_grid_shows_row_labels(tmp_path: Path, monkeypatch):
    img = tmp_path / "a.png"
    cv2.imwrite(str(img), np.full((16, 16, 3), 255, dtype=np.uint8))
    record = {
        "original_abs_path": img, "tampered_abs_path": img, "tamper_type": "Splicing",
        "sample_key": "test/Splicing/x", "iou": 0.5,
        "gt_binary": np.zeros((16, 16), np.uint8), "pred_binary": np.zeros((16, 16), np.uint8),
    }
    drawn = []
    monkeypatch.setattr(eval_suite.plt, "savefig", lambda *a, **k: drawn.append(eval_suite.plt.gcf()))
    eval_suite._save_5col_grid([record], "t", tmp_path / "grid.png")
    first = drawn[0].axes[0]
    # axis("off") would silently hide the y-label (and the frame around white document crops).
    assert first.axison and "Splicing" in first.get_ylabel() and "IoU=0.500" in first.get_ylabel()
