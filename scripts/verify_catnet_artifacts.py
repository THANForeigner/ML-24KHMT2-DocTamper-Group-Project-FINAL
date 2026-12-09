"""Audit a downloaded CAT-Net evaluation run or a Kaggle run status package."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from doctamper.eval.metrics import PixelConfusion, TAMPER_CATEGORIES
from doctamper.eval.verify_run import verify_run

CONDITIONS = {"Original", "QF=90", "QF=80", "QF=75"}
COUNT_COLS = ["tp", "fp", "fn", "tn"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_robustness(metrics, expected_samples=815):
    counts = pd.read_csv(metrics / "robustness_per_sample.csv", keep_default_na=False)
    table = pd.read_csv(metrics / "robustness_jpeg.csv")
    errors = []
    if counts.duplicated(["JPEG_Quality", "sample_key"]).any() or table["JPEG_Quality"].duplicated().any():
        errors.append("Duplicate JPEG quality/sample rows.")
    if set(counts["JPEG_Quality"]) != CONDITIONS or set(table["JPEG_Quality"]) != CONDITIONS:
        errors.append("Expected all four JPEG conditions.")
        return errors
    samples = counts[counts["JPEG_Quality"] == "Original"].set_index("sample_key")
    if len(samples) != expected_samples:
        errors.append(f"Expected {expected_samples} Original records.")
    for condition, group in counts.groupby("JPEG_Quality"):
        if len(group) != expected_samples or set(group["sample_key"]) != set(samples.index):
            errors.append(f"{condition}: Expected same set of sample keys as Original.")
        if set(group["tamper_type"]) != set(TAMPER_CATEGORIES):
            errors.append(f"{condition}: Incomplete tamper types.")
        numeric = group[COUNT_COLS].to_numpy(dtype=float)
        if (not np.isfinite(numeric).all() or (numeric < 0).any()
                or not np.equal(numeric, np.floor(numeric)).all()
                or not np.equal(numeric.sum(axis=1), 512 * 512).all()):
            errors.append(f"{condition}: Pixel count invariants failed.")
            continue
        derived = PixelConfusion(*numeric.sum(axis=0).astype("int64")).to_metrics_dict()
        observed = table[table["JPEG_Quality"] == condition].iloc[0]
        if any(not np.isclose(observed[key], val, atol=1e-9, rtol=1e-9) for key, val in derived.items()):
            errors.append(f"{condition}: Aggregate metrics differ from per-image counts.")
    return errors


def check_inventory(run_dir):
    inventory = read_json(run_dir / "artifact_inventory.json")
    errors, listed = [], set()
    root = run_dir.resolve()
    for record in inventory:
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path in listed:
            errors.append(f"Invalid, missing or duplicate artifact: {record['path']}")
            continue
        listed.add(path)
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                errors.append(f"Artifact checksum mismatch: {record['path']}")
    actual = {file.resolve() for file in root.rglob("*") if file.is_file()}
    actual.discard(root / "artifact_inventory.json")
    if listed != actual:
        errors.append("Inventory does not match the set of files in the report directory.")
    return errors


def verify_output(root):
    if not root.is_dir():
        return {"status": "FAIL", "issues": ["Output directory does not exist."]}
    summary_path = root / "run_summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else {}
    if summary.get("status") in {"blocked", "partial"}:
        return {"status": "PARTIAL", "issues": [summary.get("error", summary.get("stage", "Unfinished"))]}
    run_root = root / "results/vietnam/catnet"
    runs = sorted(path for path in run_root.iterdir() if path.is_dir()) if run_root.is_dir() else [root]
    errors = []
    for run in runs:
        try:
            lock = read_json(run / "evaluation_lock.json")
            expected = {"pixel_common": 0.5, "image_common": 0.001}
            if any(lock["thresholds"][name] != value for name, value in expected.items()):
                errors.append(f"{run.name}: Locked common thresholds differ from the protocol.")
            errors.extend(check_inventory(run))
            errors.extend(check_robustness(run / "metrics"))
            if (run / "metrics/exp2_finetuned_metrics.csv").exists():
                errors.extend(verify_run(run).errors)
                for path in (run / "predictions").rglob("*.npy"):
                    array = np.load(path, allow_pickle=False)
                    if (array.shape != (512, 512) or array.dtype != np.float32
                            or not np.isfinite(array).all() or np.any((array < 0) | (array > 1))):
                        errors.append(f"Invalid representative probability map: {path.name}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{run.name}: {exc}")
    if not runs:
        errors.append("No evaluation run directory.")
    return {"status": "FAIL" if errors else "PASS", "issues": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Downloaded Test output or an individual run directory.")
    args = parser.parse_args()
    try:
        report = verify_output(args.output)
    except (OSError, ValueError) as exc:
        report = {"status": "FAIL", "issues": [str(exc)]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return {"PASS": 0, "FAIL": 1, "PARTIAL": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
