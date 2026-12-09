import importlib.util
import json
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/verify_catnet_artifacts.py"
SPEC = importlib.util.spec_from_file_location("catnet_artifact_validator", SCRIPT)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


def test_blocked_kaggle_run_is_partial(tmp_path):
    (tmp_path / "run_summary.json").write_text(
        json.dumps({"status": "blocked", "stage": "official_checkpoint", "error": "Missing checkpoint"}),
        encoding="utf-8",
    )
    assert validator.verify_output(tmp_path) == {"status": "PARTIAL", "issues": ["Missing checkpoint"]}


def test_robustness_validator_reconstructs_micro_metrics(tmp_path):
    counts, aggregate = [], []
    for condition in sorted(validator.CONDITIONS):
        for category in validator.TAMPER_CATEGORIES:
            counts.append({"sample_key": f"test/{category}/fixture", "JPEG_Quality": condition,
                           "tamper_type": category, "tp": 128, "tn": 512 * 512 - 128, "fp": 0, "fn": 0})
        aggregate.append({"JPEG_Quality": condition, "IoU": 1, "Precision": 1, "Recall": 1,
                          "F1-score": 1})
    pd.DataFrame(counts).to_csv(tmp_path / "robustness_per_sample.csv", index=False)
    table_path = tmp_path / "robustness_jpeg.csv"
    pd.DataFrame(aggregate).to_csv(table_path, index=False)
    assert validator.check_robustness(tmp_path, expected_samples=3) == []
    aggregate[0]["F1-score"] = 0.99
    pd.DataFrame(aggregate).to_csv(table_path, index=False)
    assert len(validator.check_robustness(tmp_path, expected_samples=3)) == 1
