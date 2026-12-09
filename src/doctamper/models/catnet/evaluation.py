"""Locked Vietnam V02 evaluation and Kaggle handoff."""

import gc
import json
from pathlib import Path
from shutil import copy2
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ...eval.eval_suite import run_evaluation_suite
from ...eval.metrics import PixelConfusion, compute_pixel_confusion
from ...eval.robustness import ENCODER_SPEC, generate_jpeg_robustness_sets
from ...eval.verify_run import verify_run
from .adapter import CATNetAdapter, predict_tile
from .app_smoke import run_application_smoke
from .bootstrap import prepare_source, save_environment, sha256, write_json
from .dataset import discover_dataset, read_mask
from .preprocessing import extract_features

FIELDS = {
    "manifest": "vietnam_v02_manifest.csv",
    "representative_ids": "representative_ids.csv",
    "benchmark_ids": "benchmark_ids.csv",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_record(root, path):
    return {"path": Path(path).relative_to(root).as_posix(), "sha256": sha256(path)}


def verified_file(root, record):
    root = Path(root).resolve()
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or invalid locked path: {record['path']}")
    if sha256(path) != record["sha256"]:
        raise ValueError(f"Locked hash mismatch: {record['path']}")
    return path


def source_records(source_tree):
    paths = sorted((source_tree / "src/doctamper").rglob("*.py"))
    paths += sorted((source_tree / "configs/catnet").glob("*.yaml"))
    return [file_record(source_tree, path) for path in paths]


def sweep_validation_thresholds(adapter, frame, dataset_root):
    thresholds = sorted(set(np.arange(0.1, 0.901, 0.05).round(2).tolist() + [0.5]))
    stats = {threshold: PixelConfusion() for threshold in thresholds}
    val = frame[frame["split"] == "val"]
    if len(val) != 819:
        raise ValueError("Threshold selection requires all 819 validation tampered samples.")
    for row in val.itertuples(index=False):
        probability = adapter.predict_proba((dataset_root / row.tampered_path).read_bytes())
        target = read_mask(dataset_root / row.mask_path)
        for threshold in thresholds:
            stats[threshold].update(compute_pixel_confusion(target, probability > threshold))
    rows = [
        {"Pixel threshold": threshold, "Val IoU": confusion.iou, "Val Precision": confusion.precision,
         "Val Recall": confusion.recall, "Val F1": confusion.f1}
        for threshold, confusion in stats.items()
    ]
    best = max(rows, key=lambda row: (row["Val F1"], row["Val Precision"], row["Pixel threshold"]))
    return pd.DataFrame(rows), best["Pixel threshold"]


def _plot_history(directory, experiment):
    frame = pd.read_csv(directory / "train_history.csv")
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(frame["epoch"], frame["train_loss"], label="Train loss")
    axis.plot(frame["epoch"], frame["val_loss"], label="Validation loss")
    axis.plot(frame["epoch"], frame["val_f1"], label="Validation micro-F1")
    axis.set(xlabel="Epoch", title=experiment)
    axis.legend()
    figure.savefig(directory / "training_curves.png", dpi=200)
    plt.close(figure)
    if experiment == "CAT-03":
        draws = pd.read_csv(directory / "cltd_history.csv")
        counts = draws.dropna(subset=["qf"]).groupby(["epoch", "qf"]).size().rename("count")
        counts.to_csv(directory / "cltd_quality_distribution.csv")
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(draws.groupby("epoch")["q_min"].min(), label="Curriculum floor")
        axis.plot(draws.groupby("epoch")["qf"].min(), label="Lowest sampled QF")
        axis.set(xlabel="Epoch", ylabel="JPEG quality", title="CLTD coverage")
        axis.legend()
        figure.savefig(directory / "cltd_schedule.png", dpi=200)
        plt.close(figure)


def package_training(root, source_tree, dataset_root, paths, official, provenance, settings):
    trials = []
    for experiment in ("CAT-02", "CAT-03", "CAT-05", "CAT-06"):
        directory = root / "checkpoints/catnet" / experiment
        record_path = directory / "trial.json"
        if not record_path.exists():
            continue
        trial = load_json(record_path)
        trials.append({"experiment": experiment, **trial})
        _plot_history(directory, experiment)
    if trials:
        pd.DataFrame([
            {"Model": t["experiment"], "Best epoch": t["best"]["epoch"],
             "Epochs completed": t["epoch_count"], "Best val F1": t["best"]["val_f1"],
             "Best val IoU": t["best"]["val_iou"], "Train time (s)": t["train_time_sec"],
             "Peak VRAM (MB)": t["peak_vram_mb"]}
            for t in trials
        ]).to_csv(root / "training_summary.csv", index=False)
        pd.json_normalize(trials).to_csv(root / "trial_registry.csv", index=False)
    if not {"CAT-02", "CAT-03"} <= {t["experiment"] for t in trials} or not all(t["finished"] for t in trials):
        write_json(root / "run_summary.json", {
            "status": "partial", "stage": "training", "trials": trials, "test": "NOT EXECUTED",
        })
        return

    winner = sorted(trials, key=lambda t: (-t["best"]["val_f1"], -t["best"]["val_precision"],
                                            t["best"]["epoch"], t["experiment"]))[0]
    if not Path(official).is_relative_to(root):
        target = root / Path(official).name
        copy2(official, target)
        official = target
    records = {"CAT-01": file_record(root, official)}
    for trial in trials:
        experiment = trial["experiment"]
        records[experiment] = file_record(root, root / "checkpoints/catnet" / experiment / "best.pth")
    paired = [t for t in trials if t["experiment"] in {"CAT-02", "CAT-03"}]
    paired_updates = paired[0]["matched_optimizer_updates"]
    if paired_updates is None or any(t["matched_optimizer_updates"] != paired_updates for t in paired):
        raise ValueError("Two checkpoints at identical optimizer updates are required for the CLTD comparison.")
    for trial in paired:
        name = trial["experiment"]
        records[f"{name}-matched"] = file_record(root, root / "checkpoints/catnet" / name / "matched.pth")

    frame = pd.read_csv(paths["manifest"])
    upstream = prepare_source(root, settings.get("upstream_path"), online=settings.get("online", True))
    adapter = CATNetAdapter(upstream).load(verified_file(root, records[winner["experiment"]]), "cuda:0")
    analysis, threshold = sweep_validation_thresholds(adapter, frame, dataset_root)
    analysis.to_csv(root / "threshold_analysis.csv", index=False)
    del adapter
    torch.cuda.empty_cache()
    thresholds = {"pixel_common": 0.5, "image_common": 0.001, "pixel_validation": threshold,
                  "image_validation_status": "blocked_by_current_protocol"}
    write_json(root / "thresholds.json", thresholds)
    robustness_dir = Path(settings.get("shared_robustness_path") or root / "jpeg_robustness")
    cache_manifest = robustness_dir / "jpeg_robustness_manifest.csv"
    if not cache_manifest.exists():
        if settings.get("shared_robustness_path"):
            raise FileNotFoundError(cache_manifest)
        generate_jpeg_robustness_sets(paths["manifest"], dataset_root, robustness_dir)
    if not robustness_dir.is_relative_to(root):
        from shutil import copytree
        destination = root / "jpeg_robustness"
        copytree(robustness_dir, destination, dirs_exist_ok=True)
        cache_manifest = destination / cache_manifest.name
    lock = {
        "schema": 1, "dataset": "thaihon39/vietnam-document-forgery-v02",
        "dataset_assets": {key: file_record(root, paths[key]) for key in FIELDS},
        "official_weights": records["CAT-01"], "checkpoints": records,
        "cat_best": winner["experiment"], "selection": winner["best"],
        "matched_optimizer_updates": paired_updates,
        "trials": trials,
        "rationale": "Highest unrounded validation micro-F1 at 0.5; then precision, earlier epoch and ID.",
        "thresholds": thresholds,
        "thresholds_file": file_record(root, root / "thresholds.json"),
        "robustness": file_record(root, cache_manifest),
        "encoder": {"spec": ENCODER_SPEC, "opencv": cv2.__version__, "subsampling": "encoder default"},
        "provenance": provenance, "source": source_records(source_tree),
        "protocol": file_record(source_tree, source_tree / "docs/experiment_protocol.md"),
    }
    write_json(root / "evaluation_lock.json", lock)
    write_json(root / "run_summary.json", {"status": "completed", "stage": "locked", "trials": trials,
                                           "cat_best": winner["experiment"], "test": "NOT EXECUTED"})


def _verify_dataset(dataset_root, frame, cache_manifest):
    expected = {"train": 2973, "val": 819, "test": 815}
    if frame["split"].value_counts().to_dict() != expected or frame["sample_key"].duplicated().any():
        raise ValueError("Locked manifest has invalid split counts or duplicate keys.")
    test = frame[frame["split"] == "test"]
    for row in test.itertuples(index=False):
        for relative, expected_hash in ((row.tampered_path, row.tampered_sha256),
                                        (row.mask_path, row.mask_sha256),
                                        (row.original_path, row.original_sha256)):
            verified_file(dataset_root, {"path": relative, "sha256": expected_hash})
    cache = pd.read_csv(cache_manifest)
    if len(cache) != 815 * 3 or cache.duplicated(["sample_key", "qf"]).any():
        raise ValueError("Robustness cache has invalid counts or duplicate keys.")
    reference = dict(zip(test["sample_key"], test["tampered_sha256"], strict=True))
    for quality in (90, 80, 75):
        rows = cache[cache["qf"] == quality]
        if set(rows["sample_key"]) != set(reference):
            raise ValueError(f"Incomplete robustness cache for {quality}")
        for row in rows.itertuples(index=False):
            if row.source_sha256 != reference[row.sample_key]:
                raise ValueError(f"Robustness cache source mismatch: {row.sample_key}")
            verified_file(cache_manifest.parent, {"path": row.path, "sha256": row.sha256})


def _unique_bundle(settings):
    if settings.get("training_bundle"):
        return Path(settings["training_bundle"])
    locks = sorted(Path(settings["input"]).rglob("evaluation_lock.json"))
    if len(locks) != 1:
        raise ValueError(f"Attach one locked training output or set training_bundle. Found {locks}")
    return locks[0].parent


@torch.inference_mode()
def benchmark(adapter, dataset_root, benchmark_csv, checkpoint, experiment):
    paths = pd.read_csv(benchmark_csv)["tampered_path"].tolist()
    if len(paths) != 100 or len(set(paths)) != 100:
        raise ValueError("Benchmark requires 100 unique shared image paths.")
    if "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Official benchmark requires NVIDIA T4.")
    samples = [(dataset_root / path).read_bytes() for path in paths]
    for image_bytes in samples[:10]:
        adapter.predict_proba(image_bytes)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    values = []
    for image_bytes in samples:
        t0 = perf_counter()
        features = extract_features(image_bytes)
        t1 = perf_counter()
        prob = predict_tile(adapter.model, features.rgb, features.bins, features.qtable, adapter.device)
        torch.cuda.synchronize()
        t2 = perf_counter()
        mask = (prob.cpu().numpy() > 0.5)[..., None]
        np.where(mask, features.rgb.astype(np.float32) * 0.55 + [114.75, 0, 0], features.rgb).astype(np.uint8)
        t3 = perf_counter()
        values.append([(t1-t0)*1000, (t2-t1)*1000, (t3-t2)*1000, (t3-t0)*1000])
    samples_ms = np.array(values)
    pre, fwd, post, e2e = samples_ms.mean(axis=0)
    return {"Model": experiment, "Device": torch.cuda.get_device_name(0), "Precision": "FP32",
            "Input": "512×512", "Batch": 1, "N": len(values),
            "Params": adapter.load_report["parameters"], "Weights (MB)": checkpoint.stat().st_size / 2**20,
            "Pre (ms)": pre, "Fwd (ms)": fwd, "Post (ms)": post, "E2E mean (ms)": e2e,
            "E2E P95 (ms)": np.percentile(samples_ms[:, 3], 95),
            "Peak VRAM (MB)": torch.cuda.max_memory_allocated() / 2**20}


def run_test(settings, source_tree):
    source_tree = Path(source_tree)
    bundle = _unique_bundle(settings)
    lock_path = bundle / "evaluation_lock.json"
    lock = load_json(lock_path)
    if lock["thresholds"]["pixel_common"] != 0.5 or lock["thresholds"]["image_common"] != 0.001:
        raise ValueError("Invalid common thresholds.")
    verified_file(source_tree, lock["protocol"])
    if source_records(source_tree) != lock["source"]:
        raise ValueError("Test notebook code or config differs from the locked training bundle.")
    verified_file(bundle, lock["thresholds_file"])
    data_files = {name: verified_file(bundle, record) for name, record in lock["dataset_assets"].items()}
    cache_manifest = verified_file(bundle, lock["robustness"])
    dataset_root = discover_dataset(settings["input"], settings.get("dataset_path"))
    frame = pd.read_csv(data_files["manifest"])
    _verify_dataset(dataset_root, frame, cache_manifest)
    checkpoints = {name: verified_file(bundle, record) for name, record in lock["checkpoints"].items()}

    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    environment = save_environment(output)
    if not environment["gpus"] or "T4" not in environment["gpus"][0]["name"]:
        raise RuntimeError("Kaggle Test requires NVIDIA T4 for the official run.")
    upstream = prepare_source(output, settings.get("upstream_path"), online=settings.get("online", True))
    status = []
    rows = []
    run_directories = {}
    winner = lock["cat_best"]
    for experiment, checkpoint in checkpoints.items():
        mode = "zeroshot" if experiment == "CAT-01" else "finetuned"
        run_id = f"{experiment.lower()}-{lock['checkpoints'][experiment]['sha256'][:12]}"
        directory = output / "results/vietnam/catnet" / run_id
        run_directories[experiment] = directory
        adapter = CATNetAdapter(upstream).load(checkpoint, "cuda:0")
        files = run_evaluation_suite(
            adapter, data_files["manifest"], dataset_root, directory, mode=mode,
            representative_csv=data_files["representative_ids"], robustness_dir=cache_manifest.parent,
            save_robustness_samples=True,
        )
        summary = pd.read_csv(files["metrics"])
        rows.extend({"experiment": experiment, "run_id": run_id, **v}
                    for v in summary.to_dict(orient="records"))
        if experiment == winner:
            perf = benchmark(adapter, dataset_root, data_files["benchmark_ids"], checkpoint, experiment)
            pd.DataFrame([perf]).to_csv(directory / "metrics/inference_benchmark.csv", index=False)
            sample = pd.read_csv(data_files["benchmark_ids"]).iloc[0]["tampered_path"]
            errors = run_application_smoke(
                upstream, checkpoint, (dataset_root / sample).read_bytes(), "cuda:0",
                directory / "metrics/application_smoke_test.csv",
            )
            if errors:
                raise RuntimeError(f"Application smoke failed: {errors}")
        copy2(lock_path, directory / lock_path.name)
        copy2(bundle / "thresholds.json", directory / "thresholds.json")
        config_path = bundle / "checkpoints/catnet" / experiment.removesuffix("-matched") / "model_config.json"
        if not config_path.is_file():
            config_path = bundle / "model_config.json"
        copy2(config_path, directory / "model_config.json")
        copy2(output / "environment.json", directory / "environment.json")
        (directory / "README.md").write_text(
            f"# {experiment}\n\nCheckpoint: `{lock['checkpoints'][experiment]['sha256']}`\n\n"
            f"Evaluation lock: `{sha256(lock_path)}`\n\n"
            "Vietnam V02, strict pixel threshold 0.5. Clean-image FPR and classification are "
            "blocked by the current protocol. See MODEL_REPORT.md and the metrics folder.\n",
            encoding="utf-8",
        )
        table = "\n".join(
            f"- {row['Category']}: IoU {row['IoU']:.4f}, precision {row['Precision']:.4f}, "
            f"recall {row['Recall']:.4f}, F1 {row['F1-score']:.4f}"
            for row in summary.to_dict(orient="records")
        )
        (directory / "MODEL_REPORT.md").write_text(
            f"# CAT-Net v2 · {experiment}\n\n"
            "Full upstream RGB and DCT model, with JPEG luminance coefficients and matching Q-table. "
            "Vietnam V02 uses Rectangle ROI masks.\n\n"
            f"## Segmentation on 815 tampered images\n\n{table}\n\n"
            "## Scope\n\nCAT-Net original benchmarks and Qu Table 4 are separate reproduction "
            "experiments. DTD notebook metrics are historical until scope, encoder and hardware "
            "are verified for each comparison. FPR and clean-image classification require an "
            "approved protocol extension. See robustness CSVs and qualitative cases for measured outputs.\n",
            encoding="utf-8",
        )
        if mode != "zeroshot":
            result = verify_run(directory)
            if result.errors:
                raise ValueError(result.errors)
        status.append({"experiment": experiment, "run_id": run_id,
                       "clean_fpr": "blocked_by_current_protocol", "status": "evaluated"})
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
    comparison = pd.DataFrame(rows)
    best_folder = run_directories[winner]
    comparison.to_csv(best_folder / "metrics/comparison_by_tamper_type.csv", index=False)
    paired_reports = []
    for name, factor in (("CAT-02", "Uniform JPEG quality"), ("CAT-03", "CLTD JPEG quality")):
        key = f"{name}-matched"
        directory = run_directories[key]
        point = comparison[(comparison["experiment"] == key) & (comparison["Category"] == "All")].iloc[0]
        robustness = pd.read_csv(directory / "metrics/robustness_jpeg.csv").set_index("JPEG_Quality")
        paired_reports.append({
            "Variant": key,
            "Changed factor": factor,
            "Optimizer updates": lock["matched_optimizer_updates"],
            "Test IoU": point["IoU"],
            "Test F1": point["F1-score"],
            "Q75 F1": robustness.loc["QF=75", "F1-score"],
        })
    pd.DataFrame(paired_reports).to_csv(best_folder / "metrics/ablation_metrics.csv", index=False)
    display = comparison[comparison["experiment"].isin(["CAT-01", winner])]
    axis = display.pivot(index="Category", columns="experiment", values="F1-score").plot.bar(
        ylim=(0, 1), ylabel="Pixel micro-F1", rot=0
    )
    axis.figure.savefig(best_folder / "figures/finetune_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(axis.figure)
    for directory in run_directories.values():
        inventory_path = directory / "artifact_inventory.json"
        inventory = [file_record(directory, p) for p in sorted(directory.rglob("*"))
                     if p.is_file() and p != inventory_path]
        write_json(inventory_path, inventory)
    write_json(output / "run_summary.json", {
        "status": "completed", "cat_best": winner, "runs": status,
        "lock_sha256": sha256(lock_path), "protocol_extensions": "blocked_by_current_protocol",
    })
