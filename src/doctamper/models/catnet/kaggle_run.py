"""Notebook orchestration for the private Kaggle CAT-Net runs."""

from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import yaml

from .bootstrap import prepare_checkpoint, prepare_source, save_environment, sha256, verify_public_mirror, write_json
from .checkpoint import config_hash
from .dataset import TamperedDataset, checked_manifest, decode_sample, discover_dataset
from .losses import segmentation_loss
from .model import UPSTREAM_COMMIT, build_model, load_weights, segmentation_logits
from .preprocessing import model_inputs
from .trainer import train_experiment


def smoke_test(model, train, output):
    model = model.cuda().eval()
    rgb, dct, qtable, mask = [torch.from_numpy(x).unsqueeze(0).cuda()
                              for x in decode_sample(train[0])]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = perf_counter()
    logits = segmentation_logits(model, model_inputs(rgb, dct), qtable)
    probabilities = logits.softmax(1)[:, 1].detach()
    assert probabilities.shape == (1, 512, 512)
    assert torch.isfinite(probabilities).all() and probabilities.std().item() > 0
    loss = segmentation_loss(logits, mask)
    loss.backward()
    has_gradient = lambda p: p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().max())
    groups = {
        "RGB": any(has_gradient(p) for name, p in model.named_parameters() if name.startswith("conv1.")),
        "DCT": any(has_gradient(p) for name, p in model.named_parameters() if name.startswith("dc_layer0")),
    }
    torch.cuda.synchronize()
    if not all(groups.values()) or not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss or missing stream gradients: {groups}")
    summary = {
        "device": torch.cuda.get_device_name(0), "precision": "FP32",
        "elapsed_sec": perf_counter() - started,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
        "loss": loss.item(), "std_probability": probabilities.std().item(), "gradients": groups,
    }
    model.zero_grad(set_to_none=True)
    write_json(output / "gpu_smoke.json", summary)
    pd.DataFrame([
        {"Test case": "Load checkpoint", "Expected": "100% coverage", "Status": "PASS", "Notes": "Strict"},
        {"Test case": "JPEG 512×512", "Expected": "512×512 finite map", "Status": "PASS", "Notes": "FP32"},
        {"Test case": "Forward/backward", "Expected": "Finite loss and both gradients", "Status": "PASS",
         "Notes": str(groups)},
        {"Test case": "Reload best.pth", "Expected": "Parity", "Status": "NOT EXECUTED",
         "Notes": "Requires fine-tuning checkpoint"},
    ]).to_csv(output / "smoke_test.csv", index=False)
    print(summary, flush=True)
    return summary


def run_training(settings, source_tree):
    deadline = perf_counter() + 3600 * float(settings.get("session_hours", 10))
    root = Path(settings["output"])
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / "run_summary.json"
    source_tree = Path(source_tree)
    stage = "environment"
    try:
        environment = save_environment(root)
        mode = settings.get("mode", "full")
        if mode != "audit" and not any("T4" in gpu["name"] for gpu in environment["gpus"][:1]):
            raise RuntimeError(f"Select Kaggle T4. Visible GPU(s): {environment['gpus']}")
        print(f"GPU ready: {environment['gpus']}", flush=True)
        upstream = prepare_source(root, settings.get("upstream_path"), settings.get("online", True))
        config_dir = source_tree / "configs/catnet"
        stage = "dataset_audit"
        dataset_root = discover_dataset(settings["input"], settings.get("dataset_path"))
        frame, paths = checked_manifest(
            dataset_root, root / "data", settings.get("shared_data_path"), settings.get("source_metadata_path")
        )
        print(f"Dataset audit passed: {len(frame)} triplets", flush=True)
        train = TamperedDataset(dataset_root, frame, "train")
        val = TamperedDataset(dataset_root, frame, "val")
        stage = "jpeg_preprocessing"
        rgb, bins, qtable, mask = decode_sample(train[0])
        write_json(root / "jpeg_smoke.json", {
            "rgb": list(rgb.shape), "bins": list(bins.shape),
            "qtable": list(qtable.shape), "foreground_pixels": int(mask.sum()),
        })
        stage = "official_checkpoint"
        if settings.get("verify_public_mirror") and not settings.get("checkpoint_path"):
            weights, origin = verify_public_mirror(root)
        else:
            weights, origin = prepare_checkpoint(root, settings.get("checkpoint_path"),
                                                 settings.get("checkpoint_sha256"),
                                                 settings.get("online", True))
        model = build_model(upstream)
        coverage = load_weights(model, weights)
        official = {"architecture": "CAT_full v2", "upstream_commit": UPSTREAM_COMMIT,
                    "official_weights": origin, **coverage}
        write_json(root / "model_config.json", official)
        if mode == "audit":
            write_json(status_path, {"status": "completed", "mode": "audit",
                                     "training": "NOT EXECUTED", "test": "NOT EXECUTED"})
            return
        stage = "gpu_smoke"
        smoke = smoke_test(model, train, root)
        del model
        torch.cuda.empty_cache()
        if mode == "smoke":
            write_json(status_path, {"status": "completed", "mode": "smoke", "training": "NOT EXECUTED",
                                     "test": "NOT EXECUTED", "gpu": smoke["device"]})
            return

        config = yaml.safe_load((config_dir / "base.yaml").read_text(encoding="utf-8"))
        config.update(settings.get("training_overrides", {}))
        stage = "validation_gates"
        from .evaluation import load_json, source_records
        from .gates import run_gates
        resume_root = settings.get("resume_root")
        pilot_path = Path(resume_root) / "pilot_selection.json" if resume_root else None

        def initialized_model():
            model = build_model(upstream)
            load_weights(model, weights)
            return model

        if pilot_path and pilot_path.is_file():
            from shutil import copy2
            for name in ("pilot_selection.json", "pilot_trials.json", "overfit_history.csv"):
                copy2(Path(resume_root) / name, root / name)
            for name in ("overfit_attempts.csv", "overfit_optimizer_steps.csv"):
                artifact = Path(resume_root) / name
                if artifact.is_file():
                    copy2(artifact, root / name)
            selected_pilot = load_json(pilot_path)
        else:
            selected_pilot = run_gates(initialized_model, train, val, config, root)
        config["lr"] = selected_pilot["lr"]
        config["amp"] = selected_pilot.get("amp", config["amp"])
        if config["min_lr"] >= config["lr"]:
            config["min_lr"] = config["lr"] / 10
        stage = "training"
        provenance = {
            "upstream_commit": UPSTREAM_COMMIT, "official_checkpoint_sha256": origin["sha256"],
            "manifest_sha256": sha256(paths["manifest"]),
            "protocol_sha256": sha256(source_tree / "docs/experiment_protocol.md"),
            "source_config_sha256": config_hash(source_records(source_tree)),
        }
        trials = []
        selected = settings.get("experiments") or ["CAT-02", "CAT-03"]
        overrides = {"CAT-02": "finetune", "CAT-03": "finetune_cltd",
                     "CAT-05": "finetune_sampling", "CAT-06": "finetune_loss"}
        for experiment in selected:
            if experiment == "CAT-04":
                raise ValueError("CAT-04 is blocked by the current protocol for Vietnam V02 originals.")
            variant = {**config, **yaml.safe_load(
                (config_dir / (overrides[experiment] + ".yaml")).read_text(encoding="utf-8")
            )}
            model = initialized_model()
            output = root / "checkpoints/catnet" / experiment
            resume = Path(resume_root) / "checkpoints/catnet" / experiment / "last.pth" if resume_root else None
            if resume and not resume.is_file():
                resume = None
            if not resume and trials:
                previous = trials[-1]
                epoch_duration = previous["train_time_sec"] / previous["epoch_count"]
                if perf_counter() + max(240, 1.5 * epoch_duration) >= deadline:
                    break
            trial = train_experiment(model, train, val, variant, output, provenance, resume,
                                     settings.get("epoch_budget"), deadline)
            trials.append({"experiment": experiment, **trial})
            write_json(output / "trial.json", trial)
            write_json(output / "model_config.json", {**official, **variant, **provenance})
            write_json(status_path, {"status": "partial", "stage": stage, "trials": trials})
            del model
            torch.cuda.empty_cache()
        stage = "package"
        from .evaluation import package_training
        package_training(root, source_tree, dataset_root, paths, weights, provenance, settings)
    except Exception as exc:
        write_json(status_path, {"status": "blocked", "stage": stage, "error": str(exc),
                                 "type": type(exc).__name__})
        import traceback
        traceback.print_exc()
        print(f"Run blocked at {stage}. See {status_path} for the recorded failure.", flush=True)
