"""Validation-only CAT-Net gates before full-budget experiments."""

from concurrent.futures import ThreadPoolExecutor
import gc
import math
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch.optim.lr_scheduler import LambdaLR

from .bootstrap import write_json
from .trainer import _epoch_train, sample_indices, validate


def _overfit_attempt(model_factory, small, variant, epochs, warmup_steps, history, diagnostics):
    torch.manual_seed(variant["seed"])
    device = torch.device("cuda:0")
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=variant["lr"],
                                  weight_decay=variant["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    scheduler = LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / max(1, warmup_steps)))
    indices = list(range(len(small)))
    with ThreadPoolExecutor(max_workers=variant["workers"]) as pool:
        start = validate(model, small, pool, variant, device)
        history.append({"epoch": 0, "optimizer_steps": 0, **start})
        min_f1 = min(0.90, start["val_f1"] + 0.12)
        max_loss = 0.8 * start["val_loss"]
        step = 0
        for epoch in range(1, epochs + 1):
            loss, step, _ = _epoch_train(model, small, indices, pool, variant, device,
                                         optimizer, scaler, scheduler, step, 1, epoch,
                                         step_diagnostics=diagnostics.append)
            scored = validate(model, small, pool, variant, device)
            history.append({"epoch": epoch, "optimizer_steps": step, "train_loss": loss, **scored})
            print({"overfit_lr": variant["lr"], "warmup_steps": warmup_steps, **history[-1]}, flush=True)
            if scored["val_f1"] >= min_f1 and scored["val_loss"] <= max_loss:
                return True
    return False


def _overfit(model_factory, train, config, output):
    small = torch.utils.data.Subset(train, torch.randperm(
        len(train), generator=torch.Generator().manual_seed(config["seed"])
    )[:24].tolist())
    base_lr = min(config["lr"], 1e-4)
    reduced_lr = base_lr / 10
    candidates = [
        ("fp32-reference-lr", base_lr, 12, 0),
        ("fp32-reduced-lr", reduced_lr, 12, 0),
        ("fp32-reduced-lr-warmup", reduced_lr, 24, 3),
    ]
    histories, step_rows, attempts = [], [], []
    for name, lr, epochs, warmup_steps in candidates:
        variant = {**config, "jpeg_probability": 0, "lr": lr, "amp": False}
        metadata = {"attempt": name, "learning_rate": lr, "amp": False,
                    "epoch_budget": epochs, "warmup_steps": warmup_steps}
        print({"overfit_start": name, **metadata}, flush=True)
        history, diagnostics = [], []
        passed, error = False, ""
        try:
            passed = _overfit_attempt(model_factory, small, variant, epochs, warmup_steps,
                                      history, diagnostics)
        except ValueError as exc:
            error = str(exc)
        histories.extend({**metadata, **row} for row in history)
        step_rows.extend({"attempt": name, **row} for row in diagnostics)
        attempts.append({**metadata, "status": "passed" if passed else "failed",
                         "epochs_completed": max(0, len(history) - 1), "error": error})
        if histories:
            pd.DataFrame(histories).to_csv(output / "overfit_history.csv", index=False)
        pd.DataFrame(attempts).to_csv(output / "overfit_attempts.csv", index=False)
        if step_rows:
            pd.DataFrame(step_rows).to_csv(output / "overfit_optimizer_steps.csv", index=False)
        gc.collect()
        torch.cuda.empty_cache()
        if passed:
            return {"lr": lr, "amp": False, "overfit_attempt": name}
    raise RuntimeError("Overfit gate failed for all FP32 candidates. See overfit_attempts.csv and overfit_history.csv.")


def _run_pilot_candidates(model_factory, train, val, candidates, output, trials):
    device = torch.device("cuda:0")
    completed = []
    for name, variant in candidates:
        started = perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model = model_factory().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=variant["lr"],
                                      weight_decay=variant["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=variant["amp"])
        steps_per_epoch = math.ceil(len(train) / variant["effective_batch"])
        warmup = max(1, len(train) // variant["effective_batch"] // 5)
        scheduler = LambdaLR(optimizer, lambda step: min(1, (step + 1) / warmup))
        step, trial = 0, {"name": name, "learning_rate": variant["lr"],
                          "amp": variant["amp"], "history": [],
                          "expected_updates": 3 * steps_per_epoch,
                          "optimizer_updates": 0, "skipped_updates": 0}
        try:
            with ThreadPoolExecutor(max_workers=variant["workers"]) as pool:
                for epoch in range(1, 4):
                    prev_step = step
                    indices = sample_indices(train, variant, epoch)
                    loss, step, _ = _epoch_train(model, train, indices, pool, variant, device,
                                                 optimizer, scaler, scheduler, step, 1, epoch)
                    epoch_updates = step - prev_step
                    if variant["amp"] and epoch_updates < max(1, int(0.8 * steps_per_epoch)):
                        raise ValueError(
                            f"AMP unstable in pilot epoch {epoch}: "
                            f"{epoch_updates}/{steps_per_epoch} optimizer updates completed."
                        )
                    metrics = validate(model, val, pool, variant, device)
                    trial["history"].append({
                        "epoch": epoch, "train_loss": loss, **metrics,
                        "optimizer_updates": step,
                    })
                    print({"pilot": name, **trial["history"][-1]}, flush=True)
            trial["optimizer_updates"] = step
            trial["skipped_updates"] = max(0, trial["expected_updates"] - step)
            if variant["amp"] and max(row["val_f1"] for row in trial["history"]) <= 0.05:
                raise ValueError("AMP pilot produced collapsed validation F1 (<= 0.05).")
            trial["status"] = "completed"
            completed.append(trial)
        except (torch.OutOfMemoryError, ValueError) as exc:
            trial["optimizer_updates"] = step
            trial["skipped_updates"] = max(0, trial["expected_updates"] - step)
            trial.update({"status": "failed", "error": str(exc)})
        peak_vram = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
        trial.update({"duration_sec": perf_counter() - started, "peak_vram_mb": peak_vram})
        trials.append(trial)
        write_json(output / "pilot_trials.json", trials)
        del model, optimizer, scheduler, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return completed


def run_gates(model_factory, train, val, config, output):
    """Use the full validation split and the same train draws for pilot candidates."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    gate = _overfit(model_factory, train, config, output)
    trials = []
    use_amp = bool(config.get("amp", False))
    pilot_base = {**config, "lr": gate["lr"], "amp": use_amp}
    suffix = "-amp" if use_amp else ""
    candidates = [
        (f"adamw-gate-lr{suffix}", pilot_base),
        (f"adamw-half-gate-lr{suffix}", {**pilot_base, "lr": pilot_base["lr"] / 2}),
    ]
    valid = _run_pilot_candidates(model_factory, train, val, candidates, output, trials)
    if not valid and use_amp:
        print({"pilot_fallback": "fp32", "reason": "All AMP pilot candidates failed or were unstable."},
              flush=True)
        fp32_base = {**config, "lr": gate["lr"], "amp": False}
        fp32_candidates = [
            ("adamw-gate-lr", fp32_base),
            ("adamw-half-gate-lr", {**fp32_base, "lr": fp32_base["lr"] / 2}),
        ]
        valid = _run_pilot_candidates(model_factory, train, val, fp32_candidates, output, trials)
    if not valid:
        raise RuntimeError("No pilot candidate completed. See pilot_trials.json.")
    best = max(valid, key=lambda t: max((row["val_f1"], row["val_precision"]) for row in t["history"]))
    selection = {**gate, "lr": best["learning_rate"], "amp": best["amp"], "trial": best["name"]}
    write_json(output / "pilot_selection.json", selection)
    return selection
