"""Full-model fine-tuning, optimizer-step CLTD and validation selection."""

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .checkpoint import config_hash, read_checkpoint, restore_rng, rng_state, save_checkpoint
from .cltd import draw_quality, quality_floor
from .dataset import decode_sample
from .losses import segmentation_loss
from .model import segmentation_logits
from .preprocessing import model_inputs
from ...eval.metrics import PixelConfusion


def _decode_job(job):
    dataset, index, quality = job
    if isinstance(dataset, torch.utils.data.Subset) and hasattr(dataset.dataset, "decode"):
        return dataset.dataset.decode(dataset.indices[index], quality)
    if hasattr(dataset, "decode"):
        return dataset.decode(index, quality)
    return decode_sample(dataset[index], quality)


def _batches(pool, dataset, indices, qualities, physical_batch, device):
    window = physical_batch * max(1, min(8, len(indices) // physical_batch))
    starts = list(range(0, len(indices), window))
    if not starts:
        return

    def submit(start):
        return [
            pool.submit(_decode_job, (dataset, i, q))
            for i, q in zip(indices[start:start + window], qualities[start:start + window], strict=True)
        ]

    pending = submit(starts[0])
    for pos, start in enumerate(starts):
        decoded = [future.result() for future in pending]
        pending = submit(starts[pos + 1]) if pos + 1 < len(starts) else None
        for offset in range(0, len(decoded), physical_batch):
            batch = decoded[offset:offset + physical_batch]
            tensors = [torch.from_numpy(np.stack(column)) for column in zip(*batch)]
            if device.type == "cuda":
                yield tuple(t.pin_memory().to(device, non_blocking=True) for t in tensors)
            else:
                yield tuple(t.to(device) for t in tensors)


def _forward(model, batch, amp, objective):
    rgb, bins, qtable, mask = batch
    with torch.autocast("cuda", enabled=amp):
        logits = segmentation_logits(model, model_inputs(rgb, bins), qtable)
    return segmentation_loss(logits, mask, objective), logits, mask


@torch.inference_mode()
def validate(model, val, pool, config, device):
    model.eval()
    loss_sum = 0.0
    totals = torch.zeros(4, dtype=torch.long, device=device)
    for batch in _batches(pool, val, list(range(len(val))), [None] * len(val),
                          config["physical_batch"], device):
        loss, logits, mask = _forward(model, batch, False, config["loss"])
        prediction = logits.softmax(1)[:, 1] > 0.5
        target = mask.bool()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite validation logits.")
        counts = torch.stack((
            (prediction & target).sum(), (prediction & ~target).sum(),
            (~prediction & target).sum(), (~prediction & ~target).sum(),
        ))
        totals += counts
        loss_sum += loss.item() * len(mask)
    metrics = PixelConfusion(*totals.cpu().tolist()).to_metrics_dict()
    return {
        "val_loss": loss_sum / len(val), "val_iou": metrics["IoU"],
        "val_precision": metrics["Precision"], "val_recall": metrics["Recall"],
        "val_f1": metrics["F1-score"],
    }


def sample_indices(train, config, epoch):
    generator = torch.Generator().manual_seed(config["seed"] + epoch)
    if config["sampler"] == "natural":
        return torch.randperm(len(train), generator=generator).tolist()
    categories = pd.Series([row.tamper_type for row in train.rows])
    frequencies = categories.value_counts()
    power = {"weighted": 1.0, "moderated": 0.5}[config["sampler"]]
    weights = categories.map(frequencies).pow(-power).tolist()
    sampler = torch.utils.data.WeightedRandomSampler(
        weights, len(weights), replacement=True, generator=generator
    )
    return list(sampler)


def _epoch_train(model, train, indices, pool, config, device, optimizer, scaler, scheduler,
                 step, ramp, epoch, update_callback=None, step_diagnostics=None):
    model.train()
    if config["freeze_bn_statistics"]:
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
    rng = random.Random(config["seed"] + epoch * 1009)
    effective_batch = config["effective_batch"]
    loss_sum, draws = 0.0, []
    for start in range(0, len(indices), effective_batch):
        group = indices[start:start + effective_batch]
        qualities = [draw_quality(config["jpeg_policy"], random.Random(rng.getrandbits(64)), step, ramp,
                                  config["jpeg_probability"]) for _ in group]
        draws.extend({"epoch": epoch, "optimizer_step": step, "q_min": quality_floor(step, ramp),
                      "qf": q} for q in qualities)
        optimizer.zero_grad(set_to_none=True)
        group_loss = 0.0
        max_abs_logit = 0.0
        predicted_tampered = target_tampered = pixels = 0
        for batch in _batches(pool, train, group, qualities, config["physical_batch"], device):
            loss, logits, mask = _forward(model, batch, config["amp"], config["loss"])
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at update {step}")
            scaler.scale(loss * len(mask) / len(group)).backward()
            group_loss += loss.item() * len(mask)
            if step_diagnostics is not None:
                logits = logits.detach()
                max_abs_logit = max(max_abs_logit, logits.abs().max().item())
                predicted_tampered += (logits.softmax(1)[:, 1] > 0.5).sum().item()
                target_tampered += mask.sum().item()
                pixels += mask.numel()
        loss_sum += group_loss
        scale = scaler.get_scale()
        learning_rate = optimizer.param_groups[0]["lr"]
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=not config["amp"] and step_diagnostics is None
        )
        if step_diagnostics is not None:
            step_diagnostics({
                "epoch": epoch,
                "optimizer_step": step + 1,
                "learning_rate": learning_rate,
                "loss": group_loss / len(group),
                "gradient_norm_before_clipping": grad_norm.item(),
                "max_abs_logit": max_abs_logit,
                "predicted_tampered_pct": 100 * predicted_tampered / pixels,
                "target_tampered_pct": 100 * target_tampered / pixels,
            })
            if not config["amp"] and not torch.isfinite(grad_norm):
                raise ValueError(f"Non-finite training gradient at update {step + 1}")
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            scheduler.step()
            step += 1
            if update_callback is not None:
                update_callback(step)
    return loss_sum / len(indices), step, draws


def train_experiment(model, train, val, config, output, provenance, resume=None, epoch_budget=None,
                     deadline=None):
    """Commit end-of-epoch state; epoch_budget allows bounded Kaggle sessions."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model.to(device)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])
    steps_per_epoch = math.ceil(len(train) / config["effective_batch"])
    total_steps = config["epochs"] * steps_per_epoch
    warmup = max(1, int(total_steps * config["warmup_fraction"]))
    ramp = max(1, min(int(total_steps * config["ramp_fraction"]),
                      (config["patience"] - 1) * steps_per_epoch))

    def learning_rate_factor(update):
        if update < warmup:
            return (update + 1) / warmup
        fraction = min(1, (update - warmup) / max(1, total_steps - warmup))
        floor = config["min_lr"] / config["lr"]
        return floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    signature = config_hash({"config": config, "provenance": provenance})
    matched_update = config["patience"] * steps_per_epoch
    matched_path = output / "matched.pth"

    def capture_matched(update):
        if update == matched_update:
            save_checkpoint(matched_path, {
                "state_dict": model.state_dict(), "optimizer_update": update,
                "config": config, "provenance": provenance, "signature": signature,
            })

    history, quality_history, step, best, epoch0 = [], [], 0, None, 0
    if resume:
        checkpoint = read_checkpoint(resume)
        if checkpoint["signature"] != signature:
            raise ValueError("Resume checkpoint does not match the experiment configuration and assets.")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_rng(checkpoint["rng"])
        history, quality_history, step, best, epoch0 = (
            checkpoint[k] for k in ("history", "quality_history", "step", "best", "epoch")
        )
        from shutil import copy2
        if best["epoch"] == epoch0:
            save_checkpoint(output / "best.pth", {
                "state_dict": checkpoint["state_dict"], "best": best, "config": config,
                "provenance": provenance, "signature": signature,
            })
        elif not (output / "best.pth").exists():
            copy2(Path(resume).with_name("best.pth"), output / "best.pth")
        if step >= matched_update and not matched_path.exists():
            copy2(Path(resume).with_name("matched.pth"), matched_path)
        del checkpoint
    max_epoch = min(config["epochs"], epoch0 + epoch_budget) if epoch_budget else config["epochs"]
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        for epoch in range(epoch0 + 1, max_epoch + 1):
            if best and epoch - 1 - best["epoch"] >= config["patience"]:
                break
            if deadline and history:
                expected_duration = max(row["epoch_duration_sec"] for row in history[-3:])
                if perf_counter() + max(180, 1.3 * expected_duration) >= deadline:
                    print("Saving run before the Kaggle session deadline.", flush=True)
                    break
            started = perf_counter()
            indices = sample_indices(train, config, epoch)
            train_loss, step, draws = _epoch_train(
                model, train, indices, pool, config, device, optimizer, scaler, scheduler, step, ramp,
                epoch, capture_matched,
            )
            quality_history.extend(draws)
            metrics = validate(model, val, pool, config, device)
            row = {"epoch": epoch, "train_loss": train_loss, **metrics,
                   "learning_rate": optimizer.param_groups[0]["lr"],
                   "epoch_duration_sec": perf_counter() - started}
            history.append(row)
            scored = (metrics["val_f1"], metrics["val_precision"])
            improved = best is None or scored > (best["val_f1"], best["val_precision"])
            if improved:
                best = {"epoch": epoch, "step": step, **metrics}
            state = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                     "epoch": epoch, "step": step, "rng": rng_state(), "signature": signature,
                     "best": best, "history": history, "quality_history": quality_history,
                     "config": config, "provenance": provenance}
            save_checkpoint(output / "last.pth", state)
            if improved:
                save_checkpoint(output / "best.pth", {
                    "state_dict": model.state_dict(), "best": best,
                    "config": config, "provenance": provenance, "signature": signature,
                })
            coverage = pd.Series([train.rows[i].tamper_type for i in indices]).value_counts().to_dict()
            print({**row, "optimizer_updates": step, "draws": coverage, "unique_samples": len(set(indices))},
                  flush=True)
    if best is None:
        raise RuntimeError("Training finished before a validation checkpoint was produced.")
    if resume and not (output / "last.pth").exists():
        copy2(resume, output / "last.pth")
    pd.DataFrame(history).to_csv(output / "train_history.csv", index=False)
    if config["jpeg_policy"] == "cltd":
        pd.DataFrame(quality_history).to_csv(output / "cltd_history.csv", index=False)
    return {
        "run_id": f"{config['experiment'].lower()}-{signature[:12]}",
        "best": best, "epoch_count": history[-1]["epoch"],
        "finished": history[-1]["epoch"] >= config["epochs"]
                    or history[-1]["epoch"] - best["epoch"] >= config["patience"],
        "train_time_sec": sum(row["epoch_duration_sec"] for row in history),
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
        "matched_optimizer_updates": matched_update if matched_path.exists() else None,
    }
