"""Steps 6-8: Shared evaluation suite for pixel metrics, JPEG robustness, and qualitative grids."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..models.base import ForgeryModelAdapter, validate_probability_map
from .dataset_audit import sha256_file
from .metrics import (
    DEFAULT_MASK_THRESHOLD,
    DEFAULT_PIXEL_THRESHOLD,
    TAMPER_CATEGORIES,
    PixelConfusion,
    binarize_mask,
    binarize_prob,
    compute_pixel_confusion,
    compute_robustness_delta,
)


def _load_adapter_from_spec(spec: str) -> ForgeryModelAdapter:
    """Load adapter class from 'module.path:ClassName'."""
    if ":" not in spec:
        raise ValueError(f"Adapter spec must be 'module.path:ClassName', got '{spec}'")
    mod_name, cls_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    instance = cls()
    if not isinstance(instance, ForgeryModelAdapter):
        raise TypeError(f"{spec} must inherit from ForgeryModelAdapter")
    return instance


def _build_overlay(tampered_rgb: np.ndarray, pred_binary: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay predicted tampered regions in red on top of the tampered RGB image."""
    overlay = tampered_rgb.astype(np.float32).copy()
    mask_bool = pred_binary.astype(bool)
    red = np.array([255.0, 40.0, 40.0], dtype=np.float32)
    overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * red
    return np.clip(overlay, 0, 255).astype(np.uint8)


def _save_5col_grid(
    records: List[dict],
    title: str,
    save_path: Path,
    dpi: int = 200,
) -> None:
    if not records:
        return
    n = len(records)
    fig, axes = plt.subplots(n, 5, figsize=(20, 4 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ("Original", "Tampered", "GT Mask", "Pred Mask", "Overlay")
    for r_idx, rec in enumerate(records):
        orig_bgr = cv2.imread(str(rec["original_abs_path"]), cv2.IMREAD_COLOR)
        tamp_bgr = cv2.imread(str(rec["tampered_abs_path"]), cv2.IMREAD_COLOR)
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
        tamp_rgb = cv2.cvtColor(tamp_bgr, cv2.COLOR_BGR2RGB)
        gt = rec["gt_binary"] * 255
        pred = rec["pred_binary"] * 255
        overlay = _build_overlay(tamp_rgb, rec["pred_binary"])

        panels = (orig_rgb, tamp_rgb, gt, pred, overlay)
        cmaps = (None, None, "gray", "gray", None)
        for c_idx, (img, cmap) in enumerate(zip(panels, cmaps)):
            ax = axes[r_idx, c_idx]
            ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
            ax.set_xticks([])  # not axis("off"): that hides the row label and the panel frame
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=12, fontweight="bold")
        axes[r_idx, 0].set_ylabel(
            f"{rec['tamper_type']}\n{rec['sample_key'].split('/')[-1]}\nIoU={rec['iou']:.3f}",
            fontsize=9,
        )

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_iou_distribution(df_samples: pd.DataFrame, save_path: Path, dpi: int = 200) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for t_type in TAMPER_CATEGORIES:
        sub = df_samples[df_samples["tamper_type"] == t_type]["iou"]
        if len(sub) > 0:
            ax.hist(sub, bins=25, range=(0.0, 1.0), alpha=0.5, label=f"{t_type} (n={len(sub)})")
    ax.set_title("Per-sample IoU Distribution on Test Set", fontweight="bold")
    ax.set_xlabel("IoU")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def _plot_robustness_curve(df_rob: pd.DataFrame, save_path: Path, dpi: int = 200) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(df_rob))
    ax.plot(x, df_rob["F1-score"], marker="o", linewidth=2, label="F1-score")
    ax.plot(x, df_rob["IoU"], marker="s", linewidth=2, label="IoU")
    for idx, val in enumerate(df_rob["F1-score"]):
        ax.text(idx, float(val) + 0.02, f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df_rob["JPEG_Quality"])
    ax.set_ylim(0.0, 1.05)
    ax.set_title("JPEG Compression Robustness", fontweight="bold")
    ax.set_xlabel("JPEG Quality")
    ax.set_ylabel("Score")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=dpi)
    plt.close(fig)


def _evaluate_manifest_rows(
    adapter: ForgeryModelAdapter,
    df_test: pd.DataFrame,
    image_paths: Sequence[Path],
    data_dir: Path,
    pixel_threshold: float = DEFAULT_PIXEL_THRESHOLD,
    mask_threshold: int = DEFAULT_MASK_THRESHOLD,
    keep_preds_for_keys: Optional[set] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, dict]]:
    """Run adapter over tampered images and return (summary_df, per_sample_df, cached_preds)."""
    stats: Dict[str, PixelConfusion] = {"All": PixelConfusion()}
    for cat in TAMPER_CATEGORIES:
        stats[cat] = PixelConfusion()

    per_sample_rows: List[dict] = []
    cached: Dict[str, dict] = {}
    keep_keys = keep_preds_for_keys or set()

    for (_, row), img_path in zip(df_test.iterrows(), image_paths):
        mask_abs = data_dir / row["mask_path"]
        mask_gray = cv2.imread(str(mask_abs), cv2.IMREAD_GRAYSCALE)
        if mask_gray is None:
            raise FileNotFoundError(f"Cannot read mask: {mask_abs}")
        gt_bin = binarize_mask(mask_gray, threshold=mask_threshold)

        img_bytes = img_path.read_bytes()
        prob_map = validate_probability_map(
            adapter.predict_proba(img_bytes),
            expected_shape=gt_bin.shape,
        )
        pred_bin = binarize_prob(prob_map, threshold=pixel_threshold)
        conf = compute_pixel_confusion(gt_bin, pred_bin)

        t_type = str(row["tamper_type"])
        stats["All"].update(conf)
        if t_type not in stats:
            stats[t_type] = PixelConfusion()
        stats[t_type].update(conf)

        sample_key = str(row["sample_key"])
        per_sample_rows.append(
            {
                "sample_key": sample_key,
                "source_document_id": row["source_document_id"],
                "tamper_type": t_type,
                "tp": conf.tp,
                "fp": conf.fp,
                "fn": conf.fn,
                "tn": conf.tn,
                "iou": conf.iou,
                "precision": conf.precision,
                "recall": conf.recall,
                "f1": conf.f1,
                "gt_area_pct": conf.gt_area_pct,
                "pred_area_pct": conf.pred_area_pct,
            }
        )

        if sample_key in keep_keys:
            cached[sample_key] = {
                "prob_map": prob_map,
                "pred_binary": pred_bin,
                "gt_binary": gt_bin,
                "original_abs_path": data_dir / row["original_path"],
                "tampered_abs_path": img_path,
                "tamper_type": t_type,
                "sample_key": sample_key,
                "iou": conf.iou,
                "precision": conf.precision,
                "recall": conf.recall,
                "gt_area_pct": conf.gt_area_pct,
                "pred_area_pct": conf.pred_area_pct,
            }

    summary_rows = [{"Category": "All", **stats["All"].to_metrics_dict()}]
    for cat in TAMPER_CATEGORIES:
        summary_rows.append({"Category": cat, **stats[cat].to_metrics_dict()})

    return pd.DataFrame(summary_rows), pd.DataFrame(per_sample_rows), cached


def run_evaluation_suite(
    adapter: ForgeryModelAdapter,
    manifest_csv: Path,
    data_dir: Path,
    out_dir: Path,
    mode: str = "finetuned",
    pixel_threshold: float = DEFAULT_PIXEL_THRESHOLD,
    representative_csv: Optional[Path] = None,
    robustness_dir: Optional[Path] = None,
    save_robustness_samples: bool = False,
) -> Dict[str, Path]:
    """Execute Steps 6, 7 (optional), and 8 and write protocol-compliant CSVs/PNGs."""
    manifest_csv = Path(manifest_csv)
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    metrics_dir = out_dir / "metrics"
    figures_dir = out_dir / "figures"
    preds_dir = out_dir / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_manifest = pd.read_csv(manifest_csv)
    df_test = (
        df_manifest[df_manifest["split"] == "test"]
        .sort_values("sample_key")
        .reset_index(drop=True)
    )
    if df_test.empty:
        raise ValueError(f"No test rows found in {manifest_csv}")

    rep_keys: set = set()
    if representative_csv is not None and Path(representative_csv).exists():
        df_rep = pd.read_csv(representative_csv)
        rep_keys = set(df_rep["sample_key"].astype(str).tolist())

    # Step 6: Primary pixel-level evaluation on original dataset tampered images
    orig_paths = [data_dir / p for p in df_test["tampered_path"]]
    df_summary, df_per_sample, rep_cache = _evaluate_manifest_rows(
        adapter=adapter,
        df_test=df_test,
        image_paths=orig_paths,
        data_dir=data_dir,
        pixel_threshold=pixel_threshold,
        keep_preds_for_keys=rep_keys,
    )

    outputs: Dict[str, Path] = {}
    metrics_name = (
        "exp1_zeroshot_metrics.csv" if mode == "zeroshot" else "exp2_finetuned_metrics.csv"
    )
    per_sample_name = (
        "zeroshot_per_sample_iou.csv" if mode == "zeroshot" else "test_per_sample_iou.csv"
    )

    p_summary = metrics_dir / metrics_name
    p_per_sample = metrics_dir / per_sample_name
    df_summary.to_csv(p_summary, index=False)
    df_per_sample.to_csv(p_per_sample, index=False)
    outputs["metrics"] = p_summary
    outputs["per_sample"] = p_per_sample

    if mode != "zeroshot":
        p_iou_fig = figures_dir / "iou_distribution.png"
        _plot_iou_distribution(df_per_sample, p_iou_fig)
        outputs["iou_distribution"] = p_iou_fig

    # Step 7: JPEG Robustness (optional if robustness_dir provided)
    if robustness_dir is not None:
        robustness_dir = Path(robustness_dir)
        rob_manifest_path = robustness_dir / "jpeg_robustness_manifest.csv"
        if not rob_manifest_path.exists():
            raise FileNotFoundError(f"Missing {rob_manifest_path}")
        df_rob_man = pd.read_csv(rob_manifest_path)

        orig_all = df_summary[df_summary["Category"] == "All"].iloc[0]
        f1_orig = float(orig_all["F1-score"])
        rob_rows = [
            {
                "JPEG_Quality": "Original",
                "IoU": float(orig_all["IoU"]),
                "Precision": float(orig_all["Precision"]),
                "Recall": float(orig_all["Recall"]),
                "F1-score": f1_orig,
            }
        ]
        delta_rows = []
        robustness_samples = []
        if save_robustness_samples:
            robustness_samples.append(df_per_sample.assign(JPEG_Quality="Original"))

        for qf in sorted(df_rob_man["qf"].unique(), reverse=True):
            sub_man = df_rob_man[df_rob_man["qf"] == qf].set_index("sample_key")
            qf_paths = [robustness_dir / sub_man.loc[k, "path"] for k in df_test["sample_key"]]
            df_q_sum, df_q_samples, _ = _evaluate_manifest_rows(
                adapter=adapter,
                df_test=df_test,
                image_paths=qf_paths,
                data_dir=data_dir,
                pixel_threshold=pixel_threshold,
            )
            q_all = df_q_sum[df_q_sum["Category"] == "All"].iloc[0]
            f1_q = float(q_all["F1-score"])
            label = f"QF={int(qf)}"
            if save_robustness_samples:
                robustness_samples.append(df_q_samples.assign(JPEG_Quality=label))
            rob_rows.append(
                {
                    "JPEG_Quality": label,
                    "IoU": float(q_all["IoU"]),
                    "Precision": float(q_all["Precision"]),
                    "Recall": float(q_all["Recall"]),
                    "F1-score": f1_q,
                }
            )
            delta = compute_robustness_delta(f1_orig, f1_q)
            delta_rows.append(
                {
                    "JPEG_Quality": label,
                    "F1_drop": delta["F1_drop"],
                    "F1_retention": delta["F1_retention"] if delta["F1_retention"] is not None else "N/A",
                }
            )

        df_rob = pd.DataFrame(rob_rows)
        df_delta = pd.DataFrame(delta_rows)
        p_rob = metrics_dir / "robustness_jpeg.csv"
        p_delta = metrics_dir / "robustness_delta.csv"
        p_rob_fig = figures_dir / "robustness_curve.png"
        df_rob.to_csv(p_rob, index=False)
        df_delta.to_csv(p_delta, index=False)
        if save_robustness_samples:
            per_condition = metrics_dir / "robustness_per_sample.csv"
            pd.concat(robustness_samples, ignore_index=True).to_csv(per_condition, index=False)
            outputs["robustness_per_sample"] = per_condition
        _plot_robustness_curve(df_rob, p_rob_fig)
        outputs["robustness_jpeg"] = p_rob
        outputs["robustness_delta"] = p_delta
        outputs["robustness_curve"] = p_rob_fig

    # Step 8: Qualitative & failure analysis + representative predictions (finetuned mode)
    if mode != "zeroshot":
        qual_rows: List[dict] = []
        good_records: List[dict] = []
        fail_records: List[dict] = []
        rep_records: List[dict] = []

        test_by_key = df_test.set_index("sample_key")

        def _get_or_infer(sample_key: str) -> dict:
            if sample_key in rep_cache:
                return rep_cache[sample_key]
            r = test_by_key.loc[sample_key]
            img_abs = data_dir / r["tampered_path"]
            mask_abs = data_dir / r["mask_path"]
            gt_bin = binarize_mask(cv2.imread(str(mask_abs), cv2.IMREAD_GRAYSCALE))
            prob = validate_probability_map(
                adapter.predict_proba(img_abs.read_bytes()), expected_shape=gt_bin.shape
            )
            pred_bin = binarize_prob(prob, threshold=pixel_threshold)
            conf = compute_pixel_confusion(gt_bin, pred_bin)
            return {
                "prob_map": prob,
                "pred_binary": pred_bin,
                "gt_binary": gt_bin,
                "original_abs_path": data_dir / r["original_path"],
                "tampered_abs_path": img_abs,
                "tamper_type": str(r["tamper_type"]),
                "sample_key": sample_key,
                "iou": conf.iou,
                "precision": conf.precision,
                "recall": conf.recall,
                "gt_area_pct": conf.gt_area_pct,
                "pred_area_pct": conf.pred_area_pct,
            }

        for t_type in TAMPER_CATEGORIES:
            sub = df_per_sample[df_per_sample["tamper_type"] == t_type]
            if sub.empty:
                continue
            best_key = str(sub.sort_values("iou", ascending=False).iloc[0]["sample_key"])
            worst_key = str(sub.sort_values("iou", ascending=True).iloc[0]["sample_key"])

            for group, key, target_list in (
                ("good", best_key, good_records),
                ("failure", worst_key, fail_records),
            ):
                rec = _get_or_infer(key)
                target_list.append(rec)
                qual_rows.append(
                    {
                        "sample_key": key,
                        "tamper_type": t_type,
                        "case_group": group,
                        "IoU": rec["iou"],
                        "Precision": rec["precision"],
                        "Recall": rec["recall"],
                        "gt_area_pct": rec["gt_area_pct"],
                        "pred_area_pct": rec["pred_area_pct"],
                        "Error type": "",
                        "Observation": "",
                    }
                )

        # Save representative predictions (.png + .npy) and manifest
        pred_manifest_rows: List[dict] = []
        if rep_keys:
            preds_dir.mkdir(parents=True, exist_ok=True)
            for key in sorted(rep_keys):
                if key not in test_by_key.index:
                    continue
                rec = _get_or_infer(key)
                rep_records.append(rec)
                safe_name = key.replace("/", "__")
                mask_png = preds_dir / f"{safe_name}_mask.png"
                prob_npy = preds_dir / f"{safe_name}_prob.npy"
                cv2.imwrite(str(mask_png), (rec["pred_binary"] * 255).astype(np.uint8))
                np.save(prob_npy, rec["prob_map"].astype(np.float32))
                pred_manifest_rows.append(
                    {
                        "sample_key": key,
                        "tamper_type": rec["tamper_type"],
                        "mask_png": mask_png.name,
                        "prob_npy": prob_npy.name,
                        "mask_sha256": sha256_file(mask_png),
                        "prob_sha256": sha256_file(prob_npy),
                    }
                )
                qual_rows.append(
                    {
                        "sample_key": key,
                        "tamper_type": rec["tamper_type"],
                        "case_group": "representative",
                        "IoU": rec["iou"],
                        "Precision": rec["precision"],
                        "Recall": rec["recall"],
                        "gt_area_pct": rec["gt_area_pct"],
                        "pred_area_pct": rec["pred_area_pct"],
                        "Error type": "",
                        "Observation": "",
                    }
                )
            p_pred_man = preds_dir / "prediction_manifest.csv"
            pd.DataFrame(pred_manifest_rows).to_csv(p_pred_man, index=False)
            outputs["prediction_manifest"] = p_pred_man

        p_qual = metrics_dir / "qualitative_cases.csv"
        pd.DataFrame(qual_rows).to_csv(p_qual, index=False)
        outputs["qualitative_cases"] = p_qual

        _save_5col_grid(good_records, "Qualitative Good Cases", figures_dir / "qualitative_good_cases.png")
        _save_5col_grid(fail_records, "Qualitative Failure Cases", figures_dir / "qualitative_failure_cases.png")
        if rep_records:
            _save_5col_grid(
                rep_records,
                "Qualitative Representative Cases",
                figures_dir / "qualitative_representative_cases.png",
            )

    return outputs


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Steps 6-8: Shared model evaluation suite.")
    parser.add_argument("--adapter", required=True, help="Adapter class path 'module.path:ClassName'.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model checkpoint.")
    parser.add_argument("--device", default="cpu", help="Torch device (e.g., cuda, cpu).")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to vietnam_v02_manifest.csv.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root of Vietnam V02 dataset.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Run output directory.")
    parser.add_argument("--mode", choices=("finetuned", "zeroshot"), default="finetuned")
    parser.add_argument("--threshold", type=float, default=DEFAULT_PIXEL_THRESHOLD)
    parser.add_argument("--representative-ids", type=Path, default=None)
    parser.add_argument("--robustness-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    adapter = _load_adapter_from_spec(args.adapter)
    adapter.load(args.checkpoint, device=args.device)
    outputs = run_evaluation_suite(
        adapter=adapter,
        manifest_csv=args.manifest,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        mode=args.mode,
        pixel_threshold=args.threshold,
        representative_csv=args.representative_ids,
        robustness_dir=args.robustness_dir,
    )
    for k, p in outputs.items():
        print(f"[OK] {k}: {p}")


if __name__ == "__main__":
    main()
