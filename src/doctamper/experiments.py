"""Verified experimental metrics loaded directly from official run artifacts.

Primary source for Vietnam Document Forgery V02:
- results/vietnam/dtd/run_01_dtd_cltd_weighted/
  (model_config.json, environment.json, thresholds.json, metrics/*.csv, figures/*.png)

Primary source for CVPR 2023 DocTamperV1 reproduction:
- notebooks/recreate_dtd.ipynb (Tables 3, 5, and 7 on DocTamperV1)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_RESULTS_DIR,
    OFFICIAL_DTD_MODEL_ID,
    OFFICIAL_DTD_RUN_DIR,
    OFFICIAL_DTD_RUN_ID,
    OFFICIAL_SWIN_UPER_MODEL_ID,
    OFFICIAL_SWIN_UPER_RUN_DIR,
    OFFICIAL_SWIN_UPER_RUN_ID,
)

_CATEGORY_LABELS = {
    "All": "Toàn bộ (815 ảnh)",
    "Generation": "Generation (275 ảnh)",
    "CopyMove": "Copy-Move (270 ảnh)",
    "Splicing": "Splicing (270 ảnh)",
}

_FIGURE_CATALOG: list[tuple[str, str, str, str]] = [
    (
        "qualitative_representative_cases.png",
        "Mẫu đại diện 3 nhóm giả mạo",
        "qualitative",
        "So sánh ảnh gốc, ảnh giả mạo, ground-truth, probability map và mặt nạ nhị phân trên các mẫu đại diện.",
    ),
    (
        "qualitative_good_cases.png",
        "Trường hợp định vị tốt",
        "qualitative",
        "Các mẫu tài liệu tiếng Việt đạt IoU cao nhất trên tập test.",
    ),
    (
        "qualitative_failure_cases.png",
        "Trường hợp lỗi / IoU thấp",
        "qualitative",
        "Các ca khó (chủ yếu Copy-Move vùng nhỏ hoặc đồng nhất lưới JPEG) để phân tích lỗi.",
    ),
    (
        "false_positive_cases.png",
        "Trường hợp báo động giả (ảnh sạch)",
        "qualitative",
        "Các ảnh gốc sạch bị gắn cờ nhầm trên 815 ảnh nguyên bản.",
    ),
    (
        "confusion_matrix.png",
        "Ma trận nhầm lẫn cấp ảnh",
        "evaluation",
        "Phân loại Clean vs Tampered trên 1.630 ảnh (815 sạch + 815 giả mạo) ở ngưỡng chuẩn chung và tối ưu Val.",
    ),
    (
        "roc_curve.png",
        "Đường cong ROC (AUROC = 0.8208)",
        "evaluation",
        "Khả năng phân biệt ảnh sạch và ảnh giả mạo ở cấp độ ảnh.",
    ),
    (
        "pr_curve.png",
        "Đường cong Precision-Recall",
        "evaluation",
        "Đánh đổi Precision–Recall cho phát hiện giả mạo trên tài liệu tiếng Việt.",
    ),
    (
        "finetune_comparison.png",
        "Zero-shot vs Fine-tuned theo nhóm",
        "evaluation",
        "Biểu đồ so sánh hiệu năng trước và sau fine-tuning trên Generation, Copy-Move và Splicing.",
    ),
    (
        "robustness_curve.png",
        "Độ bền vững tái nén JPEG",
        "evaluation",
        "Biến thiên IoU và F1 qua các mức nén Original → QF=90 → QF=80 → QF=75.",
    ),
    (
        "training_curves.png",
        "Đường cong huấn luyện 30 epoch",
        "evaluation",
        "Train Loss, Val Loss, Val IoU, Val F1 và lịch trình CLTD qua 30 epoch.",
    ),
    (
        "iou_distribution.png",
        "Phân bố IoU trên từng mẫu test",
        "evaluation",
        "Histogram và boxplot phân bố IoU trên 815 ảnh kiểm thử.",
    ),
]

_SWIN_UPER_FIGURE_CATALOG: list[tuple[str, str, str, str]] = [
    (
        "qualitative_representative_cases.png",
        "Mẫu đại diện 3 nhóm giả mạo (Swin-UPer)",
        "qualitative",
        "So sánh ảnh gốc, ảnh giả mạo, ground-truth, probability map và mặt nạ nhị phân của Swin-UPer.",
    ),
    (
        "qualitative_good_cases.png",
        "Trường hợp định vị tốt (Swin-UPer)",
        "qualitative",
        "Các mẫu tài liệu tiếng Việt đạt IoU cao nhất của Swin-UPer trên tập test (mạnh nhất ở Generation).",
    ),
    (
        "qualitative_failure_cases.png",
        "Trường hợp lỗi / IoU thấp (Swin-UPer)",
        "qualitative",
        "Các mẫu khó đối với mô hình thuần RGB Swin-UPer (chủ yếu Copy-Move / Splicing vùng nhỏ).",
    ),
    (
        "tuning_comparison.png",
        "So sánh 4 cấu hình Tuning Swin-UPer",
        "evaluation",
        "Đối chiếu 4 trial hyperparameter tuning (backbone, loss, learning rate, JPEG augmentation) trên tập val.",
    ),
    (
        "training_curves.png",
        "Đường cong huấn luyện 21 epoch (Swin-UPer)",
        "evaluation",
        "Diễn biến Train Loss, Val Loss, Val F1 (đạt đỉnh 0.7948 tại Epoch 14) và Val IoU.",
    ),
    (
        "finetune_comparison.png",
        "Hiệu năng theo 3 nhóm giả mạo (Swin-UPer)",
        "evaluation",
        "Phân tách F1 và IoU của Swin-UPer trên Generation (F1=0.8601), Copy-Move và Splicing.",
    ),
    (
        "robustness_curve.png",
        "Độ bền vững tái nén JPEG (Swin-UPer)",
        "evaluation",
        "Biến thiên hiệu năng Original → QF=90 → QF=80 → QF=75 (giữ lại 92.42% F1 ở QF=75).",
    ),
    (
        "iou_distribution.png",
        "Phân bố IoU trên từng mẫu test (Swin-UPer)",
        "evaluation",
        "Histogram và boxplot phân bố IoU trên 815 ảnh kiểm thử của Swin-UPer.",
    ),
]


def _parse_test_metrics_csv(path: Path) -> dict[str, dict[str, float]] | None:
    """Parse exp2_finetuned_metrics.csv / exp1_zeroshot_metrics.csv into normalized keys."""
    if not path.is_file():
        return None
    by_cat = {r["Category"].strip().lower(): r for r in _read_csv_rows(path)}
    mapping = {
        "all": "all",
        "generation": "generation",
        "copymove": "copymove",
        "splicing": "splicing",
    }
    parsed: dict[str, dict[str, float]] = {}
    for src_key, dst_key in mapping.items():
        row = by_cat.get(src_key)
        if not row:
            return None
        parsed[dst_key] = {
            "iou": _f(row["IoU"]),
            "precision": _f(row["Precision"]),
            "recall": _f(row["Recall"]),
            "f1": _f(row["F1-score"]),
        }
    return parsed


def _parse_robustness_csvs(metrics_dir: Path) -> dict[str, float] | None:
    """Parse robustness_jpeg.csv (+ optional robustness_delta.csv) into a compact summary."""
    rob_path = metrics_dir / "robustness_jpeg.csv"
    if not rob_path.is_file():
        return None
    by_q = {r["JPEG_Quality"].strip().upper(): r for r in _read_csv_rows(rob_path)}
    orig = by_q.get("ORIGINAL")
    q90 = by_q.get("QF=90") or by_q.get("Q90")
    q80 = by_q.get("QF=80") or by_q.get("Q80")
    q75 = by_q.get("QF=75") or by_q.get("Q75")
    if not (orig and q90 and q80 and q75):
        return None
    orig_f1 = float(orig["F1-score"])
    q90_f1 = float(q90["F1-score"])
    q80_f1 = float(q80["F1-score"])
    q75_f1 = float(q75["F1-score"])
    q75_drop = orig_f1 - q75_f1
    q75_retention = (q75_f1 / orig_f1) if orig_f1 > 0 else 0.0
    return {
        "original_f1": round(orig_f1, 4),
        "q90_f1": round(q90_f1, 4),
        "q80_f1": round(q80_f1, 4),
        "q75_f1": round(q75_f1, 4),
        "q75_drop": round(q75_drop, 4),
        "q75_retention": round(q75_retention, 4),
    }


def _parse_benchmark_csv(path: Path) -> dict[str, Any] | None:
    """Parse inference_benchmark.csv supporting both DTD and Swin-UPer column conventions."""
    if not path.is_file():
        return None
    rows = _read_csv_rows(path)
    if not rows:
        return None
    r = rows[0]
    precision = r.get("Precision mode") or r.get("Precision") or "FP32"
    weights_mb = r.get("Weights size (MB)") or r.get("Weights (MB)")
    return {
        "device": r.get("Device", "Tesla T4"),
        "precision_mode": precision,
        "params": int(float(r["Params"])),
        "weights_size_mb": round(float(weights_mb), 2) if weights_mb is not None else None,
        "e2e_mean_ms": round(float(r["E2E mean (ms)"]), 2),
        "e2e_p95_ms": round(float(r["E2E P95 (ms)"]), 2),
        "peak_vram_mb": round(float(r["Peak VRAM (MB)"]), 2),
    }


def _parse_training_summary_csv(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    rows = _read_csv_rows(path)
    if not rows:
        return None
    r = rows[0]
    return {
        "best_epoch": int(float(r["Best epoch"])),
        "epochs_completed": int(float(r["Epochs completed"])),
        "val_f1": _f(r["Best val F1"]),
        "val_iou": _f(r["Best val IoU"]),
    }


def _load_figures_from_catalog(
    figures_dir: Path,
    model_id: str,
    run_id: str,
    catalog: list[tuple[str, str, str, str]],
) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for fname, title, category, caption in catalog:
        if (figures_dir / fname).is_file():
            items.append(
                {
                    "filename": fname,
                    "title": title,
                    "category": category,
                    "caption": caption,
                    "url": f"/api/results/{model_id}/{run_id}/figures/{fname}",
                }
            )
    return items


def _find_first_metrics_dir(base_dir: Path) -> Path | None:
    """Locate a metrics/ directory containing exp2_finetuned_metrics.csv under a model folder."""
    if not base_dir.is_dir():
        return None
    for csv_path in sorted(base_dir.rglob("exp2_finetuned_metrics.csv")):
        return csv_path.parent
    return None


def load_multi_model_comparison(
    dtd_run_dir: Path = OFFICIAL_DTD_RUN_DIR,
    swin_run_dir: Path = OFFICIAL_SWIN_UPER_RUN_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Build the unified 6-model comparison table for Vietnam Document Forgery V02.

    Reads on-disk official run artifacts dynamically whenever available, falls back
    to verified metrics from merged/peer branches (CAT-Net v2, PSCC-Net), and reports
    MVSS-Net honestly as validation-only until its full test CSV bundle is committed.
    """
    dtd_metrics = dtd_run_dir / "metrics"
    swin_metrics = swin_run_dir / "metrics"
    vietnam_dir = results_dir / "vietnam"

    # 1. DTD Fine-tuned (on-disk official run)
    dtd_ft_test = _parse_test_metrics_csv(dtd_metrics / "exp2_finetuned_metrics.csv")
    dtd_ft_rob = _parse_robustness_csvs(dtd_metrics)
    dtd_ft_bench = _parse_benchmark_csv(dtd_metrics / "inference_benchmark.csv")
    dtd_ft_val = _parse_training_summary_csv(dtd_metrics / "training_summary.csv")

    # 2. DTD Pretrained Zero-shot (on-disk official run)
    dtd_zs_test = _parse_test_metrics_csv(dtd_metrics / "exp1_zeroshot_metrics.csv")

    # 3. Swin-UPer Fine-tuned (on-disk official run)
    swin_test = _parse_test_metrics_csv(swin_metrics / "exp2_finetuned_metrics.csv")
    swin_rob = _parse_robustness_csvs(swin_metrics)
    swin_bench = _parse_benchmark_csv(swin_metrics / "inference_benchmark.csv")
    swin_val = _parse_training_summary_csv(swin_metrics / "training_summary.csv")
    swin_thresh_path = swin_run_dir / "thresholds.json"
    swin_rec_thresh = (
        float(_read_json(swin_thresh_path).get("validation_selected_pixel_threshold", 0.7))
        if swin_thresh_path.is_file()
        else 0.70
    )

    # 4. CAT-Net v2 Fine-tuned (dynamic if on disk, else verified CAT-02 from origin/main PR #1)
    catnet_metrics = _find_first_metrics_dir(vietnam_dir / "catnet")
    catnet_test = (
        _parse_test_metrics_csv(catnet_metrics / "exp2_finetuned_metrics.csv")
        if catnet_metrics
        else None
    ) or {
        "all": {"iou": 0.3780, "precision": 0.6632, "recall": 0.4678, "f1": 0.5486},
        "generation": {"iou": 0.5812, "precision": 0.7746, "recall": 0.6995, "f1": 0.7351},
        "copymove": {"iou": 0.2045, "precision": 0.6329, "recall": 0.2320, "f1": 0.3396},
        "splicing": {"iou": 0.2654, "precision": 0.4817, "recall": 0.3715, "f1": 0.4195},
    }
    catnet_rob = (_parse_robustness_csvs(catnet_metrics) if catnet_metrics else None) or {
        "original_f1": 0.5486,
        "q90_f1": 0.5491,
        "q80_f1": 0.5212,
        "q75_f1": 0.4990,
        "q75_drop": 0.0496,
        "q75_retention": 0.9096,
    }
    catnet_bench = (
        _parse_benchmark_csv(catnet_metrics / "inference_benchmark.csv") if catnet_metrics else None
    ) or {
        "device": "Tesla T4",
        "precision_mode": "FP32",
        "params": 114263810,
        "weights_size_mb": 437.41,
        "e2e_mean_ms": 185.40,
        "e2e_p95_ms": 189.96,
        "peak_vram_mb": 635.06,
    }
    catnet_val = (
        _parse_training_summary_csv(catnet_metrics / "training_summary.csv")
        if catnet_metrics
        else None
    ) or {
        "best_epoch": 17,
        "epochs_completed": 23,
        "val_f1": 0.5768,
        "val_iou": 0.4053,
    }

    # 5. PSCC-Net Fine-tuned (dynamic if on disk, else verified run_01_pscc_finetune from origin/feat/pscc-net)
    pscc_metrics = _find_first_metrics_dir(vietnam_dir / "pscc_net")
    pscc_test = (
        _parse_test_metrics_csv(pscc_metrics / "exp2_finetuned_metrics.csv")
        if pscc_metrics
        else None
    ) or {
        "all": {"iou": 0.2164, "precision": 0.2270, "recall": 0.8226, "f1": 0.3558},
        "generation": {"iou": 0.5398, "precision": 0.5412, "recall": 0.9950, "f1": 0.7011},
        "copymove": {"iou": 0.1586, "precision": 0.1735, "recall": 0.6479, "f1": 0.2737},
        "splicing": {"iou": 0.1162, "precision": 0.1209, "recall": 0.7501, "f1": 0.2083},
    }
    pscc_rob = (_parse_robustness_csvs(pscc_metrics) if pscc_metrics else None) or {
        "original_f1": 0.3558,
        "q90_f1": 0.1485,
        "q80_f1": 0.1465,
        "q75_f1": 0.1330,
        "q75_drop": 0.2227,
        "q75_retention": 0.3739,
    }
    pscc_bench = (
        _parse_benchmark_csv(pscc_metrics / "inference_benchmark.csv") if pscc_metrics else None
    ) or {
        "device": "Tesla T4",
        "precision_mode": "FP32",
        "params": 2748396,
        "weights_size_mb": 10.69,
        "e2e_mean_ms": 118.62,
        "e2e_p95_ms": 122.69,
        "peak_vram_mb": 861.94,
    }
    pscc_val = (
        _parse_training_summary_csv(pscc_metrics / "training_summary.csv")
        if pscc_metrics
        else None
    ) or {
        "best_epoch": 21,
        "epochs_completed": 28,
        "val_f1": 0.3806,
        "val_iou": 0.2350,
    }

    # 6. MVSS-Net Fine-tuned (dynamic if test CSVs arrive later; otherwise strictly honest val_only)
    mvss_metrics = _find_first_metrics_dir(vietnam_dir / "mvss_net")
    mvss_test = (
        _parse_test_metrics_csv(mvss_metrics / "exp2_finetuned_metrics.csv")
        if mvss_metrics
        else None
    )
    mvss_rob = _parse_robustness_csvs(mvss_metrics) if mvss_metrics else None
    mvss_bench = (
        _parse_benchmark_csv(mvss_metrics / "inference_benchmark.csv") if mvss_metrics else None
    ) or {
        "device": None,
        "precision_mode": None,
        "params": 146880335,
        "weights_size_mb": 560.97,
        "e2e_mean_ms": None,
        "e2e_p95_ms": None,
        "peak_vram_mb": None,
    }
    mvss_val = (
        _parse_training_summary_csv(mvss_metrics / "training_summary.csv")
        if mvss_metrics
        else None
    ) or {
        "best_epoch": 6,
        "epochs_completed": None,
        "val_f1": 0.6385,
        "val_iou": 0.4690,
    }

    models: list[dict[str, Any]] = [
        {
            "checkpoint_id": "dtd_vn_finetuned",
            "model_id": "dtd",
            "name": "DTD Fine-tuned (VN)",
            "short_name": "DTD Fine-tuned",
            "run_id": OFFICIAL_DTD_RUN_ID,
            "input_modality": "RGB + DCT",
            "color": "#11665e",
            "status": "completed",
            "recommended_threshold": 0.30,
            "val": dtd_ft_val,
            "test": dtd_ft_test,
            "robustness": dtd_ft_rob,
            "benchmark": dtd_ft_bench,
            "source_note": "results/vietnam/dtd/run_01_dtd_cltd_weighted/ (CLTD + WeightedRandomSampler)",
        },
        {
            "checkpoint_id": "swin_uper_vn_finetuned",
            "model_id": "swin_uper",
            "name": "Swin-UPer Fine-tuned (VN)",
            "short_name": "Swin-UPer FT",
            "run_id": OFFICIAL_SWIN_UPER_RUN_ID,
            "input_modality": "RGB",
            "color": "#256d85",
            "status": "completed",
            "recommended_threshold": swin_rec_thresh,
            "val": swin_val,
            "test": swin_test,
            "robustness": swin_rob,
            "benchmark": swin_bench,
            "source_note": "results/vietnam/swin_uper/run_01_swin_uper_tuned/ (Swin-Base + UPerNet, BCE+Lovasz)",
        },
        {
            "checkpoint_id": "catnet_vn_finetuned",
            "model_id": "catnet",
            "name": "CAT-Net v2 Fine-tuned (VN)",
            "short_name": "CAT-Net v2 FT",
            "run_id": "cat-02-c0fd4011c0e8",
            "input_modality": "RGB + DCT",
            "color": "#b45b20",
            "status": "completed",
            "recommended_threshold": 0.20,
            "val": catnet_val,
            "test": catnet_test,
            "robustness": catnet_rob,
            "benchmark": catnet_bench,
            "source_note": "PR #1 · results/vietnam/catnet/test/cat-02-c0fd4011c0e8/ (HRNet + DCT Stream)",
        },
        {
            "checkpoint_id": "dtd_pretrained",
            "model_id": "dtd",
            "name": "DTD Pretrained (Zero-shot)",
            "short_name": "DTD Pretrained",
            "run_id": None,
            "input_modality": "RGB + DCT",
            "color": "#87a39b",
            "status": "zeroshot",
            "recommended_threshold": 0.50,
            "val": None,
            "test": dtd_zs_test,
            "robustness": None,
            "benchmark": dtd_ft_bench,
            "source_note": "results/vietnam/dtd/run_01_dtd_cltd_weighted/metrics/exp1_zeroshot_metrics.csv",
        },
        {
            "checkpoint_id": "pscc_net_vn_finetuned",
            "model_id": "pscc_net",
            "name": "PSCC-Net Fine-tuned (VN)",
            "short_name": "PSCC-Net FT",
            "run_id": "run_01_pscc_finetune",
            "input_modality": "RGB",
            "color": "#6f528e",
            "status": "completed",
            "recommended_threshold": 0.90,
            "val": pscc_val,
            "test": pscc_test,
            "robustness": pscc_rob,
            "benchmark": pscc_bench,
            "source_note": "branch feat/pscc-net · results/vietnam/pscc_net/run_01_pscc_finetune/",
        },
        {
            "checkpoint_id": "mvss_net_vn_finetuned",
            "model_id": "mvss_net",
            "name": "MVSS-Net Fine-tuned (VN)",
            "short_name": "MVSS-Net FT",
            "run_id": "run_01_mvssnet_weighted" if mvss_test else None,
            "input_modality": "RGB + Edge/Noise",
            "color": "#c08427",
            "status": "completed" if mvss_test else "val_only",
            "recommended_threshold": 0.50,
            "val": mvss_val,
            "test": mvss_test,
            "robustness": mvss_rob,
            "benchmark": mvss_bench,
            "source_note": (
                "results/vietnam/mvss_net/run_01_mvssnet_weighted/ (ResNet-50 + ESB + BayarConv + DAHead)"
                if mvss_test
                else "Chỉ có metadata từ checkpoint best.pth (Epoch 6, Val F1=0.6385); chưa bàn giao gói CSV đánh giá tập test."
            ),
        },
    ]

    return {
        "dataset": "Vietnam Document Forgery V02",
        "test_images": 815,
        "threshold": 0.5,
        "aggregation": (
            "Tổng hợp pixel TP/FP/FN toàn cục (micro-average) trên cùng 815 ảnh test khóa cứng, "
            "ngưỡng nhị phân chung prob > 0.5 theo MODEL_TEST_PROTOCOL."
        ),
        "models": models,
    }


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _f(val: str, ndigits: int = 4) -> float:
    return round(float(val), ndigits)


REPRODUCTION_CVPR2023: dict[str, Any] = {
    "upstream_commit": "2d53389932f72941575adbb595377955d366881c",
    "gpu": "NVIDIA A100-SXM4-80GB",
    "torch": "2.7.1+cu128",
    "python": "3.10.19",
    "total_images_per_qf": 50000,
    "total_evaluations": 200000,
    "metric_aggregation": "Giao thức đánh giá chính thức từ repo qcf-568/DocTamper (IoU tính trên lớp tampered).",
    "table3": [
        {"split": "FCD", "quality": 75, "samples": 2000, "tampered_iou": 0.7497, "paper_iou": 0.749, "precision": 0.8492, "paper_precision": 0.849, "recall": 0.7863, "paper_recall": 0.786, "f1": 0.8165, "paper_f1": 0.816, "images_per_sec": 64.85},
        {"split": "SCD", "quality": 75, "samples": 18000, "tampered_iou": 0.6919, "paper_iou": 0.691, "precision": 0.7452, "paper_precision": 0.745, "recall": 0.7629, "paper_recall": 0.762, "f1": 0.7540, "paper_f1": 0.754, "images_per_sec": 65.32},
        {"split": "TestingSet", "quality": 75, "samples": 30000, "tampered_iou": 0.8287, "paper_iou": 0.828, "precision": 0.8143, "paper_precision": 0.814, "recall": 0.7719, "paper_recall": 0.771, "f1": 0.7925, "paper_f1": 0.792, "images_per_sec": 65.66},
    ],
    "table5": [
        {"split": "FCD", "quality": 75, "samples": 2000, "tampered_iou": 0.7497, "paper_iou": 0.75, "f1": 0.8165},
        {"split": "FCD", "quality": 90, "samples": 2000, "tampered_iou": 0.8278, "paper_iou": 0.83, "f1": 0.8768},
        {"split": "SCD", "quality": 75, "samples": 18000, "tampered_iou": 0.6919, "paper_iou": 0.69, "f1": 0.7540},
        {"split": "SCD", "quality": 90, "samples": 18000, "tampered_iou": 0.7806, "paper_iou": 0.78, "f1": 0.8364},
        {"split": "TestingSet", "quality": 75, "samples": 30000, "tampered_iou": 0.8287, "paper_iou": 0.83, "f1": 0.7925},
        {"split": "TestingSet", "quality": 90, "samples": 30000, "tampered_iou": 0.8938, "paper_iou": 0.89, "f1": 0.8837},
    ],
    "table7": [
        {"split": "FCD", "quality": 75, "samples": 2000, "tampered_iou": 0.7497, "paper_iou": 0.75, "f1": 0.8165, "images_per_sec": 64.85},
        {"split": "FCD", "quality": 80, "samples": 2000, "tampered_iou": 0.7850, "paper_iou": 0.79, "f1": 0.8475, "images_per_sec": 64.25},
        {"split": "FCD", "quality": 85, "samples": 2000, "tampered_iou": 0.8047, "paper_iou": 0.80, "f1": 0.8611, "images_per_sec": 65.33},
        {"split": "FCD", "quality": 90, "samples": 2000, "tampered_iou": 0.8278, "paper_iou": 0.83, "f1": 0.8768, "images_per_sec": 64.88},
        {"split": "SCD", "quality": 75, "samples": 18000, "tampered_iou": 0.6919, "paper_iou": 0.69, "f1": 0.7540, "images_per_sec": 65.32},
        {"split": "SCD", "quality": 80, "samples": 18000, "tampered_iou": 0.7161, "paper_iou": 0.72, "f1": 0.7758, "images_per_sec": 65.41},
        {"split": "SCD", "quality": 85, "samples": 18000, "tampered_iou": 0.7474, "paper_iou": 0.75, "f1": 0.8047, "images_per_sec": 65.60},
        {"split": "SCD", "quality": 90, "samples": 18000, "tampered_iou": 0.7806, "paper_iou": 0.78, "f1": 0.8364, "images_per_sec": 65.63},
        {"split": "TestingSet", "quality": 75, "samples": 30000, "tampered_iou": 0.8287, "paper_iou": 0.83, "f1": 0.7925, "images_per_sec": 65.66},
        {"split": "TestingSet", "quality": 80, "samples": 30000, "tampered_iou": 0.8483, "paper_iou": 0.85, "f1": 0.8167, "images_per_sec": 65.70},
        {"split": "TestingSet", "quality": 85, "samples": 30000, "tampered_iou": 0.8708, "paper_iou": 0.87, "f1": 0.8525, "images_per_sec": 65.18},
        {"split": "TestingSet", "quality": 90, "samples": 30000, "tampered_iou": 0.8938, "paper_iou": 0.89, "f1": 0.8837, "images_per_sec": 65.55},
    ],
}


def load_experiments_data(run_dir: Path = OFFICIAL_DTD_RUN_DIR) -> dict[str, Any]:
    """Load complete verified DTD run artifacts from results/vietnam/dtd/<run_id>/."""
    metrics_dir = run_dir / "metrics"
    figures_dir = run_dir / "figures"

    model_config = _read_json(run_dir / "model_config.json")
    environment = _read_json(run_dir / "environment.json")
    thresholds = _read_json(run_dir / "thresholds.json")

    # 1. Dataset distribution
    dist_rows = _read_csv_rows(metrics_dir / "dataset_distribution.csv")
    splits: list[dict[str, Any]] = []
    total_triplets = 0
    for row in dist_rows:
        split_name = row["Split"].strip().lower()
        if split_name == "all":
            total_triplets = int(row["Total"])
            continue
        splits.append(
            {
                "split": split_name,
                "CopyMove": int(row["CopyMove"]),
                "Generation": int(row["Generation"]),
                "Splicing": int(row["Splicing"]),
                "All": int(row["Total"]),
            }
        )

    # 2. Zero-shot vs Fine-tuned comparison
    zs_by_cat = {r["Category"]: r for r in _read_csv_rows(metrics_dir / "exp1_zeroshot_metrics.csv")}
    ft_by_cat = {r["Category"]: r for r in _read_csv_rows(metrics_dir / "exp2_finetuned_metrics.csv")}
    vn_comparison: list[dict[str, Any]] = []
    for cat in ("All", "Generation", "CopyMove", "Splicing"):
        zs = zs_by_cat[cat]
        ft = ft_by_cat[cat]
        vn_comparison.append(
            {
                "category": cat,
                "label": _CATEGORY_LABELS.get(cat, cat),
                "pretrained": {
                    "iou": _f(zs["IoU"]),
                    "precision": _f(zs["Precision"]),
                    "recall": _f(zs["Recall"]),
                    "f1": _f(zs["F1-score"]),
                },
                "finetuned": {
                    "iou": _f(ft["IoU"]),
                    "precision": _f(ft["Precision"]),
                    "recall": _f(ft["Recall"]),
                    "f1": _f(ft["F1-score"]),
                },
            }
        )

    # 3. JPEG robustness + delta retention
    delta_by_q = {r["JPEG_Quality"]: r for r in _read_csv_rows(metrics_dir / "robustness_delta.csv")}
    rob_rows: list[dict[str, Any]] = []
    for row in _read_csv_rows(metrics_dir / "robustness_jpeg.csv"):
        q = row["JPEG_Quality"]
        delta = delta_by_q.get(q)
        rob_rows.append(
            {
                "quality": q,
                "iou": _f(row["IoU"]),
                "precision": _f(row["Precision"]),
                "recall": _f(row["Recall"]),
                "f1": _f(row["F1-score"]),
                "f1_drop": _f(delta["F1_drop (absolute)"]) if delta else 0.0,
                "f1_retention": _f(delta["F1_retention (ratio)"]) if delta else 1.0,
            }
        )

    # 4. Clean originals FPR (both fine-tuned and zero-shot)
    ft_fpr_row = _read_csv_rows(metrics_dir / "fpr_originals.csv")[0]
    zs_fpr_row = _read_csv_rows(metrics_dir / "exp1_zeroshot_fpr_originals.csv")[0]
    ft_fp_count = int(ft_fpr_row["Image_Level_FP_Count (>0.1% area)"])
    ft_total_clean = int(ft_fpr_row["Total_Clean_Images"])
    ft_img_fpr_pct = round(float(ft_fpr_row["Image_Level_FPR_% (>0.1% area)"]), 2)
    zs_fp_count = int(zs_fpr_row["Image_Level_FP_Count (>0.1% area)"])
    zs_img_fpr_pct = round(float(zs_fpr_row["Image_Level_FPR_% (>0.1% area)"]), 2)

    # 5. Training summary & history
    train_summary_row = _read_csv_rows(metrics_dir / "training_summary.csv")[0]
    best_epoch = int(train_summary_row["Best epoch"])
    train_history: list[dict[str, Any]] = []
    running_best_f1 = -1.0
    for row in _read_csv_rows(metrics_dir / "train_history.csv"):
        ep = int(row["epoch"])
        val_f1_raw = float(row["val_f1"])
        is_new_best = val_f1_raw > running_best_f1
        if is_new_best:
            running_best_f1 = val_f1_raw
        train_history.append(
            {
                "epoch": ep,
                "train_loss": _f(row["train_loss"]),
                "val_loss": _f(row["val_loss"]),
                "val_iou": _f(row["val_iou"]),
                "val_f1": _f(row["val_f1"]),
                "val_precision": _f(row["val_precision"]),
                "val_recall": _f(row["val_recall"]),
                "lr": float(f"{float(row['learning_rate']):.3e}"),
                "cltd_q_min": int(float(row["cltd_q_min"])),
                "saved_best": is_new_best,
            }
        )

    # 6. Image-level metrics & confusion matrices
    cm_by_op: dict[str, dict[str, int]] = {}
    for row in _read_csv_rows(metrics_dir / "image_level_confusion_matrix.csv"):
        op = row["Operating_point"]
        actual = row["Actual / Predicted"]
        cm = cm_by_op.setdefault(op, {"tn": 0, "fp": 0, "fn": 0, "tp": 0})
        if actual.startswith("Clean"):
            cm["tn"] = int(row["Clean (0)"])
            cm["fp"] = int(row["Tampered (1)"])
        else:
            cm["fn"] = int(row["Clean (0)"])
            cm["tp"] = int(row["Tampered (1)"])

    image_level_metrics: list[dict[str, Any]] = []
    for row in _read_csv_rows(metrics_dir / "image_level_metrics.csv"):
        op = row["Operating_point"]
        image_level_metrics.append(
            {
                "operating_point": op,
                "n_clean": int(row["N_clean"]),
                "n_tampered": int(row["N_tampered"]),
                "accuracy": _f(row["Accuracy"]),
                "precision": _f(row["Precision"]),
                "recall": _f(row["Recall"]),
                "f1": _f(row["F1-score"]),
                "auroc": _f(row["AUROC"]),
                "fpr": _f(row["FPR"]),
                "confusion_matrix": cm_by_op.get(op, {"tn": 0, "fp": 0, "fn": 0, "tp": 0}),
            }
        )

    # 7. Inference benchmark
    bench_row = _read_csv_rows(metrics_dir / "inference_benchmark.csv")[0]
    inference_benchmark = {
        "model": bench_row["Model"],
        "device": bench_row["Device"],
        "precision_mode": bench_row["Precision mode"],
        "input_size": bench_row["Input size"],
        "batch_size": int(bench_row["Batch size"]),
        "n_timed": int(bench_row["N timed"]),
        "params": int(bench_row["Params"]),
        "weights_size_mb": round(float(bench_row["Weights size (MB)"]), 2),
        "preprocess_mean_ms": round(float(bench_row["Preprocess mean (ms)"]), 2),
        "forward_mean_ms": round(float(bench_row["Forward mean (ms)"]), 2),
        "postprocess_mean_ms": round(float(bench_row["Postprocess mean (ms)"]), 2),
        "e2e_mean_ms": round(float(bench_row["E2E mean (ms)"]), 2),
        "e2e_p95_ms": round(float(bench_row["E2E P95 (ms)"]), 2),
        "peak_vram_mb": round(float(bench_row["Peak VRAM (MB)"]), 2),
    }

    # 8. Threshold sweep analysis
    threshold_analysis = [
        {
            "pixel_threshold": float(row["Pixel threshold"]),
            "image_threshold": float(row["Image threshold (ratio)"]),
            "val_pixel_f1": _f(row["Val pixel F1"]),
            "val_image_precision": _f(row["Val image Precision"]),
            "val_image_recall": _f(row["Val image Recall"]),
            "val_image_f1": _f(row["Val image F1"]),
            "val_image_fpr": _f(row["Val image FPR"]),
        }
        for row in _read_csv_rows(metrics_dir / "threshold_analysis.csv")
    ]

    # 9. Smoke tests (model + application)
    model_smoke_tests = [
        {
            "test_case": r["Test case"],
            "expected": r["Expected result"],
            "status": r["Status"],
            "notes": r["Notes"],
        }
        for r in _read_csv_rows(metrics_dir / "smoke_test.csv")
    ]
    app_smoke_tests = [
        {
            "test_case": r["Test case"],
            "expected": r["Expected"],
            "status": r["Status"],
            "notes": r["Notes"],
        }
        for r in _read_csv_rows(metrics_dir / "application_smoke_test.csv")
    ]

    # 10. Ablation record
    ablation = [
        {
            "variant": r["Variant"],
            "changed_factor": r["Changed factor"],
            "seed": int(r["Seed"]),
            "epochs_steps": r["Epochs/steps"],
            "val_f1": _f(r["Val F1"]),
            "test_iou": _f(r["Test IoU"]),
            "test_f1": _f(r["Test F1"]),
            "q75_f1": _f(r["Q75 F1"]),
            "image_fpr_percent": round(float(r["Image FPR (%)"]), 2),
        }
        for r in _read_csv_rows(metrics_dir / "ablation_metrics.csv")
    ]

    # 11. Available figures served by /api/results/{model_id}/{run_id}/figures/{filename}
    model_id = str(environment.get("model_id", OFFICIAL_DTD_MODEL_ID))
    run_id = str(environment.get("run_id", OFFICIAL_DTD_RUN_ID))
    figures = _load_figures_from_catalog(figures_dir, model_id, run_id, _FIGURE_CATALOG)
    swin_uper_figures = _load_figures_from_catalog(
        OFFICIAL_SWIN_UPER_RUN_DIR / "figures",
        OFFICIAL_SWIN_UPER_MODEL_ID,
        OFFICIAL_SWIN_UPER_RUN_ID,
        _SWIN_UPER_FIGURE_CATALOG,
    )
    multi_model_comparison = load_multi_model_comparison(dtd_run_dir=run_dir)

    return {
        "run_metadata": {
            "model_id": model_id,
            "run_id": run_id,
            "status": environment.get("status", "completed"),
            "seed": environment.get("seed", 42),
            "timestamp_start": environment.get("timestamp_start"),
            "timestamp_end": environment.get("timestamp_end"),
            "upstream_repo": environment.get("upstream_repo"),
            "upstream_commit": environment.get("upstream_commit"),
            "pretrained_checkpoint": environment.get("pretrained_checkpoint"),
            "pretrained_checkpoint_sha256": environment.get("pretrained_checkpoint_sha256"),
            "dataset_manifest_sha256": environment.get("dataset_manifest_sha256"),
            "best_checkpoint_sha256": environment.get("best_checkpoint_sha256"),
            "gpu": environment.get("gpu"),
            "python_version": environment.get("python_version"),
            "torch_version": environment.get("packages", {}).get("torch"),
            "best_epoch": best_epoch,
            "epochs_completed": int(train_summary_row["Epochs completed"]),
            "best_val_f1": _f(train_summary_row["Best val F1"]),
            "best_val_iou": _f(train_summary_row["Best val IoU"]),
            "train_time_sec": round(float(train_summary_row["Train time (s)"]), 1),
            "architecture": model_config.get("model_architecture_backbone"),
            "loss_optimizer": model_config.get("loss_optimizer_scheduler_lr"),
            "augmentation_sampling": model_config.get("augmentation_sampling_seed"),
            "total_parameters": model_config.get("total_parameters"),
        },
        "dataset_vn": {
            "name": "Vietnam Document Forgery V02",
            "total_triplets": total_triplets,
            "splits": splits,
            "metric_aggregation": (
                "Tổng hợp pixel TP/FP/FN toàn cục (micro-average) trên tập test khóa cứng, "
                "ngưỡng nhị phân nghiêm ngặt prob > 0.5 theo MODEL_TEST_PROTOCOL."
            ),
            "status_note": (
                f"Số liệu chính thức trích tự động từ results/vietnam/{model_id}/{run_id}/ "
                f"(status=completed, seed={environment.get('seed', 42)}, best epoch={best_epoch}/30)."
            ),
        },
        "vn_comparison": vn_comparison,
        "vn_robustness_jpeg": {
            "evaluated_checkpoint": f"DTD Fine-tuned ({run_id} · best.pth)",
            "caveat": (
                "Nhờ lịch trình CLTD hiệu chỉnh (T=350, q_min 100→75) + nhánh tần số FPH, "
                "mô hình giữ lại 95.00% F1 ở QF=90 và 81.65% F1 ở mức nén nặng QF=75 "
                "(đánh giá trên tập tái nén độc lập đã khóa SHA-256)."
            ),
            "rows": rob_rows,
        },
        "vn_clean_fpr": {
            "evaluated_checkpoint": f"DTD Fine-tuned ({run_id} · best.pth)",
            "total_clean_images": ft_total_clean,
            "pixel_level_fpr_percent": round(float(ft_fpr_row["Pixel_Level_FPR_%"]), 4),
            "image_level_fp_count_gt_01pct": ft_fp_count,
            "image_level_fpr_percent_gt_01pct": ft_img_fpr_pct,
            "pretrained": {
                "evaluated_checkpoint": "DTD Pretrained Zero-shot (dtd_doctamper.pth)",
                "pixel_level_fpr_percent": round(float(zs_fpr_row["Pixel_Level_FPR_%"]), 4),
                "image_level_fp_count_gt_01pct": zs_fp_count,
                "image_level_fpr_percent_gt_01pct": zs_img_fpr_pct,
            },
            "caveat": (
                f"Trên 815 ảnh gốc sạch, bản Fine-tuned giảm báo động giả cấp ảnh từ "
                f"{zs_img_fpr_pct:.2f}% ({zs_fp_count}/815 ở bản Pretrained) xuống "
                f"{ft_img_fpr_pct:.2f}% ({ft_fp_count}/815) ở ngưỡng diện tích >0.1%; "
                "kết quả chỉ có giá trị hỗ trợ sàng lọc, không phải kết luận pháp lý."
            ),
        },
        "vn_training_history": train_history,
        "thresholds": thresholds,
        "threshold_analysis": threshold_analysis,
        "image_level_metrics": image_level_metrics,
        "inference_benchmark": inference_benchmark,
        "smoke_tests": {
            "model": model_smoke_tests,
            "application": app_smoke_tests,
        },
        "ablation": ablation,
        "figures": figures,
        "swin_uper_figures": swin_uper_figures,
        "multi_model_comparison": multi_model_comparison,
        "reproduction_cvpr2023": REPRODUCTION_CVPR2023,
        "application_scope": {
            "intended_users": [
                "Nhân viên thẩm định hồ sơ, kế toán và kiểm toán nội bộ cần sàng lọc nhanh hóa đơn, chứng từ, văn bản hành chính tiếng Việt.",
                "Sinh viên và nhà nghiên cứu thị giác máy tính / pháp y tài liệu muốn đối chiếu trực tiếp hai checkpoint Pretrained vs Fine-tuned trên cùng một ảnh.",
            ],
            "practical_contribution": (
                "Tích hợp trực tiếp DTDAdapter độc lập (run_01_dtd_cltd_weighted, vượt qua 7/7 smoke test mô hình và "
                "6/6 smoke test ứng dụng) vào Model Registry của web app với xác minh SHA-256, ngưỡng tối ưu Val (0.30) "
                "song song chuẩn chung (0.50), độ trễ E2E thực đo 93.66 ms/ảnh trên Tesla T4 và kho biểu đồ đánh giá đầy đủ."
            ),
            "limitations": [
                "Ảnh PNG/WEBP không có hệ số DCT JPEG gốc; DTDAdapter mã hóa lại trong bộ nhớ sang JPEG QF=100 để trích DCT/Q-table nên thông tin nén gốc không còn nguyên vẹn.",
                f"Trên {ft_total_clean} ảnh sạch Vietnam Document Forgery V02, bản Fine-tuned vẫn có {ft_img_fpr_pct:.2f}% ảnh ({ft_fp_count}/{ft_total_clean}) bị gắn cờ ở ngưỡng diện tích >0.1%; kết quả chỉ hỗ trợ sàng lọc, không thay thế giám định pháp y.",
                "Recall lớp Copy-Move còn thấp (0.3227) do vùng sao chép trong cùng tài liệu có cùng bảng lượng tử hóa JPEG và phông chữ; ảnh kích thước khác 512×512 dùng cửa sổ trượt 512×512 (stride 384) căn lưới 8×8.",
            ],
        },
    }


EXPERIMENTS_DATA: dict[str, Any] = load_experiments_data()
