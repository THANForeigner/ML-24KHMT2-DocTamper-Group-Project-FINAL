"""Render the artifacts written by the current Kaggle run."""

import json
from pathlib import Path

from IPython.display import Image, Markdown, display
import matplotlib.pyplot as plt
import pandas as pd


def _show_table(path, title):
    table = pd.read_csv(path)
    display(Markdown(f"### {title}"))
    display(table.round(5))
    return table


def _plot_history(table, title, path):
    has_loss = {"train_loss", "val_loss"}.issubset(table)
    metrics = [column for column in ("val_f1", "val_iou", "val_recall") if column in table]
    if "epoch" not in table or not (has_loss or metrics):
        return
    panels = int(has_loss) + int(bool(metrics))
    fig, axes = plt.subplots(1, panels, figsize=(6 * panels, 4), squeeze=False)
    fig.suptitle(title)
    if has_loss:
        axis = axes[0, 0]
        table.plot(x="epoch", y=["train_loss", "val_loss"], marker="o", ax=axis)
        axis.set_ylabel("Loss")
        if table[["train_loss", "val_loss"]].max().max() > 10:
            axis.set_yscale("symlog", linthresh=1)
    if metrics:
        axis = axes[0, -1]
        table.plot(x="epoch", y=metrics, marker="o", ax=axis)
        axis.set_ylim(-0.03, 1.03)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def render_report(root, kind):
    root = Path(root)
    summary = root / "run_summary.json"
    display(Markdown("## Kết quả đã ghi nhận"))
    if summary.is_file():
        result = json.loads(summary.read_text(encoding="utf-8"))
        display(pd.json_normalize(result, sep=".").drop(columns=["trials", "runs"], errors="ignore"))
    else:
        display(Markdown("Chưa có báo cáo trạng thái cho lần chạy này."))

    if kind == "Training":
        for relative, title in (
            ("data/dataset_audit.csv", "Kiểm tra dữ liệu"),
            ("smoke_test.csv", "Kiểm tra GPU"),
            ("overfit_attempts.csv", "Cấu hình và trạng thái từng lượt overfit"),
            ("training_summary.csv", "Kết quả theo thí nghiệm"),
            ("threshold_analysis.csv", "Phân tích ngưỡng trên validation"),
        ):
            if (root / relative).is_file():
                _show_table(root / relative, title)
        histories = [(root / "overfit_history.csv", "Overfit gate · 24 ảnh train")]
        histories.extend(
            (path, path.parent.name)
            for path in sorted((root / "checkpoints").rglob("train_history.csv"))
        )
        for path, title in histories:
            if path.is_file():
                table = _show_table(path, title)
                if "attempt" in table:
                    for name, attempt in table.groupby("attempt", sort=False):
                        _plot_history(attempt, f"{title} · {name}",
                                      root / "notebook_figures" / f"overfit-{name}.png")
                else:
                    _plot_history(table, title,
                                  root / "notebook_figures" / f"{path.parent.name}-{path.stem}.png")
        pilot = root / "pilot_trials.json"
        if pilot.is_file():
            for trial in json.loads(pilot.read_text(encoding="utf-8")):
                title = f"Pilot · {trial['name']} · {trial['status']}"
                display(Markdown(f"### {title}"))
                table = pd.DataFrame(trial["history"])
                if not table.empty:
                    display(table.round(5))
                    _plot_history(table, title, root / "notebook_figures" / f"pilot-{trial['name']}.png")
                if trial.get("error"):
                    print(trial["error"])
    else:
        for run_dir in sorted((root / "results/vietnam/catnet").glob("*")):
            for name in ("exp1_zeroshot_metrics.csv", "exp2_finetuned_metrics.csv",
                         "robustness_jpeg.csv", "inference_benchmark.csv", "ablation_metrics.csv"):
                path = run_dir / "metrics" / name
                if path.is_file():
                    _show_table(path, f"{run_dir.name} · {path.stem}")
            for name in ("robustness_curve.png", "finetune_comparison.png"):
                path = run_dir / "figures" / name
                if path.is_file():
                    display(Image(filename=str(path)))
