"""Generate self-contained Kaggle notebooks with visible source cells."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_files():
    files = list((ROOT / "src/doctamper").rglob("*.py"))
    files += list((ROOT / "configs/catnet").glob("*.yaml"))
    files += [ROOT / "requirements-catnet.txt", ROOT / "docs/experiment_protocol.md"]
    return sorted(files)


def code(source, index):
    return {"cell_type": "code", "id": f"catnet-code-{index}", "metadata": {},
            "source": source.splitlines(keepends=True), "execution_count": None, "outputs": []}


def markdown(source, index):
    return {"cell_type": "markdown", "id": f"catnet-md-{index}", "metadata": {},
            "source": source.splitlines(keepends=True)}


def notebook(kind, mode="full", settings=None):
    files = source_files()
    overrides = settings or {}
    settings = {
        "input": "/kaggle/input", "output": "/kaggle/working/catnet",
        "online": True, "mode": mode,
        "verify_public_mirror": kind == "Training" and overrides.get("online", True),
        **overrides,
    }
    introduction = {
        "Training": """# CAT-Net v2 · Vietnam V02 · Training

Mục tiêu: đo khả năng zero-shot, lợi ích fine-tuning và ảnh hưởng lịch nén CLTD trên
vùng ROI tài liệu tiếng Việt. CAT-Net khai thác đồng thời RGB và dấu vết của hệ số
DCT đã lượng tử trong JPEG. Q-table thuộc cùng byte stream, volume 21 kênh được
ghép với RGB thành 24 kênh. Hai stream HRNet đa phân giải kết hợp trước head hai lớp.

Notebook kiểm tra môi trường và split, đọc đúng checkpoint chính thức, smoke
forward/backward, train trên tampered, chọn theo validation micro-F1 ở ngưỡng 0.5
và khóa cấu hình. Dùng notebook Test để đánh giá checkpoint đã khóa.

Nguồn: [CAT-Net v2](https://github.com/mjkwon2021/CAT-Net) và
[Qu et al., CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Qu_Towards_Robust_Tampered_Text_Detection_in_Document_Image_New_Dataset_CVPR_2023_paper.html).
""",
        "Test": """# CAT-Net v2 · Vietnam V02 · Test

Attach output của Training và Vietnam Document Forgery V02. Notebook xác minh
evaluation lock, chọn adapter theo checkpoint đã chốt và xuất micro metrics,
JPEG robustness, qualitative cases, benchmark T4 và báo cáo.
""",
    }[kind]
    setup = f"""from pathlib import Path

SETTINGS = {settings!r}
SOURCE = Path("/kaggle/working/catnet-source")
for folder in {sorted({path.parent.relative_to(ROOT).as_posix() for path in files})!r}:
    (SOURCE / folder).mkdir(parents=True, exist_ok=True)
"""
    dependencies = """import subprocess
import sys

sys.path.insert(0, str(SOURCE / "src"))
pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
if not SETTINGS["online"]:
    pip += ["--no-index", "--find-links", SETTINGS["wheelhouse"]]
subprocess.run([*pip, "-r", str(SOURCE / "requirements-catnet.txt")], check=True)
"""
    run_function = "run_training" if kind == "Training" else "run_test"
    module = "kaggle_run" if kind == "Training" else "evaluation"
    execute = f"""from doctamper.models.catnet.{module} import {run_function}

try:
    {run_function}(SETTINGS, SOURCE)
finally:
    render_report(Path(SETTINGS["output"]), {kind!r})
"""
    cells = [
        markdown(introduction, 0),
        markdown("## Cấu hình và dependency\nKaggle Input là read-only. Thiết lập SETTINGS cho mount ngoại tuyến và resume.", 1),
        code(setup, 2),
    ]
    walkthrough = {
        "Training": [
            ("Tái hiện và phạm vi", "Mức A kiểm chứng kiến trúc chính thức. Mức B đối chiếu thí nghiệm "
             "của Qu et al. Mức C dùng các split cố định Vietnam V02, ưu tiên kết quả thực nghiệm của dự án."),
            ("Môi trường, source và dữ liệu", "Ghi thiết bị và dependency, kiểm tra SHA-256 của upstream, "
             "quét 4.607 triplets, kiểm tra overlap và xuất manifest cùng bảng phân bố."),
            ("JPEG, architecture và metrics", "Mỗi lần nén giải mã RGB, DCT và Q-table từ cùng bytes. "
             "Mô hình tối ưu CE trên logits và Lovász trên softmax. Validation dùng micro-F1 ngưỡng >0.5."),
            ("Kiểm tra GPU và pilot", "Forward/backward FP32 kiểm tra hai stream. Full mode học thuộc "
             "24 ảnh train ở FP32, thử giảm LR nếu cấu hình tham chiếu thất bại. "
             "Pilot chạy 3 epoch cho mỗi LR ở AMP sau khi đạt gate và tự lùi về FP32 nếu AMP bất ổn."),
            ("CAT-02, CAT-03 và chọn checkpoint", "Hai thí nghiệm dùng cùng khởi tạo, optimizer và sampler. "
             "CAT-02 lấy QF đều, CAT-03 cập nhật cận dưới theo optimizer step. Best được chọn trên validation."),
            ("Khóa đánh giá và bàn giao", "Xuất lịch sử, curves, thresholds và evaluation lock khi cả hai "
             "run đã hoàn tất. Tiếp tục từ output Kaggle phiên trước bằng resume_root và epoch_budget."),
        ],
        "Test": [
            ("Đầu vào và khóa đánh giá", "Kiểm tra bundle, manifest, SHA-256 từng checkpoint, encoder/cache "
             "và source. Suy luận dùng adapter độc lập, cùng tọa độ ảnh mã hóa."),
            ("Định vị và robustness", "Đánh giá zero-shot và các checkpoint đã khóa trên 815 ảnh tampered. "
             "Báo theo loại và cụm QF Original/90/80/75, cùng counts đủ để kiểm chứng."),
            ("Phân loại ảnh và ảnh sạch", "Giao thức hiện tại dành originals cho audit và đối chiếu. "
             "FPR, ROC/PR và phân loại ảnh dùng originals cần bản giao thức mở rộng đã duyệt."),
            ("Qualitative và benchmark", "Dùng IDs đại diện đã khóa, lưới năm cột, mask/probability map "
             "và benchmark batch 1 FP32 trên T4."),
            ("Ablation, DTD và xuất kết quả", "So sánh theo hash/config và đánh dấu kết quả lịch sử. "
             "Bộ đối soát kiểm tra micro metrics và trạng thái artifact trước khi bàn giao."),
        ],
    }
    for index, (heading, text) in enumerate(walkthrough[kind], start=3):
        cells.append(markdown(f"## {heading}\n{text}", index))
    cells.append(markdown("## Mã nguồn trong notebook\nMỗi cell ghi nội dung hiển thị vào đúng file của package Kaggle.", len(cells)))
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8").rstrip("\n") + "\n"
        cells.append(code(f"%%writefile /kaggle/working/catnet-source/{relative}\n{source}", len(cells)))
    cells.append(code(dependencies, len(cells)))
    cells.append(markdown("## Hàm hiển thị bảng và biểu đồ", len(cells)))
    report_source = (ROOT / "scripts/catnet_notebook_report.py").read_text(encoding="utf-8")
    cells.append(code(report_source, len(cells)))
    cells.append(markdown("## Chạy pipeline và xem kết quả\nBảng hiển thị và hình PNG lấy từ artifact của lần chạy.", len(cells)))
    cells.append(code(execute, len(cells)))
    return {"cells": cells, "metadata": {"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }}, "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, help="Write a private Kaggle CLI submission directory")
    parser.add_argument("--owner")
    parser.add_argument("--mode", choices=["audit", "smoke", "full"], default="full")
    parser.add_argument("--kind", choices=["Training", "Test"], default="Training")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--training-kernel")
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text(encoding="utf-8-sig")) if args.settings else {}
    if args.stage:
        if not args.owner:
            parser.error("--owner is required with --stage")
        args.stage.mkdir(parents=True, exist_ok=True)
        role = args.mode if args.mode in {"audit", "smoke"} else args.kind.lower()
        title = f"CAT-Net V02 T4 {role.title()}"
        file = f"CATNET_VN_Kaggle_{args.kind}.ipynb"
        metadata = {
            "id": f"{args.owner}/cat-net-v02-t4-{role}", "title": title,
            "code_file": file, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": args.mode != "audit",
            "enable_internet": settings.get("online", True),
            "dataset_sources": ["thaihon39/vietnam-document-forgery-v02",
                                *settings.get("asset_datasets", [])],
            "kernel_sources": [args.training_kernel] if args.training_kernel else [],
            "competition_sources": [],
        }
        (args.stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (args.stage / file).write_text(json.dumps(notebook(args.kind, args.mode, settings), indent=1),
                                       encoding="utf-8")
    else:
        for kind in ("Training", "Test"):
            path = ROOT / "notebooks" / f"CATNET_VN_Kaggle_{kind}.ipynb"
            path.write_text(json.dumps(notebook(kind), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
