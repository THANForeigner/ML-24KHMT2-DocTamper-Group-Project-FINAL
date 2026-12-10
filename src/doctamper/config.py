"""Explicit configuration, input limits, and 5-model checkpoint metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINTS_DIR = Path(
    os.environ.get("DOCTAMPER_CHECKPOINTS_DIR", REPO_ROOT / "checkpoints")
)
DEFAULT_UPSTREAM_DIR = Path(
    os.environ.get("DOCTAMPER_UPSTREAM_DIR", REPO_ROOT / "external" / "DocTamper")
)
DEFAULT_CATNET_UPSTREAM_DIR = Path(
    os.environ.get("CATNET_UPSTREAM", REPO_ROOT / "external" / "CAT-Net")
)
DEFAULT_PSCC_UPSTREAM_DIR = Path(
    os.environ.get("PSCC_NET_DIR", REPO_ROOT / "external" / "PSCC-Net")
)
DEFAULT_RESULTS_DIR = Path(
    os.environ.get("DOCTAMPER_RESULTS_DIR", REPO_ROOT / "results")
)

# Official completed DTD run on Vietnam Document Forgery V02
OFFICIAL_DTD_MODEL_ID = "dtd"
OFFICIAL_DTD_RUN_ID = "run_01_dtd_cltd_weighted"
OFFICIAL_DTD_RUN_DIR = DEFAULT_RESULTS_DIR / "vietnam" / OFFICIAL_DTD_MODEL_ID / OFFICIAL_DTD_RUN_ID

# Official completed Swin-UPer run on Vietnam Document Forgery V02
OFFICIAL_SWIN_UPER_MODEL_ID = "swin_uper"
OFFICIAL_SWIN_UPER_RUN_ID = "run_01_swin_uper_tuned"
OFFICIAL_SWIN_UPER_RUN_DIR = (
    DEFAULT_RESULTS_DIR / "vietnam" / OFFICIAL_SWIN_UPER_MODEL_ID / OFFICIAL_SWIN_UPER_RUN_ID
)

# Explicit input contract (see app/README.md & docs/experiment_protocol.md)
ALLOWED_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
ALLOWED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_DIMENSION = 4096
MIN_DIMENSION = 32
TILE_SIZE = 512
TILE_STRIDE = 384  # 128 px overlap for images larger than 512x512
NON_JPEG_QUALITY = 100

# Normalization matching VNDocTamperDataset and official DTD evaluation
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DCT_CLIP_MAX = 20

UPSTREAM_COMMIT = "2d53389932f72941575adbb595377955d366881c"
UPSTREAM_REPO_URL = "https://github.com/qcf-568/DocTamper"
CATNET_UPSTREAM_URL = "https://github.com/mjkwon2021/CAT-Net"
CATNET_UPSTREAM_COMMIT = "5eb85900b0e72423c95a8d41bc835b86c8671f8a"
PSCC_UPSTREAM_URL = "https://github.com/proteus1991/PSCC-Net"
PSCC_UPSTREAM_COMMIT = "53e5ff77d8dc5feddda060cd085f9b765761f816"

BACKBONE_FILES = {
    "vph_imagenet.pt": {
        "sha256": "f4e99cbcbd5f17a0004278a57e3ff199a0de7189345d7e6924e104710d602898",
        "description": "Pretrained VPH (DCT-stream) backbone weights",
    },
    "swin_imagenet.pt": {
        "sha256": "1436a2d793dbbb74c9578a68e52d0e7deaa3f305560a34d287a8e4edc866b245",
        "description": "Pretrained Swin Transformer (RGB-stream) backbone weights",
    },
}


@dataclass(frozen=True)
class CheckpointSpec:
    id: str
    model_id: str
    run_id: str | None
    name: str
    short_name: str
    filename: str
    candidate_relpaths: tuple[str, ...]
    description: str
    training_domain: str
    expected_sha256: str | None
    recommended_threshold: float
    common_threshold: float
    selection_note: str
    val_summary: str
    test_summary: str


CHECKPOINTS: dict[str, CheckpointSpec] = {
    "dtd_vn_finetuned": CheckpointSpec(
        id="dtd_vn_finetuned",
        model_id="dtd",
        run_id="run_01_dtd_cltd_weighted",
        name="DTD Fine-tuned · Tiếng Việt (run_01)",
        short_name="DTD Fine-tuned (VN · CLTD)",
        filename="best.pth",
        candidate_relpaths=(
            "dtd/run_01_dtd_cltd_weighted/best.pth",
            "dtd/best.pth",
            "best.pth",
            "best_dtd_vn.pth",
        ),
        description=(
            "Mô hình DTD (CVPR 2023) hoàn chỉnh theo MODEL_TEST_PROTOCOL: fine-tune 30 epoch "
            "với CLTD (T=350) + WeightedRandomSampler trên Vietnam Document Forgery V02 "
            "(2.973 train · 819 val · 815 test, seed=42)."
        ),
        training_domain="Vietnam Document Forgery V02 (Generation, CopyMove, Splicing)",
        expected_sha256="e431e5711eead01cc95032912882746d93a886fe033a27d774ea0e8bb67f7c25",
        recommended_threshold=0.30,
        common_threshold=0.50,
        selection_note=(
            "Chọn theo Val pixel micro-F1 cao nhất (Epoch 21/30 · Val F1 = 0.7124, "
            "Val IoU = 0.5532 · ngưỡng tối ưu Val = 0.30)."
        ),
        val_summary="Val F1 0.7124 · Val IoU 0.5532 (Epoch 21)",
        test_summary="Test F1 0.6835 · Test IoU 0.5192 · AUROC 0.8208 (815 ảnh VN)",
    ),
    "dtd_pretrained": CheckpointSpec(
        id="dtd_pretrained",
        model_id="dtd",
        run_id=None,
        name="DTD Pretrained · Gốc CVPR 2023",
        short_name="DTD Pretrained (Gốc)",
        filename="dtd_doctamper.pth",
        candidate_relpaths=(
            "dtd/dtd_doctamper.pth",
            "dtd_doctamper.pth",
        ),
        description=(
            "Trọng số chính thức từ tác giả DocTamper (CVPR 2023), huấn luyện trên "
            "DocTamperV1. Dùng làm baseline zero-shot khi đối chiếu trên tài liệu tiếng Việt."
        ),
        training_domain="DocTamperV1 (chính thức CVPR 2023)",
        expected_sha256="81291d19e0c92fd56a8e76f422114a9c6bc6f67f4ac03a0facc18a045894a8c1",
        recommended_threshold=0.50,
        common_threshold=0.50,
        selection_note="Trọng số phát hành chính thức, xác minh SHA-256 trên 50.000 ảnh DocTamperV1.",
        val_summary="TestingSet QF=75 IoU 0.8287 · F1 0.7925",
        test_summary="Zero-shot VN: Test F1 0.3900 · Test IoU 0.2422 · Image FPR 12.52%",
    ),
    "swin_uper_vn_finetuned": CheckpointSpec(
        id="swin_uper_vn_finetuned",
        model_id="swin_uper",
        run_id="run_01_swin_uper_tuned",
        name="Swin-UPer Fine-tuned · Tiếng Việt (run_01)",
        short_name="Swin-UPer (VN · Tuned)",
        filename="best.pth",
        candidate_relpaths=(
            "swin_uper/run_01_swin_uper_tuned/best.pth",
            "swin_uper/best.pth",
            "Swin-Uper/best.pth",
        ),
        description=(
            "Swin-Base (121.16M) + UPerNet (PPM + FPN + Aux FCN) tuning siêu tham số trên Val "
            "(T2: BCE+Dice, differential LR 3e-5/3e-4, JPEG aug QF 70-100). Vượt trội ở nhóm Generation."
        ),
        training_domain="Vietnam Document Forgery V02 (Generation, CopyMove, Splicing)",
        expected_sha256="7bf0390a1a4c216f7dd0dd8bc6e69728f76b637fc4fcbd310a3304964b5ec608",
        recommended_threshold=0.70,
        common_threshold=0.50,
        selection_note=(
            "Chọn theo Val pixel micro-F1 cao nhất (Epoch 14/21 · Val F1 = 0.7948, "
            "Val IoU = 0.6595 · ngưỡng tối ưu Val = 0.70)."
        ),
        val_summary="Val F1 0.7948 · Val IoU 0.6595 (Epoch 14)",
        test_summary="Test F1 0.6038 · Gen F1 0.8601 · Q75 retention 92.42% (815 ảnh VN)",
    ),
    "mvss_net_vn_finetuned": CheckpointSpec(
        id="mvss_net_vn_finetuned",
        model_id="mvss_net",
        run_id="run_01_mvssnet_weighted",
        name="MVSS-Net Fine-tuned · Tiếng Việt",
        short_name="MVSS-Net (VN · Edge+Noise)",
        filename="best.pth",
        candidate_relpaths=(
            "mvss_net/best.pth",
            "mvss_net/run_01_mvssnet_weighted/best.pth",
            "mvss_net/run_01_mvss_finetune/best.pth",
        ),
        description=(
            "MVSS-Net (ResNet-50 + nhánh biên Sobel ESB + nhánh nhiễu BayarConv2d + Dual Attention Head), "
            "chạy hoàn toàn độc lập không cần tải thêm backbone ngoài."
        ),
        training_domain="Vietnam Document Forgery V02 (Generation, CopyMove, Splicing)",
        expected_sha256="3b62699d132cd8bc3612cd174449ed870ca322546f4ba3897b31d38b7a73c26d",
        recommended_threshold=0.50,
        common_threshold=0.50,
        selection_note="Checkpoint fine-tuned tốt nhất (Epoch 6/13 · Val F1 = 0.6385, Val IoU = 0.4690).",
        val_summary="Val F1 0.6385 · Val IoU 0.4690 (Epoch 6)",
        test_summary="Test F1 0.5364 · Gen F1 0.7155 · Q75 retention 96.27% (815 ảnh VN)",
    ),
    "catnet_vn_finetuned": CheckpointSpec(
        id="catnet_vn_finetuned",
        model_id="catnet",
        run_id="CAT-02",
        name="CAT-Net v2 Fine-tuned · Tiếng Việt (CAT-02)",
        short_name="CAT-Net v2 (VN · RGB+DCT)",
        filename="best.pth",
        candidate_relpaths=(
            "catnet/CAT-02/best.pth",
            "catnet/CAT-03/best.pth",
            "catnet/best.pth",
        ),
        description=(
            "CAT-Net v2 hai nhánh RGB + DCT/Q-table (HRNet fusion) fine-tune trên Vietnam Document "
            "Forgery V02, căn lưới khối JPEG 8×8."
        ),
        training_domain="Vietnam Document Forgery V02 (Generation, CopyMove, Splicing)",
        expected_sha256=None,
        recommended_threshold=0.20,
        common_threshold=0.50,
        selection_note="Chọn theo Val pixel micro-F1 (CAT-02 · ngưỡng tối ưu Val = 0.20).",
        val_summary="CAT-02 (RGB + DCT + Q-table HRNet)",
        test_summary="Test F1 0.5486 · Test IoU 0.3780 · Gen F1 0.7351 (815 ảnh VN)",
    ),
    "pscc_net_vn_finetuned": CheckpointSpec(
        id="pscc_net_vn_finetuned",
        model_id="pscc_net",
        run_id="run_01_pscc_finetune",
        name="PSCC-Net Fine-tuned · Tiếng Việt (run_01)",
        short_name="PSCC-Net (VN · HRNet+SCCM)",
        filename="best.pth",
        candidate_relpaths=(
            "pscc_net/run_01_pscc_finetune/best.pth",
            "pscc_net/best.pth",
        ),
        description=(
            "PSCC-Net (HRNet-W18 + NLCDetection Spatio-Channel Correlation) fine-tune trên "
            "Vietnam Document Forgery V02, Recall cao trên vùng Generation."
        ),
        training_domain="Vietnam Document Forgery V02 (Generation, CopyMove, Splicing)",
        expected_sha256="f5e7387d8f3365dc4b3648b6b0126f69e36d9adcdfaff143b9456ba30aae0eb8",
        recommended_threshold=0.90,
        common_threshold=0.50,
        selection_note="Chọn theo Val pixel micro-F1 (Epoch 21/28 · Val F1 = 0.3806 · ngưỡng Val = 0.90).",
        val_summary="Val F1 0.3806 · Val IoU 0.2350 (Epoch 21)",
        test_summary="Test F1 0.3558 · Test IoU 0.2164 · Recall 0.8226 (815 ảnh VN)",
    ),
}
