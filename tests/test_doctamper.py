"""Tests for shared DocTamper preprocessing, DTDAdapter registry, official results, and FastAPI endpoints."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import sys
from typing import Any, Optional, Tuple

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.backend.main import create_app
from doctamper import inference as inference_mod
from doctamper.config import CHECKPOINTS, MAX_FILE_SIZE_BYTES, OFFICIAL_DTD_RUN_DIR
from doctamper.experiments import EXPERIMENTS_DATA
from doctamper.inference import render_forensic_visuals
from doctamper.model import CheckpointStatus
from doctamper.models import (
    DTDAdapter,
    ForgeryModelAdapter,
    clear_adapter_cache,
    get_adapter_class,
    list_registered_models,
)
from doctamper.preprocessing import (
    InputValidationError,
    compute_tile_origins,
    decode_and_validate_image,
    normalize_rgb_chw,
    pad_to_min_tile,
    validate_upload_metadata,
)


def _make_image_bytes(width: int = 128, height: int = 128, fmt: str = "JPEG") -> bytes:
    img = Image.fromarray(np.full((height, width, 3), 200, dtype=np.uint8), mode="RGB")
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_validate_upload_metadata_rejects_empty_oversized_and_bad_ext() -> None:
    with pytest.raises(InputValidationError, match="rỗng"):
        validate_upload_metadata("doc.jpg", "image/jpeg", b"")

    with pytest.raises(InputValidationError, match="vượt quá giới hạn"):
        validate_upload_metadata("doc.jpg", "image/jpeg", b"x" * (MAX_FILE_SIZE_BYTES + 1))

    with pytest.raises(InputValidationError, match="Định dạng"):
        validate_upload_metadata("doc.pdf", "application/pdf", b"%PDF-1.7")


def test_decode_and_validate_image_dimensions_and_corrupt_bytes() -> None:
    small = _make_image_bytes(16, 16, "PNG")
    with pytest.raises(InputValidationError, match="quá nhỏ"):
        decode_and_validate_image(small)

    with pytest.raises(InputValidationError, match="Không thể giải mã"):
        decode_and_validate_image(b"not-a-valid-image-payload")

    valid = _make_image_bytes(256, 192, "JPEG")
    img, fmt = decode_and_validate_image(valid)
    assert fmt == "JPEG"
    assert img.size == (256, 192)


def test_tiling_and_padding_and_normalization_cover_every_pixel() -> None:
    for length in (32, 256, 512, 513, 700, 900, 1024, 2048):
        eff_len = max(length, 512)
        origins = compute_tile_origins(eff_len, tile_size=512, stride=384)
        covered = np.zeros(eff_len, dtype=np.int32)
        for o in origins:
            assert 0 <= o <= eff_len - 512
            covered[o : o + 512] += 1
        assert int(covered.min()) >= 1

    rgb = np.zeros((200, 300, 3), dtype=np.uint8)
    dct = np.ones((208, 304), dtype=np.int64)
    rgb_pad, dct_pad = pad_to_min_tile(rgb, dct, tile_size=512)
    assert rgb_pad.shape == (512, 512, 3)
    assert dct_pad.shape == (512, 512)

    chw = normalize_rgb_chw(rgb_pad)
    assert chw.shape == (3, 512, 512)
    assert chw.dtype == np.float32


def test_render_forensic_visuals_returns_valid_pngs_with_exact_dims() -> None:
    rgb = np.full((80, 96, 3), 240, dtype=np.uint8)
    prob = np.zeros((80, 96), dtype=np.float32)
    prob[20:60, 24:72] = 0.85

    orig_b64, overlay_b64, heatmap_b64, mask_b64 = render_forensic_visuals(
        rgb, prob, threshold=0.5, overlay_alpha=0.55
    )
    for b64 in (orig_b64, overlay_b64, heatmap_b64, mask_b64):
        decoded = Image.open(BytesIO(base64.b64decode(b64)))
        assert decoded.size == (96, 80)


def test_dtd_adapter_registered_and_subclasses_protocol_base() -> None:
    clear_adapter_cache()
    assert "dtd" in list_registered_models()
    cls = get_adapter_class("dtd")
    assert cls is DTDAdapter
    assert issubclass(DTDAdapter, ForgeryModelAdapter)
    adapter = DTDAdapter()
    assert adapter.model_id == "dtd"
    with pytest.raises(RuntimeError, match="Model not loaded"):
        adapter.predict_proba(b"abc")


def test_experiments_data_matches_official_run_and_repro_notebook() -> None:
    assert OFFICIAL_DTD_RUN_DIR.is_dir()
    assert EXPERIMENTS_DATA["run_metadata"]["run_id"] == "run_01_dtd_cltd_weighted"
    assert EXPERIMENTS_DATA["run_metadata"]["status"] == "completed"
    assert EXPERIMENTS_DATA["run_metadata"]["best_epoch"] == 21
    assert EXPERIMENTS_DATA["run_metadata"]["best_checkpoint_sha256"] == CHECKPOINTS["dtd_vn_finetuned"].expected_sha256

    assert EXPERIMENTS_DATA["dataset_vn"]["total_triplets"] == 4607
    assert len(EXPERIMENTS_DATA["vn_training_history"]) == 30
    assert EXPERIMENTS_DATA["vn_comparison"][0]["finetuned"]["f1"] == pytest.approx(0.6835, abs=1e-4)
    assert EXPERIMENTS_DATA["vn_comparison"][0]["finetuned"]["iou"] == pytest.approx(0.5192, abs=1e-4)
    assert EXPERIMENTS_DATA["vn_clean_fpr"]["image_level_fpr_percent_gt_01pct"] == pytest.approx(9.94, abs=0.01)
    assert EXPERIMENTS_DATA["vn_clean_fpr"]["pretrained"]["image_level_fpr_percent_gt_01pct"] == pytest.approx(12.52, abs=0.01)
    assert EXPERIMENTS_DATA["image_level_metrics"][0]["auroc"] == pytest.approx(0.8208, abs=1e-4)
    assert EXPERIMENTS_DATA["inference_benchmark"]["e2e_mean_ms"] == pytest.approx(93.66, abs=0.05)
    assert len(EXPERIMENTS_DATA["smoke_tests"]["model"]) == 7
    assert len(EXPERIMENTS_DATA["smoke_tests"]["application"]) == 6
    assert len(EXPERIMENTS_DATA["figures"]) == 11
    assert len(EXPERIMENTS_DATA["swin_uper_figures"]) == 8

    multi = EXPERIMENTS_DATA["multi_model_comparison"]
    assert multi["test_images"] == 815
    assert len(multi["models"]) == 6
    by_id = {m["checkpoint_id"]: m for m in multi["models"]}
    assert set(by_id) == set(CHECKPOINTS)
    assert by_id["dtd_vn_finetuned"]["test"]["all"]["f1"] == pytest.approx(0.6835, abs=1e-4)
    assert by_id["swin_uper_vn_finetuned"]["test"]["generation"]["f1"] == pytest.approx(0.8601, abs=1e-4)
    assert by_id["catnet_vn_finetuned"]["test"]["all"]["f1"] == pytest.approx(0.5486, abs=1e-4)
    assert by_id["dtd_pretrained"]["test"]["all"]["f1"] == pytest.approx(0.3900, abs=1e-4)
    assert by_id["pscc_net_vn_finetuned"]["test"]["all"]["f1"] == pytest.approx(0.3558, abs=1e-4)
    assert by_id["mvss_net_vn_finetuned"]["status"] == "completed"
    assert by_id["mvss_net_vn_finetuned"]["run_id"] == "run_01_mvssnet_weighted"
    assert by_id["mvss_net_vn_finetuned"]["test"]["all"]["f1"] == pytest.approx(0.5364, abs=1e-4)
    assert by_id["mvss_net_vn_finetuned"]["test"]["generation"]["f1"] == pytest.approx(0.7155, abs=1e-4)
    assert by_id["mvss_net_vn_finetuned"]["robustness"]["q75_retention"] == pytest.approx(0.9627, abs=1e-4)
    assert by_id["mvss_net_vn_finetuned"]["benchmark"]["e2e_mean_ms"] == pytest.approx(98.87, abs=0.05)
    assert by_id["mvss_net_vn_finetuned"]["val"]["val_f1"] == pytest.approx(0.6385, abs=1e-4)

    assert len(EXPERIMENTS_DATA["reproduction_cvpr2023"]["table3"]) == 3
    assert len(EXPERIMENTS_DATA["reproduction_cvpr2023"]["table5"]) == 6
    assert len(EXPERIMENTS_DATA["reproduction_cvpr2023"]["table7"]) == 12

    repro_nb = json.loads((REPO_ROOT / "notebooks" / "recreate_dtd.ipynb").read_text())
    repro_text = json.dumps(repro_nb)
    assert "0.828728" in repro_text
    assert "0.893784" in repro_text


def test_fastapi_status_experiments_figures_and_inspect_guards(tmp_path: Path) -> None:
    app = create_app(
        checkpoints_dir=tmp_path / "empty_ckpts",
        upstream_dir=tmp_path / "missing_upstream",
    )
    client = TestClient(app)

    assert client.get("/api/health").json() == {"status": "ok"}

    status_resp = client.get("/api/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["ready_checkpoints"] == 0
    assert status_data["total_checkpoints"] == len(CHECKPOINTS)
    assert len(status_data["checkpoints"]) == len(CHECKPOINTS)
    assert set(status_data["runtime"]["registered_models"]) >= {
        "catnet",
        "dtd",
        "mvss_net",
        "pscc_net",
        "swin_uper",
    }
    ft_ckpt = next(c for c in status_data["checkpoints"] if c["id"] == "dtd_vn_finetuned")
    assert ft_ckpt["model_id"] == "dtd"
    assert ft_ckpt["run_id"] == "run_01_dtd_cltd_weighted"
    assert ft_ckpt["recommended_threshold"] == pytest.approx(0.30)
    # Per-model readiness: Swin-UPer and MVSS-Net must not require DTD backbone files
    swin_ckpt = next(c for c in status_data["checkpoints"] if c["id"] == "swin_uper_vn_finetuned")
    mvss_ckpt = next(c for c in status_data["checkpoints"] if c["id"] == "mvss_net_vn_finetuned")
    assert not any("vph_imagenet" in m for m in swin_ckpt["missing_requirements"])
    assert not any("vph_imagenet" in m for m in mvss_ckpt["missing_requirements"])
    assert status_data["input_contract"]["max_file_size_mb"] == 10.0

    exp_resp = client.get("/api/experiments")
    assert exp_resp.status_code == 200
    exp_json = exp_resp.json()
    assert exp_json["vn_comparison"][0]["finetuned"]["f1"] == pytest.approx(0.6835, abs=1e-4)

    # Real figure endpoint serves PNGs for both DTD and Swin-UPer and blocks traversal/non-PNGs
    fig_url = exp_json["figures"][0]["url"]
    fig_resp = client.get(fig_url)
    assert fig_resp.status_code == 200
    assert fig_resp.headers["content-type"] == "image/png"
    assert fig_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    swin_fig_url = exp_json["swin_uper_figures"][0]["url"]
    swin_fig_resp = client.get(swin_fig_url)
    assert swin_fig_resp.status_code == 200
    assert swin_fig_resp.headers["content-type"] == "image/png"
    assert swin_fig_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    assert client.get("/api/results/dtd/run_01_dtd_cltd_weighted/figures/nonexistent.png").status_code == 404
    assert client.get("/api/results/dtd/run_01_dtd_cltd_weighted/figures/..%2fmodel_config.json").status_code == 404
    assert client.get("/api/results/dtd/run_01_dtd_cltd_weighted/figures/model_config.json").status_code == 404

    # Invalid file extension returns 400 even when weights are missing
    bad_resp = client.post(
        "/api/inspect",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"checkpoint_id": "dtd_vn_finetuned"},
    )
    assert bad_resp.status_code == 400

    # Corrupt image bytes return 400
    corrupt_resp = client.post(
        "/api/inspect",
        files={"file": ("broken.jpg", b"not-a-jpeg", "image/jpeg")},
        data={"checkpoint_id": "dtd_vn_finetuned"},
    )
    assert corrupt_resp.status_code == 400

    # Valid JPEG with missing weights returns honest 503 with missing requirements (no fake mask)
    jpg_bytes = _make_image_bytes(128, 128, "JPEG")
    not_ready_resp = client.post(
        "/api/inspect",
        files={"file": ("sample.jpg", jpg_bytes, "image/jpeg")},
        data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.50", "overlay_alpha": "0.55"},
    )
    assert not_ready_resp.status_code == 503
    body = not_ready_resp.json()
    assert body["error"] == "model_not_ready"
    assert len(body["missing_requirements"]) > 0


def test_fastapi_active_adapter_seam_and_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full /api/inspect -> ForgeryModelAdapter -> visuals -> telemetry pipeline."""
    spec = CHECKPOINTS["dtd_vn_finetuned"]
    fake_status = CheckpointStatus(
        id=spec.id,
        model_id=spec.model_id,
        run_id=spec.run_id,
        name=spec.name,
        short_name=spec.short_name,
        filename=spec.filename,
        description=spec.description,
        training_domain=spec.training_domain,
        recommended_threshold=spec.recommended_threshold,
        common_threshold=spec.common_threshold,
        selection_note=spec.selection_note,
        val_summary=spec.val_summary,
        test_summary=spec.test_summary,
        ready=True,
        checkpoint_present=True,
        checkpoint_path=str(tmp_path / spec.filename),
        checkpoint_sha256=spec.expected_sha256,
        expected_sha256=spec.expected_sha256,
        sha256_verified=True,
        missing_requirements=[],
    )

    class _FakeDTDAdapter(ForgeryModelAdapter):
        model_id = "dtd"

        def load(self, checkpoint_path: str | Path, device: str = "cpu") -> "_FakeDTDAdapter":
            return self

        def predict_proba(self, image_bytes: bytes) -> np.ndarray:
            with Image.open(BytesIO(image_bytes)) as im:
                w, h = im.size
            prob = np.zeros((h, w), dtype=np.float32)
            prob[: h // 2, : w // 2] = 0.9
            return prob

        def predict_with_metadata(self, image_bytes: bytes) -> Tuple[np.ndarray, dict[str, Any]]:
            with Image.open(BytesIO(image_bytes)) as im:
                fmt = (im.format or "").upper()
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            h, w = rgb.shape[:2]
            prob = np.zeros((h, w), dtype=np.float32)
            prob[: h // 2, : w // 2] = 0.9
            is_jpeg = fmt == "JPEG"
            return prob, {
                "rgb": rgb,
                "dct_policy": "native_jpeg" if is_jpeg else "non_jpeg_reencoded_qf100",
                "warning": None if is_jpeg else "PNG re-encoded to JPEG QF=100.",
                "tiles_evaluated": 1,
                "preprocess_ms": 2.5,
                "model_ms": 12.0,
            }

    def fake_load_adapter(checkpoint_id: str, **_kwargs):
        assert checkpoint_id == "dtd_vn_finetuned"
        return _FakeDTDAdapter(), fake_status, "cpu"

    monkeypatch.setattr(inference_mod, "load_dtd_adapter", fake_load_adapter)

    app = create_app(checkpoints_dir=tmp_path, upstream_dir=tmp_path)
    client = TestClient(app)

    jpg_bytes = _make_image_bytes(512, 512, "JPEG")
    resp = client.post(
        "/api/inspect",
        files={"file": ("invoice.jpg", jpg_bytes, "image/jpeg")},
        data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.50", "overlay_alpha": "0.60"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_id"] == "dtd"
    assert data["run_id"] == "run_01_dtd_cltd_weighted"
    assert data["checkpoint_id"] == "dtd_vn_finetuned"
    assert data["dct_source"] == "native_jpeg"
    assert data["warning"] is None
    assert data["suspected_area_percent"] == pytest.approx(25.0, abs=0.01)
    assert data["max_probability"] == pytest.approx(0.9, abs=0.01)
    assert data["flag_above_01pct"] is True
    assert data["total_ms"] >= 0.0
    assert Image.open(BytesIO(base64.b64decode(data["mask_png_b64"]))).size == (512, 512)

    # PNG upload surfaces QF=100 policy & adapter warning
    png_bytes = _make_image_bytes(512, 512, "PNG")
    png_resp = client.post(
        "/api/inspect",
        files={"file": ("scan.png", png_bytes, "image/png")},
        data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.30", "overlay_alpha": "0.55"},
    )
    assert png_resp.status_code == 200
    png_data = png_resp.json()
    assert png_data["dct_source"] == "non_jpeg_reencoded_qf100"
    assert png_data["warning"] is not None

    # Verify telemetry recorded both live runs
    status_after = client.get("/api/status").json()
    assert status_after["telemetry"]["runs_recorded"] == 2
    assert status_after["telemetry"]["avg_total_ms"] is not None


def test_fastapi_security_hardening_and_sha256_enforcement(tmp_path: Path) -> None:
    """Verify path-traversal blocking, /api 404, relative paths, fast header rejection, and SHA-256 gate."""
    ckpts = tmp_path / "ckpts"
    (ckpts / "dtd" / "run_01_dtd_cltd_weighted").mkdir(parents=True)
    upstream = tmp_path / "upstream"
    (upstream / "models").mkdir(parents=True)
    (upstream / "models" / "dtd.py").write_text("# stub")

    # Tampered checkpoints and backbones must fail SHA-256 verification and never become ready
    (ckpts / "dtd" / "run_01_dtd_cltd_weighted" / "best.pth").write_bytes(b"tampered-best")
    (ckpts / "dtd_doctamper.pth").write_bytes(b"tampered-checkpoint")
    (ckpts / "vph_imagenet.pt").write_bytes(b"tampered-vph")
    (ckpts / "swin_imagenet.pt").write_bytes(b"tampered-swin")

    app = create_app(checkpoints_dir=ckpts, upstream_dir=upstream)
    client = TestClient(app)

    # 1. Path traversal & null-byte paths blocked
    for bad_path in (
        "/..%2fpackage.json",
        "/%2e%2e/package.json",
        "/..%2f..%2fbackend%2fmain.py",
        "/api",
        "/%00",
        "/foo%00bar",
    ):
        resp = client.get(bad_path)
        assert resp.status_code == 404, f"{bad_path} returned {resp.status_code}"

    # 1b. Oversized upload returns clean 400 without misleading truncated "(10.00 MB)"
    oversized_resp = client.post(
        "/api/inspect",
        files={"file": ("huge.jpg", b"x" * (MAX_FILE_SIZE_BYTES + 2048), "image/jpeg")},
        data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.50", "overlay_alpha": "0.55"},
    )
    assert oversized_resp.status_code == 400
    assert "(10.00 MB)" not in oversized_resp.json()["detail"]

    # 2. /api/status hides host paths and flags tampered SHA-256 for BOTH finetuned and pretrained
    st = client.get("/api/status").json()
    assert str(tmp_path) not in json.dumps(st)
    assert st["runtime"]["checkpoints_dir"] == "checkpoints/"
    assert st["runtime"]["upstream_dir"] == "external/DocTamper"
    assert st["runtime"]["backbones"]["vph_imagenet.pt"]["sha256_verified"] is False
    for ckpt_id in ("dtd_vn_finetuned", "dtd_pretrained"):
        entry = next(c for c in st["checkpoints"] if c["id"] == ckpt_id)
        assert entry["ready"] is False
        assert entry["sha256_verified"] is False
        assert any("SHA-256" in m for m in entry["missing_requirements"])

    # 3. /api/inspect refuses tampered weights with HTTP 503 before torch.load
    jpg_bytes = _make_image_bytes(128, 128, "JPEG")
    for ckpt_id in ("dtd_vn_finetuned", "dtd_pretrained"):
        tampered_resp = client.post(
            "/api/inspect",
            files={"file": ("sample.jpg", jpg_bytes, "image/jpeg")},
            data={"checkpoint_id": ckpt_id, "threshold": "0.50", "overlay_alpha": "0.55"},
        )
        assert tampered_resp.status_code == 503
        assert any("SHA-256" in m for m in tampered_resp.json()["missing_requirements"])

    # 4. Aligned slider bounds [0.10, 0.90] and [0.20, 0.85]
    assert (
        client.post(
            "/api/inspect",
            files={"file": ("sample.jpg", jpg_bytes, "image/jpeg")},
            data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.09", "overlay_alpha": "0.55"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/inspect",
            files={"file": ("sample.jpg", jpg_bytes, "image/jpeg")},
            data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.50", "overlay_alpha": "0.86"},
        ).status_code
        == 400
    )

    # 5. Oversized 9000x9000 PNG rejected fast from header without full pixel decode
    import time

    big_buf = BytesIO()
    Image.new("L", (9000, 9000), 255).save(big_buf, format="PNG")
    t0 = time.perf_counter()
    big_resp = client.post(
        "/api/inspect",
        files={"file": ("huge.png", big_buf.getvalue(), "image/png")},
        data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.50", "overlay_alpha": "0.55"},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert big_resp.status_code == 400
    assert "9000" in big_resp.json()["detail"]
    assert elapsed_ms < 100, f"Expected fast header rejection, took {elapsed_ms:.1f} ms"


def test_missing_frontend_build_returns_readable_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.backend.main as main_mod

    monkeypatch.setattr(main_mod, "FRONTEND_DIST_DIR", tmp_path / "no_dist")
    client = TestClient(main_mod.create_app(checkpoints_dir=tmp_path, upstream_dir=tmp_path))
    resp = client.get("/")
    assert resp.status_code == 503
    assert "npm run build" in resp.text
    sub = client.get("/inspect")
    assert sub.status_code == 503
    assert "npm run build" in sub.text
    assert client.get("/api/nonexistent").status_code == 404
    assert client.get("/api/health").status_code == 200
