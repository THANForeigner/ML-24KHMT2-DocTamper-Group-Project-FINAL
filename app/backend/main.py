"""FastAPI backend for the DocTamper Vietnamese Document Forgery Detection web app."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from io import BytesIO
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from doctamper.config import (  # noqa: E402
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    BACKBONE_FILES,
    CHECKPOINTS,
    DEFAULT_CATNET_UPSTREAM_DIR,
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_PSCC_UPSTREAM_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_UPSTREAM_DIR,
    MAX_DIMENSION,
    MAX_FILE_SIZE_BYTES,
    MIN_DIMENSION,
    TILE_SIZE,
    TILE_STRIDE,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO_URL,
)
from doctamper.experiments import EXPERIMENTS_DATA  # noqa: E402
from doctamper.inference import inspect_document  # noqa: E402
from doctamper.model import (  # noqa: E402
    ModelNotReadyError,
    compute_sha256,
    get_runtime_diagnostics,
    inspect_checkpoint_status,
    resolve_backbone_path,
    resolve_checkpoint_path,
)
from doctamper.models.registry import list_registered_models  # noqa: E402
from doctamper.preprocessing import (  # noqa: E402
    InputValidationError,
    validate_upload_metadata,
)

logger = logging.getLogger(__name__)

FRONTEND_DIST_DIR = REPO_ROOT / "app" / "frontend" / "dist"
THRESHOLD_MIN = 0.10
THRESHOLD_MAX = 0.90
ALPHA_MIN = 0.20
ALPHA_MAX = 0.85
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# Serialize inspect_document calls across threadpool workers because upstream DTD
# model initialization temporarily switches process CWD to locate backbone files.
_INFERENCE_LOCK = threading.Lock()


def _display_path(raw: str | Path, checkpoints_dir: Path, upstream_dir: Path) -> str:
    """Convert host filesystem paths into safe, repo-relative display paths."""
    path = Path(raw).resolve()
    repo_root = REPO_ROOT.resolve()
    ckpt_root = checkpoints_dir.resolve()
    up_root = upstream_dir.resolve()

    if path == ckpt_root:
        return "checkpoints/"
    if path.is_relative_to(ckpt_root):
        return f"checkpoints/{path.relative_to(ckpt_root).as_posix()}"
    if path == up_root:
        return "external/DocTamper"
    if path.is_relative_to(up_root):
        return f"external/DocTamper/{path.relative_to(up_root).as_posix()}"
    if path.is_relative_to(repo_root):
        return path.relative_to(repo_root).as_posix()
    return path.name


def _sanitize_text_paths(text: str, checkpoints_dir: Path, upstream_dir: Path) -> str:
    """Strip absolute host prefixes from error or missing-requirement messages."""
    sanitized = text
    for raw_root, label in (
        (str(checkpoints_dir.resolve()), "checkpoints"),
        (str(checkpoints_dir), "checkpoints"),
        (str(upstream_dir.resolve()), "external/DocTamper"),
        (str(upstream_dir), "external/DocTamper"),
        (str(DEFAULT_CATNET_UPSTREAM_DIR.resolve()), "external/CAT-Net"),
        (str(DEFAULT_CATNET_UPSTREAM_DIR), "external/CAT-Net"),
        (str(DEFAULT_PSCC_UPSTREAM_DIR.resolve()), "external/PSCC-Net"),
        (str(DEFAULT_PSCC_UPSTREAM_DIR), "external/PSCC-Net"),
        (str(REPO_ROOT.resolve()), "."),
    ):
        if raw_root and raw_root in sanitized:
            sanitized = sanitized.replace(raw_root, label)
    return sanitized


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return compute_sha256(str(path), stat.st_mtime_ns, stat.st_size)


def _preflight_image_header(raw_bytes: bytes) -> None:
    """Validate format and dimensions from image headers before full pixel decode."""
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
    except Image.DecompressionBombError as exc:
        raise InputValidationError(
            f"Kích thước ảnh vượt quá giới hạn giải mã an toàn (tối đa {MAX_DIMENSION}×{MAX_DIMENSION} px)."
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputValidationError(
            "Không thể giải mã tệp ảnh. Vui lòng kiểm tra tệp không bị hỏng và đúng định dạng JPG/PNG/WEBP."
        ) from exc

    if fmt not in ALLOWED_PIL_FORMATS:
        raise InputValidationError(
            f"Định dạng ảnh giải mã được ({fmt or 'không xác định'}) không nằm trong danh sách hỗ trợ: JPG, PNG, WEBP."
        )
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise InputValidationError(
            f"Kích thước ảnh quá nhỏ ({width}×{height}). Yêu cầu tối thiểu {MIN_DIMENSION}×{MIN_DIMENSION} px."
        )
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise InputValidationError(
            f"Kích thước ảnh quá lớn ({width}×{height}). Giới hạn tối đa {MAX_DIMENSION}×{MAX_DIMENSION} px."
        )


def _check_present_weight_hashes(
    checkpoint_id: str,
    checkpoints_dir: Path,
    upstream_dir: Path,
) -> list[str]:
    """Verify SHA-256 of any present backbone (DTD) or checkpoint before torch.load."""
    mismatches: list[str] = []
    spec = CHECKPOINTS[checkpoint_id]

    if spec.model_id == "dtd":
        for bname, meta in BACKBONE_FILES.items():
            bpath, present = resolve_backbone_path(bname, checkpoints_dir=checkpoints_dir)
            expected = meta.get("sha256")
            if present and expected:
                actual = _file_sha256(bpath)
                if actual != expected:
                    disp = _display_path(bpath, checkpoints_dir, upstream_dir)
                    mismatches.append(
                        f"Sai mã kiểm tra SHA-256 backbone: {disp} "
                        f"(nhận {(actual or '')[:12]}…, kỳ vọng {expected[:12]}…)"
                    )

    ckpt_path, ckpt_present = resolve_checkpoint_path(spec, checkpoints_dir=checkpoints_dir)
    if ckpt_present and spec.expected_sha256:
        actual = _file_sha256(ckpt_path)
        if actual != spec.expected_sha256:
            disp = _display_path(ckpt_path, checkpoints_dir, upstream_dir)
            mismatches.append(
                f"Sai mã kiểm tra SHA-256 checkpoint: {disp} "
                f"(nhận {(actual or '')[:12]}…, kỳ vọng {spec.expected_sha256[:12]}…)"
            )
    return mismatches


def _build_status_snapshot(
    checkpoints_dir: Path,
    upstream_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute per-model diagnostics with SHA-256 verification and relative paths."""
    raw_diag = get_runtime_diagnostics(
        checkpoints_dir=checkpoints_dir,
        upstream_dir=upstream_dir,
    )

    sanitized_backbones: dict[str, dict[str, Any]] = {}
    for bname, binfo in raw_diag["backbones"].items():
        bpath = Path(binfo["path"])
        present = bool(binfo["present"])
        expected_sha = binfo.get("expected_sha256")
        actual_sha = _file_sha256(bpath) if present else None
        sha_ok: bool | None = (
            (actual_sha == expected_sha) if (present and expected_sha) else None
        )
        display_bpath = _display_path(bpath, checkpoints_dir, upstream_dir)
        sanitized_backbones[bname] = {
            **binfo,
            "path": display_bpath,
            "sha256": actual_sha,
            "sha256_verified": sha_ok,
        }

    diagnostics = {
        **raw_diag,
        "checkpoints_dir": _display_path(checkpoints_dir, checkpoints_dir, upstream_dir),
        "upstream_dir": _display_path(upstream_dir, checkpoints_dir, upstream_dir),
        "backbones": sanitized_backbones,
        "registered_models": list_registered_models(),
    }

    statuses: list[dict[str, Any]] = []
    for spec in CHECKPOINTS.values():
        st = inspect_checkpoint_status(
            spec,
            checkpoints_dir=checkpoints_dir,
            upstream_dir=upstream_dir,
            diag=raw_diag,
        )
        status_dict = st.to_dict()
        status_dict["checkpoint_path"] = _display_path(
            st.checkpoint_path, checkpoints_dir, upstream_dir
        )
        status_dict["missing_requirements"] = [
            _sanitize_text_paths(item, checkpoints_dir, upstream_dir)
            for item in st.missing_requirements
        ]
        statuses.append(status_dict)

    return statuses, diagnostics


def _run_locked_inspect(**kwargs: Any) -> Any:
    with _INFERENCE_LOCK:
        return inspect_document(**kwargs)


def create_app(
    checkpoints_dir: Path | None = None,
    upstream_dir: Path | None = None,
    results_dir: Path | None = None,
) -> FastAPI:
    """Create the FastAPI app with configurable paths for testing and deployment."""
    resolved_ckpt_dir = checkpoints_dir or DEFAULT_CHECKPOINTS_DIR
    resolved_upstream_dir = upstream_dir or DEFAULT_UPSTREAM_DIR
    resolved_results_dir = (results_dir or DEFAULT_RESULTS_DIR).resolve()
    recent_runs: deque[dict[str, Any]] = deque(maxlen=25)
    recent_runs_lock = threading.Lock()

    app = FastAPI(
        title="DTD / VN — Document Forgery Detection API",
        version="0.2.0",
        description=(
            "FastAPI service backed by the standardized ForgeryModelAdapter registry "
            "(DTD run_01_dtd_cltd_weighted) for Vietnamese document forgery inspection "
            "and verified experimental benchmark exploration."
        ),
    )

    cors_origins = os.environ.get(
        "DOCTAMPER_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
    ).split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in cors_origins if origin.strip()],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        statuses, diagnostics = _build_status_snapshot(
            checkpoints_dir=resolved_ckpt_dir,
            upstream_dir=resolved_upstream_dir,
        )
        ready_count = sum(1 for item in statuses if item["ready"])

        with recent_runs_lock:
            runs_snapshot = list(recent_runs)
        latencies = [run["total_ms"] for run in runs_snapshot]
        telemetry = {
            "runs_recorded": len(runs_snapshot),
            "avg_total_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "recent_runs": runs_snapshot,
        }

        return {
            "ready_checkpoints": ready_count,
            "total_checkpoints": len(statuses),
            "checkpoints": statuses,
            "runtime": diagnostics,
            "input_contract": {
                "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
                "allowed_mime_types": sorted(ALLOWED_MIME_TYPES),
                "max_file_size_bytes": MAX_FILE_SIZE_BYTES,
                "max_file_size_mb": round(MAX_FILE_SIZE_BYTES / (1024 * 1024), 1),
                "min_dimension": MIN_DIMENSION,
                "max_dimension": MAX_DIMENSION,
                "tile_size": TILE_SIZE,
                "tile_stride": TILE_STRIDE,
                "threshold_min": THRESHOLD_MIN,
                "threshold_max": THRESHOLD_MAX,
                "overlay_alpha_min": ALPHA_MIN,
                "overlay_alpha_max": ALPHA_MAX,
            },
            "telemetry": telemetry,
        }

    @app.get("/api/experiments")
    def experiments() -> dict[str, Any]:
        return EXPERIMENTS_DATA

    @app.get("/api/results/{model_id}/{run_id}/figures/{filename}")
    def get_result_figure(model_id: str, run_id: str, filename: str) -> Response:
        """Serve verified PNG evaluation and qualitative figures from results/vietnam/."""
        for segment in (model_id, run_id, filename):
            if not _SAFE_SLUG_RE.match(segment) or ".." in segment:
                raise HTTPException(status_code=404, detail="Figure not found.")
        if not filename.lower().endswith(".png"):
            raise HTTPException(status_code=404, detail="Figure not found.")

        vietnam_root = (resolved_results_dir / "vietnam").resolve()
        candidate = (vietnam_root / model_id / run_id / "figures" / filename).resolve()
        if not candidate.is_relative_to(vietnam_root) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Figure not found.")

        return FileResponse(
            candidate,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.post("/api/inspect")
    async def inspect(
        file: UploadFile = File(...),
        checkpoint_id: str = Form("dtd_vn_finetuned"),
        threshold: float = Form(0.5),
        overlay_alpha: float = Form(0.55),
    ) -> JSONResponse:
        if checkpoint_id not in CHECKPOINTS:
            raise HTTPException(
                status_code=400,
                detail=f"Checkpoint '{checkpoint_id}' không hợp lệ. Chọn một trong: {', '.join(CHECKPOINTS)}.",
            )
        if not math.isfinite(threshold) or not THRESHOLD_MIN <= threshold <= THRESHOLD_MAX:
            raise HTTPException(
                status_code=400,
                detail=f"Ngưỡng xác suất (threshold) phải nằm trong khoảng {THRESHOLD_MIN:.2f} đến {THRESHOLD_MAX:.2f}.",
            )
        if not math.isfinite(overlay_alpha) or not ALPHA_MIN <= overlay_alpha <= ALPHA_MAX:
            raise HTTPException(
                status_code=400,
                detail=f"Độ mờ lớp phủ (overlay_alpha) phải nằm trong khoảng {ALPHA_MIN:.2f} đến {ALPHA_MAX:.2f}.",
            )

        # Read at most MAX_FILE_SIZE_BYTES + 1 to fail fast without exhausting memory
        raw_bytes = await file.read(MAX_FILE_SIZE_BYTES + 1)
        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
            raise HTTPException(
                status_code=400,
                detail=f"Dung lượng tệp vượt quá giới hạn {max_mb} MB.",
            )

        try:
            validate_upload_metadata(file.filename, file.content_type, raw_bytes)
            _preflight_image_header(raw_bytes)
        except InputValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Enforce SHA-256 verification for present weights before torch.load(..., weights_only=False)
        hash_mismatches = _check_present_weight_hashes(
            checkpoint_id, resolved_ckpt_dir, resolved_upstream_dir
        )
        if hash_mismatches:
            return JSONResponse(
                status_code=503,
                content={
                    "error": "model_not_ready",
                    "detail": (
                        f"Trọng số của checkpoint '{CHECKPOINTS[checkpoint_id].name}' "
                        "không khớp mã kiểm tra SHA-256 dự kiến; từ chối nạp mô hình."
                    ),
                    "checkpoint_id": checkpoint_id,
                    "missing_requirements": hash_mismatches,
                },
            )

        try:
            result = await run_in_threadpool(
                _run_locked_inspect,
                raw_bytes=raw_bytes,
                checkpoint_id=checkpoint_id,
                filename=file.filename,
                content_type=file.content_type,
                threshold=threshold,
                overlay_alpha=overlay_alpha,
                checkpoints_dir=resolved_ckpt_dir,
                upstream_dir=resolved_upstream_dir,
            )
        except InputValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ModelNotReadyError as exc:
            sanitized_missing = [
                _sanitize_text_paths(item, resolved_ckpt_dir, resolved_upstream_dir)
                for item in exc.missing_items
            ]
            return JSONResponse(
                status_code=503,
                content={
                    "error": "model_not_ready",
                    "detail": _sanitize_text_paths(
                        str(exc), resolved_ckpt_dir, resolved_upstream_dir
                    ),
                    "checkpoint_id": checkpoint_id,
                    "missing_requirements": sanitized_missing,
                },
            )
        except Exception as exc:  # pragma: no cover - unexpected runtime safeguard
            logger.exception("Unexpected error during DTD inference for checkpoint %s", checkpoint_id)
            raise HTTPException(
                status_code=500,
                detail="Đã xảy ra lỗi nội bộ khi chạy suy luận DTD. Vui lòng kiểm tra nhật ký máy chủ.",
            ) from exc

        with recent_runs_lock:
            recent_runs.appendleft(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model_id": result.model_id,
                    "run_id": result.run_id,
                    "checkpoint_id": result.checkpoint_id,
                    "device": result.device,
                    "resolution": f"{result.width}x{result.height}",
                    "tiles": result.tiles_evaluated,
                    "dct_source": result.dct_source,
                    "total_ms": result.total_ms,
                    "suspected_area_percent": result.suspected_area_percent,
                }
            )
        return JSONResponse(status_code=200, content=result.to_dict())

    if FRONTEND_DIST_DIR.is_dir():
        dist_root = FRONTEND_DIST_DIR.resolve()
        assets_dir = dist_root / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}", response_model=None)
        def serve_spa(full_path: str) -> Response:
            if "\x00" in full_path:
                raise HTTPException(status_code=404, detail="Resource not found.")
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            if full_path == "favicon.ico":
                return Response(status_code=204)
            if full_path:
                try:
                    candidate = (dist_root / full_path).resolve()
                except (OSError, ValueError) as exc:
                    raise HTTPException(status_code=404, detail="Resource not found.") from exc
                if not candidate.is_relative_to(dist_root):
                    raise HTTPException(status_code=404, detail="Resource not found.")
                if candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(dist_root / "index.html")

    else:

        @app.get("/{full_path:path}", response_class=HTMLResponse)
        def frontend_not_built(full_path: str) -> Response:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            if full_path == "favicon.ico":
                return Response(status_code=204)
            return HTMLResponse(
                status_code=503,
                content=(
                    "<!doctype html><meta charset='utf-8'><title>Giao diện chưa được build</title>"
                    "<h1>Giao diện web chưa được build</h1>"
                    "<p>Chạy <code>cd app/frontend &amp;&amp; npm install &amp;&amp; npm run build</code> "
                    "rồi khởi động lại máy chủ. API vẫn hoạt động tại <code>/api/status</code>.</p>"
                ),
            )

    return app


app = create_app()
