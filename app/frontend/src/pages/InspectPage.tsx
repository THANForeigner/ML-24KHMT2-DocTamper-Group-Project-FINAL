import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { ApiError, runInspection } from "../api";
import {
  DtdPipelineGraphic,
  IconCheck,
  IconCopy,
  IconDownload,
  IconScan,
  IconUpload,
  IconZoom,
} from "../components/Icons";
import { ScrollableBox } from "../components/ScrollableBox";
import {
  applyClientValidationError,
  applySelectCheckpoint,
  applySelectFile,
  applySetOverlayAlpha,
  applySetThreshold,
  applySubmitAbort,
  applySubmitNotReady,
  applySubmitStart,
  applySubmitSuccess,
  applySubmitValidationError,
  canSubmitInspection,
  createInitialInspectionState,
  isInspectionStale,
} from "../state/inspectionState";
import type { CheckpointStatus, InspectionResult, SystemStatus } from "../types";

interface InspectPageProps {
  status: SystemStatus | null;
  statusError?: string | null;
  selectedCheckpointId: string;
  onSelectCheckpointId: (id: string) => void;
  onRefreshStatus: () => void;
  onRetryStatus?: () => void;
}

type ViewerMode = "overlay" | "heatmap" | "mask" | "compare";

const SETUP_SNIPPET = `# 1. Clone upstream DocTamper (commit đã ghim)
git clone https://github.com/qcf-568/DocTamper.git \\
  external/DocTamper
git -C external/DocTamper checkout \\
  2d53389932f72941575adbb595377955d366881c

# 2. Đặt các file trọng số vào checkpoints/
#    checkpoints/vph_imagenet.pt
#    checkpoints/swin_imagenet.pt
#    checkpoints/dtd_doctamper.pth
#    checkpoints/dtd/run_01_dtd_cltd_weighted/best.pth
#      (SHA-256: e431e5711eead01c... hoặc đặt tại checkpoints/best.pth)

# 3. Cài thư viện ML inference (libjpeg-dev + PyTorch/timm/jpegio)
pip install -r app/backend/requirements-ml.txt`;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function downloadBase64Png(b64: string, filename: string) {
  const link = document.createElement("a");
  link.href = `data:image/png;base64,${b64}`;
  link.download = filename;
  link.click();
}

function downloadJsonReport(result: InspectionResult) {
  const payload = {
    model_id: result.model_id ?? "dtd",
    run_id: result.run_id ?? null,
    checkpoint_id: result.checkpoint_id,
    checkpoint_name: result.checkpoint_name,
    checkpoint_file: result.checkpoint_file,
    checkpoint_sha256: result.checkpoint_sha256,
    device: result.device,
    dimensions: { width: result.width, height: result.height },
    source_format: result.source_format,
    dct_source: result.dct_source,
    warning: result.warning ?? null,
    tiles_evaluated: result.tiles_evaluated,
    threshold: result.threshold,
    suspected_pixel_count: result.suspected_pixel_count,
    total_pixel_count: result.total_pixel_count,
    suspected_area_percent: result.suspected_area_percent,
    max_probability: result.max_probability,
    mean_suspected_probability: result.mean_suspected_probability,
    flag_above_01pct: result.flag_above_01pct,
    latency_ms: {
      preprocess: result.preprocess_ms,
      model: result.model_ms,
      render: result.render_ms,
      total: result.total_ms,
    },
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `doctamper_report_${result.checkpoint_id}.json`;
  link.click();
  URL.revokeObjectURL(url);
}

export function InspectPage({
  status,
  statusError,
  selectedCheckpointId,
  onSelectCheckpointId,
  onRefreshStatus,
  onRetryStatus,
}: InspectPageProps) {
  const checkpoints = status?.checkpoints ?? [];
  const activeCkpt: CheckpointStatus | undefined = useMemo(
    () => checkpoints.find((c) => c.id === selectedCheckpointId) ?? checkpoints[0],
    [checkpoints, selectedCheckpointId],
  );

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageDims, setImageDims] = useState<{ w: number; h: number } | null>(null);
  const [previewError, setPreviewError] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const [machine, setMachine] = useState(() =>
    createInitialInspectionState(selectedCheckpointId, activeCkpt?.ready ?? false),
  );

  const [viewerMode, setViewerMode] = useState<ViewerMode>("overlay");
  const [compareSplit, setCompareSplit] = useState<number>(50);
  const [zoomFull, setZoomFull] = useState<boolean>(false);
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");
  const compareContainerRef = useRef<HTMLDivElement | null>(null);
  const draggingCompareRef = useRef(false);

  useEffect(() => {
    setMachine((prev) =>
      applySelectCheckpoint(prev, selectedCheckpointId, activeCkpt?.ready ?? false),
    );
  }, [selectedCheckpointId, activeCkpt?.ready]);

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
    };
  }, []);

  const contract = status?.input_contract;
  const maxBytes = contract?.max_file_size_bytes ?? 10 * 1024 * 1024;
  const maxMb = contract?.max_file_size_mb ?? 10;

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      setImageDims(null);
      setPreviewError(false);
      return;
    }
    let active = true;
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    setImageDims(null);
    setPreviewError(false);
    const img = new Image();
    img.onload = () => {
      if (!active) return;
      setImageDims({ w: img.naturalWidth, h: img.naturalHeight });
      setPreviewError(false);
    };
    img.onerror = () => {
      if (!active) return;
      setImageDims(null);
      setPreviewError(true);
    };
    img.src = url;
    return () => {
      active = false;
      URL.revokeObjectURL(url);
    };
  }, [file]);

  const isStale = isInspectionStale(machine);
  const canSubmit = canSubmitInspection(machine);
  const result = machine.result;

  const isNonJpeg =
    file !== null && file.type !== "image/jpeg" && !/\.jpe?g$/i.test(file.name);
  const usesDctStream =
    !activeCkpt || activeCkpt.model_id === "dtd" || activeCkpt.model_id === "catnet";

  function resetFileInput() {
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  function handleChooseFile(chosen: File | null) {
    if (!chosen) {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
        abortControllerRef.current = null;
      }
      resetFileInput();
      setFile(null);
      setMachine((prev) => applySelectFile(prev.submitting ? applySubmitAbort(prev) : prev, null));
      return;
    }

    const validExt = /\.(jpe?g|png|webp)$/i.test(chosen.name);
    const validMime = ["image/jpeg", "image/png", "image/webp"].includes(chosen.type);
    if (!validExt || (chosen.type !== "" && !validMime)) {
      resetFileInput();
      setMachine((prev) =>
        applyClientValidationError(
          prev,
          "Định dạng không hỗ trợ. Chỉ chấp nhận ảnh JPG, JPEG, PNG hoặc WEBP.",
        ),
      );
      return;
    }
    if (chosen.size > maxBytes) {
      resetFileInput();
      setMachine((prev) =>
        applyClientValidationError(
          prev,
          `Tệp vượt quá giới hạn ${maxMb} MB (${formatBytes(chosen.size)}).`,
        ),
      );
      return;
    }

    const key = `${chosen.name}:${chosen.size}:${chosen.lastModified}`;
    setFile(chosen);
    setMachine((prev) => applySelectFile(prev, key));
  }

  async function handleRunInspection() {
    if (!file) {
      setMachine((prev) =>
        applyClientValidationError(
          prev,
          "Vui lòng chọn một ảnh tài liệu trước khi chạy kiểm định.",
        ),
      );
      return;
    }
    if (!canSubmit) {
      return;
    }

    const submittedCheckpointId = machine.checkpointId;
    const submittedThreshold = machine.threshold;
    const submittedOverlayAlpha = machine.overlayAlpha;
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setMachine((prev) => applySubmitStart(prev));

    try {
      const res = await runInspection({
        file,
        checkpointId: submittedCheckpointId,
        threshold: submittedThreshold,
        overlayAlpha: submittedOverlayAlpha,
        signal: controller.signal,
      });
      if (abortControllerRef.current !== controller || controller.signal.aborted) return;
      setMachine((prev) => {
        if (!prev.submitting || !prev.pendingSignature) return prev;
        return applySubmitSuccess(
          {
            ...prev,
            pendingCheckpointReady: true,
            checkpointReady:
              prev.checkpointId === res.checkpoint_id ? true : prev.checkpointReady,
          },
          res,
        );
      });
      onRefreshStatus();
    } catch (err) {
      if (
        abortControllerRef.current !== controller ||
        controller.signal.aborted ||
        (err instanceof DOMException && err.name === "AbortError")
      ) {
        return;
      }
      if (err instanceof ApiError && err.status === 503) {
        setMachine((prev) => {
          if (!prev.submitting) return prev;
          return applySubmitNotReady(
            {
              ...prev,
              checkpointReady:
                prev.checkpointId === submittedCheckpointId ? false : prev.checkpointReady,
            },
            err.message,
            err.missingRequirements ?? [],
          );
        });
      } else if (err instanceof ApiError) {
        setMachine((prev) => applySubmitValidationError(prev, err.message));
      } else {
        setMachine((prev) =>
          applySubmitValidationError(
            prev,
            "Không thể gửi yêu cầu kiểm định tới máy chủ FastAPI.",
          ),
        );
      }
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  }

  async function handleCopySetup() {
    const showStatus = (next: "copied" | "failed") => {
      setCopyState(next);
      window.setTimeout(() => setCopyState("idle"), next === "copied" ? 1800 : 2200);
    };
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(SETUP_SNIPPET);
        showStatus("copied");
        return;
      }
      throw new Error("Clipboard API unavailable");
    } catch {
      try {
        const ta = document.createElement("textarea");
        ta.value = SETUP_SNIPPET;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand("copy");
        document.body.removeChild(ta);
        showStatus(ok ? "copied" : "failed");
      } catch {
        showStatus("failed");
      }
    }
  }

  function updateCompareFromClientX(clientX: number) {
    const el = compareContainerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.round(Math.min(100, Math.max(0, ((clientX - rect.left) / rect.width) * 100)));
    setCompareSplit(pct);
  }

  function handleComparePointerDown(e: ReactPointerEvent<HTMLDivElement>) {
    draggingCompareRef.current = true;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    updateCompareFromClientX(e.clientX);
  }

  function handleComparePointerMove(e: ReactPointerEvent<HTMLDivElement>) {
    if (!draggingCompareRef.current) return;
    updateCompareFromClientX(e.clientX);
  }

  function handleComparePointerUp(e: ReactPointerEvent<HTMLDivElement>) {
    if (!draggingCompareRef.current) return;
    draggingCompareRef.current = false;
    e.currentTarget.releasePointerCapture?.(e.pointerId);
  }

  const runtimeChecks = useMemo(() => {
    if (!status) return [];
    const items: Array<{ label: string; ok: boolean; detail: string }> = [];
    for (const [pkg, ok] of Object.entries(status.runtime.packages)) {
      items.push({ label: pkg, ok, detail: ok ? "Đã cài" : "Chưa cài" });
    }
    items.push({
      label: "external/DocTamper",
      ok: status.runtime.upstream_dtd_present,
      detail: status.runtime.upstream_dtd_present ? "Đã có models/dtd.py" : "Thiếu repo gốc",
    });
    for (const [bname, binfo] of Object.entries(status.runtime.backbones)) {
      const hashFailed = binfo.present && binfo.sha256_verified === false;
      items.push({
        label: bname,
        ok: binfo.present && !hashFailed,
        detail: !binfo.present
          ? "Thiếu backbone"
          : hashFailed
            ? "Sai SHA-256"
            : "Sẵn sàng",
      });
    }
    if (activeCkpt) {
      const hashFailed =
        activeCkpt.checkpoint_present && activeCkpt.sha256_verified === false;
      items.push({
        label: activeCkpt.filename,
        ok: activeCkpt.checkpoint_present && !hashFailed,
        detail: !activeCkpt.checkpoint_present
          ? "Thiếu checkpoint"
          : hashFailed
            ? "Sai SHA-256"
            : "Đã có file",
      });
    }
    return items;
  }, [status, activeCkpt]);

  const hasStatusHashMismatch = Boolean(
    (activeCkpt?.checkpoint_present && activeCkpt.sha256_verified === false) ||
      Object.values(status?.runtime.backbones ?? {}).some(
        (b) => b.present && b.sha256_verified === false,
      ),
  );
  const hasReqHashMismatch = Boolean(
    machine.missingReqs?.some((req) => req.includes("SHA-256")),
  );

  return (
    <div className="fade-in">
      <header className="page-header stagger-1">
        <span className="eyebrow">Phòng thí nghiệm · 02 / 03</span>
        <h1>Một tài liệu. Nhiều lớp tín hiệu.</h1>
        <p className="lead">
          Chọn checkpoint DTD và tải ảnh tài liệu để chạy kiểm định thật trên cả kênh RGB và hệ số
          DCT. Thay đổi tham số sẽ giữ lại kết quả cũ và đánh dấu cần chạy lại cho tới khi bạn bấm
          nút kiểm định.
        </p>
      </header>

      <div className="inspect-layout stagger-2">
        {/* LEFT COLUMN: INPUT & PARAMETERS */}
        <section className="panel panel-stack" aria-label="Thiết lập đầu vào kiểm định">
          <div>
            <span className="card-index">01 / ĐẦU VÀO &amp; CHECKPOINT</span>
            <h3>Cấu hình kiểm định</h3>
          </div>

          <div className="field">
            <label htmlFor="checkpoint-select">
              <span>Checkpoint mô hình</span>
              {activeCkpt ? (
                <span className={`badge ${activeCkpt.ready ? "badge-ready" : "badge-missing"}`}>
                  {activeCkpt.ready
                    ? "Sẵn sàng"
                    : hasStatusHashMismatch
                      ? "Sai SHA-256"
                      : "Chưa có weights"}
                </span>
              ) : (
                <span className="badge badge-missing">
                  {statusError ? "Mất kết nối API" : "Đang kiểm tra"}
                </span>
              )}
            </label>
            <select
              id="checkpoint-select"
              className="select-input"
              value={selectedCheckpointId}
              disabled={checkpoints.length === 0}
              onChange={(e) => onSelectCheckpointId(e.target.value)}
            >
              {checkpoints.length === 0 ? (
                <option value={selectedCheckpointId} disabled>
                  {statusError
                    ? "Không tải được danh sách checkpoint"
                    : "Đang tải danh sách checkpoint..."}
                </option>
              ) : (
                checkpoints.map((ckpt) => (
                  <option key={ckpt.id} value={ckpt.id}>
                    {ckpt.name} ({ckpt.filename})
                  </option>
                ))
              )}
            </select>
          </div>

          {activeCkpt && (
            <div className="callout" style={{ padding: "0.8rem 1rem", fontSize: "0.86rem" }}>
              <strong>{activeCkpt.short_name}</strong>
              {activeCkpt.run_id && (
                <>
                  {" "}
                  · <code className="code-inline">{activeCkpt.run_id}</code>
                </>
              )}{" "}
              · {activeCkpt.selection_note}
            </div>
          )}

          <div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.45rem" }}>
              <span className="card-index" style={{ marginBottom: 0 }}>
                ẢNH TÀI LIỆU
              </span>
              {file && (
                <button
                  type="button"
                  className="text-link-btn"
                  onClick={() => handleChooseFile(null)}
                >
                  Xóa ảnh
                </button>
              )}
            </div>
            <div
              className={`dropzone${dragging ? " dragging" : ""}${file ? " has-file" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                handleChooseFile(e.dataTransfer.files?.[0] ?? null);
              }}
            >
              <input
                ref={fileInputRef}
                id="doc-file-input"
                type="file"
                accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                aria-label="Chọn tệp ảnh tài liệu để kiểm định"
                onChange={(e) => handleChooseFile(e.target.files?.[0] ?? null)}
              />
              <IconUpload width={28} height={28} style={{ color: "var(--accent)" }} />
              <strong>{file ? file.name : "Kéo thả hoặc chọn ảnh tài liệu"}</strong>
              <span className="caption">
                Hỗ trợ JPG/JPEG (ưu tiên giữ nguyên DCT gốc), PNG, WEBP · Tối đa {maxMb} MB ·{" "}
                {contract?.min_dimension ?? 32}–{contract?.max_dimension ?? 4096} px
              </span>
            </div>
          </div>

          {previewUrl && file && (
            <div className="panel-stack" style={{ gap: "0.75rem" }}>
              {previewError ? (
                <div className="callout callout-danger" role="alert" style={{ fontSize: "0.84rem" }}>
                  <strong>Không thể hiển thị xem trước ảnh:</strong> Tệp có thể bị hỏng hoặc không
                  phải dữ liệu ảnh JPG/PNG/WEBP hợp lệ.
                </div>
              ) : (
                <div className="preview-box">
                  <img
                    src={previewUrl}
                    alt={`Xem trước tài liệu ${file.name}`}
                    onError={() => {
                      setImageDims(null);
                      setPreviewError(true);
                    }}
                  />
                </div>
              )}
              <div className="meta-grid">
                <div className="meta-item">
                  <span>Kích thước ảnh</span>
                  <strong>
                    {imageDims
                      ? `${imageDims.w} × ${imageDims.h} px`
                      : previewError
                        ? "Không giải mã được"
                        : "Đang đọc..."}
                  </strong>
                </div>
                <div className="meta-item">
                  <span>Dung lượng &amp; định dạng</span>
                  <strong>
                    {formatBytes(file.size)} · {file.type || "image"}
                  </strong>
                </div>
              </div>
              {isNonJpeg && usesDctStream && (
                <div className="callout callout-warn" style={{ fontSize: "0.84rem" }}>
                  <strong>Cảnh báo tiền xử lý DCT:</strong> Ảnh không phải JPEG gốc. Khi chạy mô
                  hình dùng nhánh DCT (<code className="code-inline">{activeCkpt?.model_id ?? "dtd"}</code>),
                  hệ thống sẽ mã hóa tạm trong bộ nhớ sang JPEG QF=100 để trích hệ số DCT/Q-table,
                  nên dấu vết nén gốc của tệp nguồn không còn nguyên vẹn.
                </div>
              )}
            </div>
          )}

          <div className="grid-2" style={{ gap: "1rem" }}>
            <div className="field">
              <label htmlFor="threshold-range">
                <span>Ngưỡng mặt nạ</span>
                <code className="code-inline">{machine.threshold.toFixed(2)}</code>
              </label>
              <input
                id="threshold-range"
                type="range"
                className="range-input"
                min={0.1}
                max={0.9}
                step={0.05}
                value={machine.threshold}
                onChange={(e) =>
                  setMachine((prev) => applySetThreshold(prev, parseFloat(e.target.value)))
                }
              />
              <div className="preset-row" role="group" aria-label="Điểm làm việc ngưỡng đề xuất">
                <button
                  type="button"
                  className={`preset-chip${Math.abs(machine.threshold - (activeCkpt?.common_threshold ?? 0.5)) < 0.001 ? " active" : ""}`}
                  onClick={() =>
                    setMachine((prev) =>
                      applySetThreshold(prev, activeCkpt?.common_threshold ?? 0.5),
                    )
                  }
                >
                  Chuẩn chung ({(activeCkpt?.common_threshold ?? 0.5).toFixed(2)})
                </button>
                {activeCkpt &&
                  Math.abs(activeCkpt.recommended_threshold - activeCkpt.common_threshold) >
                    0.001 && (
                    <button
                      type="button"
                      className={`preset-chip${Math.abs(machine.threshold - activeCkpt.recommended_threshold) < 0.001 ? " active" : ""}`}
                      onClick={() =>
                        setMachine((prev) =>
                          applySetThreshold(prev, activeCkpt.recommended_threshold),
                        )
                      }
                    >
                      Tối ưu Val ({activeCkpt.recommended_threshold.toFixed(2)})
                    </button>
                  )}
              </div>
            </div>

            <div className="field">
              <label htmlFor="alpha-range">
                <span>Độ đậm lớp phủ</span>
                <code className="code-inline">{Math.round(machine.overlayAlpha * 100)}%</code>
              </label>
              <input
                id="alpha-range"
                type="range"
                className="range-input"
                min={0.2}
                max={0.85}
                step={0.05}
                value={machine.overlayAlpha}
                onChange={(e) =>
                  setMachine((prev) => applySetOverlayAlpha(prev, parseFloat(e.target.value)))
                }
              />
            </div>
          </div>

          <button
            type="button"
            className="btn btn-primary btn-full"
            disabled={!canSubmit}
            title={!file ? "Hãy chọn một ảnh tài liệu ở trên trước khi kiểm định" : undefined}
            onClick={() => void handleRunInspection()}
          >
            {machine.submitting ? (
              <>
                <span className="spinner" aria-hidden="true" />
                <span>Đang chạy suy luận {activeCkpt?.short_name ?? "mô hình"}...</span>
              </>
            ) : (
              <>
                <IconScan width={18} height={18} />
                <span>{file ? "Chạy kiểm định" : "Chọn ảnh để chạy kiểm định"}</span>
              </>
            )}
          </button>

          <p className="caption">
            Quy ước xử lý: ảnh 512×512 chạy một lượt đồng nhất với lúc đánh giá; ảnh lớn hơn được
            quét ô trượt 512×512 (bước nhảy 384 px) và ghép trung bình xác suất.
          </p>
        </section>

        {/* RIGHT COLUMN: RESULTS OR HONEST DIAGNOSTICS */}
        <section className="panel panel-stack" aria-label="Kết quả phân tích pháp y tài liệu">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
            <div>
              <span className="card-index">02 / KẾT QUẢ PHÂN TÍCH</span>
              <h3>Phản hồi từ mô hình {result ? result.checkpoint_name : activeCkpt?.short_name ?? ""}</h3>
            </div>
            {result && (
              <span className={`badge ${isStale ? "badge-missing" : "badge-ready"}`}>
                {isStale ? "Đầu vào đã đổi — Cần chạy lại" : `Đã chạy · ${result.checkpoint_file}`}
              </span>
            )}
          </div>

          {machine.errorMsg && (
            <div className="callout callout-danger" role="alert">
              <strong>Không thể hoàn tất kiểm định:</strong> {machine.errorMsg}
              {machine.missingReqs && machine.missingReqs.length > 0 && (
                !result && activeCkpt && !activeCkpt.ready && !hasReqHashMismatch ? (
                  <p style={{ marginTop: "0.35rem", fontSize: "0.84rem" }}>
                    Còn thiếu <strong>{machine.missingReqs.length} thành phần</strong> — xem bảng trạng
                    thái trực tiếp và lệnh cài đặt ngay bên dưới.
                  </p>
                ) : (
                  <ul className="req-list">
                    {machine.missingReqs.map((req) => (
                      <li key={req}>{req}</li>
                    ))}
                  </ul>
                )
              )}
            </div>
          )}

          {isStale && result && (
            <div className="callout callout-warn" role="status">
              <strong>Kết quả đang hiển thị đã cũ:</strong> Đầu vào hoặc cấu hình bên trái đã thay
              đổi so với lần chạy gần nhất bằng <strong>{result.checkpoint_name}</strong> (ngưỡng{" "}
              {result.threshold.toFixed(2)}). Nhấn <strong>Chạy kiểm định</strong> để cập nhật.
            </div>
          )}

          {result ? (
            <div className="panel-stack">
              <div className="grid-4">
                <div className={`metric-card${result.flag_above_01pct ? " warn" : ""}`}>
                  <span className="metric-label">Vùng nghi ngờ</span>
                  <span className="metric-value">{result.suspected_area_percent.toFixed(2)}%</span>
                  <span className="metric-sub">
                    {result.suspected_pixel_count.toLocaleString("vi-VN")} px
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Xác suất cực đại</span>
                  <span className="metric-value">{(result.max_probability * 100).toFixed(1)}%</span>
                  <span className="metric-sub">Ngưỡng {result.threshold.toFixed(2)}</span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Độ trễ xử lý</span>
                  <span className="metric-value">{result.total_ms.toFixed(0)} ms</span>
                  <span className="metric-sub">
                    Model {result.model_ms.toFixed(0)} ms · {result.tiles_evaluated} ô
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Luồng tín hiệu</span>
                  <span className="metric-value">
                    {result.dct_source === "rgb_only"
                      ? "Thuần RGB"
                      : result.dct_source === "native_jpeg"
                        ? "JPEG gốc"
                        : result.dct_source === "non_jpeg_reencoded_qf100"
                          ? "JPEG QF=100"
                          : "Transcode Q95"}
                  </span>
                  <span className="metric-sub">Thiết bị: {result.device.toUpperCase()}</span>
                </div>
              </div>

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
                <div className="tab-bar" role="tablist" aria-label="Chế độ xem kết quả">
                  {(
                    [
                      ["overlay", "Chồng lớp"],
                      ["heatmap", "Bản đồ nhiệt"],
                      ["mask", "Mặt nạ nhị phân"],
                      ["compare", "Kéo so sánh"],
                    ] as const
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      type="button"
                      role="tab"
                      aria-selected={viewerMode === mode}
                      className={`tab-btn${viewerMode === mode ? " active" : ""}`}
                      onClick={() => setViewerMode(mode)}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
                  {viewerMode !== "compare" && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => setZoomFull((z) => !z)}
                      aria-pressed={zoomFull}
                    >
                      <IconZoom width={16} height={16} />
                      <span>{zoomFull ? "Thu vừa khung" : "Phóng 100%"}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() =>
                      downloadBase64Png(result.mask_png_b64, `mask_${result.checkpoint_id}.png`)
                    }
                  >
                    <IconDownload width={16} height={16} />
                    <span>Tải mặt nạ PNG</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => downloadJsonReport(result)}
                  >
                    <IconDownload width={16} height={16} />
                    <span>Tải báo cáo JSON</span>
                  </button>
                </div>
              </div>

              {viewerMode === "compare" ? (
                <div className="panel-stack" style={{ gap: "0.65rem" }}>
                  <div className="compare-stage">
                    <span className="compare-pill left">Chồng lớp DTD</span>
                    <span className="compare-pill right">Ảnh gốc</span>
                    <div
                      ref={compareContainerRef}
                      className="compare-container"
                      onPointerDown={handleComparePointerDown}
                      onPointerMove={handleComparePointerMove}
                      onPointerUp={handleComparePointerUp}
                      onPointerCancel={handleComparePointerUp}
                    >
                      <img
                        className="compare-base"
                        src={`data:image/png;base64,${result.original_png_b64}`}
                        alt="Ảnh gốc"
                        draggable={false}
                      />
                      <div
                        className="compare-overlay-clip"
                        style={{ clipPath: `inset(0 ${100 - compareSplit}% 0 0)` }}
                      >
                        <img
                          src={`data:image/png;base64,${result.overlay_png_b64}`}
                          alt="Ảnh chồng lớp nghi ngờ giả mạo"
                          draggable={false}
                        />
                      </div>
                      <div className="compare-divider" style={{ left: `${compareSplit}%` }}>
                        <span className="compare-handle" aria-hidden="true">
                          ↔
                        </span>
                      </div>
                    </div>
                  </div>
                  <div className="field">
                    <label htmlFor="compare-slider">
                      <span>Kéo trực tiếp trên ảnh hoặc trượt bằng chuột / phím mũi tên</span>
                      <code className="code-inline">{compareSplit}%</code>
                    </label>
                    <input
                      id="compare-slider"
                      type="range"
                      className="range-input"
                      min={0}
                      max={100}
                      value={compareSplit}
                      onChange={(e) => setCompareSplit(parseInt(e.target.value, 10))}
                    />
                  </div>
                </div>
              ) : (
                <div className={`viewer-stage${zoomFull ? " zoom-full" : ""}`}>
                  <img
                    src={`data:image/png;base64,${
                      viewerMode === "overlay"
                        ? result.overlay_png_b64
                        : viewerMode === "heatmap"
                          ? result.heatmap_png_b64
                          : result.mask_png_b64
                    }`}
                    alt={`Kết quả kiểm định chế độ ${viewerMode}`}
                  />
                </div>
              )}

              <div className="meta-grid">
                <div className="meta-item">
                  <span>Checkpoint tạo kết quả</span>
                  <strong>
                    {result.checkpoint_name} ({result.checkpoint_file})
                  </strong>
                </div>
                <div className="meta-item">
                  <span>SHA-256 trọng số</span>
                  <strong>
                    <code className="code-inline">
                      {result.checkpoint_sha256 ? `${result.checkpoint_sha256.slice(0, 16)}…` : "N/A"}
                    </code>
                  </strong>
                </div>
              </div>

              {result.warning && (
                <div className="callout callout-warn" role="status" style={{ fontSize: "0.86rem" }}>
                  <strong>Cảnh báo từ adapter:</strong> {result.warning}
                </div>
              )}

              <div className="callout" style={{ fontSize: "0.86rem" }}>
                <strong>Giải thích kết quả:</strong> Tỷ lệ diện tích nghi ngờ là{" "}
                <strong>{result.suspected_area_percent.toFixed(4)}%</strong>. Theo báo cáo chính
                thức <code className="code-inline">run_01_dtd_cltd_weighted</code> trên 815 ảnh
                sạch Vietnam Document Forgery V02, ngưỡng cảnh báo &gt;0.1% vẫn có thể phát sinh
                báo động giả ở <strong>9.94%</strong> ảnh sạch (81/815); luôn đối chiếu thủ công
                vùng được tô đỏ.
              </div>
            </div>
          ) : (
            <div className="panel-stack">
              {!status || !activeCkpt ? (
                statusError ? (
                  <div className="callout callout-danger" role="alert">
                    <strong>Không thể kiểm tra trạng thái mô hình DTD</strong>
                    <p style={{ marginTop: "0.35rem" }}>{statusError}</p>
                    {onRetryStatus && (
                      <div style={{ marginTop: "0.75rem" }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={onRetryStatus}
                        >
                          Thử kết nối lại
                        </button>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="callout" aria-busy="true">
                    <strong>Đang kiểm tra trạng thái mô hình DTD...</strong>
                    <p style={{ marginTop: "0.35rem" }}>
                      Hệ thống đang truy vấn danh sách checkpoint và thành phần suy luận từ máy chủ
                      FastAPI.
                    </p>
                  </div>
                )
              ) : !activeCkpt.ready ? (
                <div className="callout callout-warn">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                    <strong>
                      {hasStatusHashMismatch
                        ? "Trọng số DTD không khớp SHA-256"
                        : "Chưa nạp trọng số DTD"}
                    </strong>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => void handleCopySetup()}
                    >
                      {copyState === "copied" ? <IconCheck width={15} height={15} /> : <IconCopy width={15} height={15} />}
                      <span>
                        {copyState === "copied"
                          ? "Đã sao chép"
                          : copyState === "failed"
                            ? "Sao chép thất bại"
                            : "Sao chép lệnh"}
                      </span>
                    </button>
                  </div>
                  <p style={{ marginTop: "0.4rem" }}>
                    {hasStatusHashMismatch
                      ? "Phát hiện tệp trọng số trên đĩa không khớp mã băm SHA-256 dự kiến; hệ thống từ chối nạp để đảm bảo an toàn. Kiểm tra chi tiết trạng thái bên dưới cho "
                      : "Hệ thống giữ nguyên tắc không tạo mặt nạ giả lập khi thiếu trọng số thật. Bảng dưới liệt kê trạng thái trực tiếp các thành phần cần thiết cho "}
                    <strong>{activeCkpt.name}</strong>:
                  </p>

                  <div className="checklist-grid">
                    {runtimeChecks.map((item) => (
                      <div key={item.label} className="checklist-item">
                        <span
                          className={`status-indicator${item.ok ? " ready" : ""}`}
                          aria-hidden="true"
                        />
                        <code className="code-inline">{item.label}</code>
                        <span className="checklist-detail">{item.detail}</span>
                      </div>
                    ))}
                  </div>

                  <ScrollableBox className="code-scroll-wrap" cueText="Vuốt ngang để xem đầy đủ câu lệnh →">
                    <pre className="code-block">{SETUP_SNIPPET}</pre>
                  </ScrollableBox>
                </div>
              ) : (
                <div className="callout">
                  <strong>Sẵn sàng kiểm định</strong>
                  <p style={{ marginTop: "0.35rem" }}>
                    Chọn một ảnh tài liệu ở cột bên trái rồi nhấn <strong>Chạy kiểm định</strong>.
                    Hệ thống sẽ trả về ảnh chồng lớp, bản đồ xác suất, mặt nạ nhị phân, độ trễ xử
                    lý và mã nhận diện checkpoint tạo kết quả.
                  </p>
                  <DtdPipelineGraphic />
                </div>
              )}

              <div className="meta-grid">
                <div className="meta-item">
                  <span>Thư mục trọng số</span>
                  <strong>
                    <code className="code-inline path-pill" title={status?.runtime.checkpoints_dir ?? "checkpoints/"}>
                      {status?.runtime.checkpoints_dir ?? "checkpoints/"}
                    </code>
                  </strong>
                </div>
                <div className="meta-item">
                  <span>Thiết bị suy luận</span>
                  <strong>
                    {status
                      ? status.runtime.device === "unavailable"
                        ? "Chưa sẵn sàng"
                        : status.runtime.device.toUpperCase()
                      : statusError
                        ? "Không khả dụng"
                        : "Đang kiểm tra..."}
                  </strong>
                </div>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
