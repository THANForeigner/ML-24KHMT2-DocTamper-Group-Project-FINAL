import { DtdPipelineGraphic, IconArrowRight } from "../components/Icons";
import type { ExperimentsData, NavSection, SystemStatus } from "../types";

interface OverviewPageProps {
  status: SystemStatus | null;
  statusError?: string | null;
  experiments: ExperimentsData | null;
  onNavigate: (section: NavSection) => void;
  onSelectCheckpoint: (checkpointId: string) => void;
  onRetryStatus?: () => void;
}

export function OverviewPage({
  status,
  statusError = null,
  experiments,
  onNavigate,
  onSelectCheckpoint,
  onRetryStatus,
}: OverviewPageProps) {
  const readyCount = status?.ready_checkpoints ?? 0;
  const totalCount = status?.total_checkpoints ?? 6;
  const checkpoints = status?.checkpoints ?? [];
  const registeredModelCount = status?.runtime.registered_models?.length ?? 5;
  const anyBackboneHashMismatch = Object.values(status?.runtime.backbones ?? {}).some(
    (b) => b.present && b.sha256_verified === false,
  );
  const vnTestCount = experiments?.dataset_vn.splits.find((s) => s.split === "test")?.All ?? 815;
  const cleanFprPct = experiments?.vn_clean_fpr.image_level_fpr_percent_gt_01pct ?? 9.94;
  const runMeta = experiments?.run_metadata;
  const bench = experiments?.inference_benchmark;
  const commonImgMetric = experiments?.image_level_metrics?.[0];

  return (
    <div>
      <section className="hero stagger-1" aria-label="Giới thiệu phòng thí nghiệm DocTamper">
        <div className="hero-grid" aria-hidden="true" />
        <div className="hero-content">
          <div className="hero-kicker">
            <span className="status-dot" aria-hidden="true" />
            INTERACTIVE DOCUMENT FORENSICS LAB · 24KHMT2
          </div>
          <h1>
            Tín hiệu JPEG
            <br />
            <em>kể chuyện giả mạo.</em>
          </h1>
          <p>
            Tích hợp trực tiếp <strong>{totalCount} checkpoint ({registeredModelCount} kiến trúc)</strong>{" "}
            — DTD, Swin-UPer, CAT-Net v2, PSCC-Net và MVSS-Net — qua chuẩn{" "}
            <code className="code-inline">ForgeryModelAdapter</code> &amp; Model Registry. Đối chiếu
            trên cả miền RGB, hệ số DCT và biên/nhiễu trên bộ dữ liệu tài liệu tiếng Việt.
          </p>
          <div className="hero-line" aria-hidden="true" />
          <div className="hero-bottom">
            <span>HỖ TRỢ SÀNG LỌC PHÁP Y TÀI LIỆU, KHÔNG PHẢI KẾT LUẬN PHÁP LÝ</span>
            <span>01 / 03</span>
          </div>
        </div>
      </section>

      <section className="stats-strip stagger-2" aria-label="Thông số tổng quan">
        <div>
          {status ? (
            <>
              <strong>
                {String(readyCount).padStart(2, "0")}
                <span> / {String(totalCount).padStart(2, "0")}</span>
              </strong>
              <small>CHECKPOINT SẴN SÀNG</small>
            </>
          ) : (
            <>
              <strong>{statusError ? "—" : "…"}</strong>
              <small>{statusError ? "MẤT KẾT NỐI API" : "ĐANG KIỂM TRA CHECKPOINT"}</small>
            </>
          )}
        </div>
        <div>
          <strong>
            {commonImgMetric ? commonImgMetric.auroc.toFixed(4) : "0.8208"}
          </strong>
          <small>AUROC CẤP ẢNH ({vnTestCount.toLocaleString("vi-VN")} × 2)</small>
        </div>
        <div>
          <strong>
            {bench ? `${bench.e2e_mean_ms.toFixed(1)} ms` : "93.7 ms"}
          </strong>
          <small>ĐỘ TRỄ E2E · TESLA T4</small>
        </div>
      </section>

      <section className="section-block stagger-3">
        <div className="section-header">
          <span className="eyebrow">Lộ trình / 01</span>
          <h2>Bắt đầu từ một tài liệu hoặc báo cáo thực nghiệm chính thức</h2>
          <p className="lead">
            Kiểm định trực tiếp ảnh chứng từ khi đã cài trọng số DTD, hoặc khám phá toàn bộ kết quả
            đã xác minh của run <code className="code-inline">{runMeta?.run_id ?? "run_01_dtd_cltd_weighted"}</code>{" "}
            kèm 11 biểu đồ đánh giá &amp; định tính.
          </p>
        </div>

        <div className="grid-2">
          <article className="panel panel-stack panel-interactive">
            <span className="card-index">01 — INSPECT</span>
            <h3>Kiểm định tài liệu</h3>
            <p className="section-note">
              Tải lên ảnh JPEG/PNG/WEBP, chọn checkpoint DTD, chuyển nhanh giữa ngưỡng chuẩn chung
              (0.50) và tối ưu Val (0.30) để xem bản đồ nhiệt và mặt nạ vùng nghi ngờ.
            </p>
            <div className="panel-actions">
              <button
                type="button"
                className="btn btn-primary btn-full"
                onClick={() => onNavigate("inspect")}
              >
                <span>Mở phòng thí nghiệm kiểm định</span>
                <IconArrowRight className="btn-arrow" />
              </button>
            </div>
          </article>

          <article className="panel panel-stack panel-interactive">
            <span className="card-index">02 — COMPARE</span>
            <h3>So sánh thực nghiệm {totalCount} mô hình</h3>
            <p className="section-note">
              Đối chiếu toàn diện {totalCount} checkpoint (DTD FT/Pretrained, Swin-UPer, CAT-Net v2,
              PSCC-Net, MVSS-Net) trên 815 ảnh tiếng Việt, độ bền nén JPEG QF=75, benchmark T4 và bộ
              ảnh định tính chính thức.
            </p>
            <div className="panel-actions">
              <button
                type="button"
                className="btn btn-secondary btn-full"
                onClick={() => onNavigate("experiments")}
              >
                <span>Xem bảng đối chiếu {totalCount} mô hình</span>
                <IconArrowRight className="btn-arrow" />
              </button>
            </div>
          </article>
        </div>
      </section>

      <section className="section-block stagger-3">
        <div className="panel panel-stack">
          <div>
            <span className="card-index">KIẾN TRÚC HAI NHÁNH DTD · CVPR 2023</span>
            <h3>Cách hệ thống kết hợp ảnh RGB và hệ số nén JPEG DCT</h3>
            <p className="section-note" style={{ marginTop: "0.35rem" }}>
              Ảnh đầu vào được chia ô 512×512 (bước nhảy 384 px, căn lưới 8×8) qua{" "}
              <code className="code-inline">DTDAdapter</code> và đi song song qua Swin Transformer
              (kênh RGB) cùng nhánh FPH/VPH đọc hệ số DCT 8×8 và bảng lượng tử hóa.
            </p>
          </div>
          <DtdPipelineGraphic />
        </div>
      </section>

      <section className="section-block stagger-3">
        <div className="section-header">
          <span className="eyebrow">Bộ sưu tập / 02</span>
          <h2>{totalCount} checkpoint ({registeredModelCount} kiến trúc) trong Model Registry</h2>
          <p className="lead">
            Mỗi mô hình cài đặt chuẩn <code className="code-inline">ForgeryModelAdapter</code> độc
            lập, hỗ trợ suy luận trực tiếp trên cùng một tài liệu và xác minh mã SHA-256 khi khả dụng.
          </p>
        </div>

        {checkpoints.length > 0 ? (
          <div className="grid-2">
            {checkpoints.map((ckpt, idx) => {
              const hashMismatch =
                (ckpt.checkpoint_present && ckpt.sha256_verified === false) ||
                anyBackboneHashMismatch;
              return (
                <article key={ckpt.id} className="panel panel-stack panel-interactive">
                  <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem 0.75rem", alignItems: "center", flexWrap: "wrap" }}>
                    <span className="card-index" style={{ marginBottom: 0 }}>
                      0{idx + 1} / {ckpt.model_id.toUpperCase()}
                      {ckpt.run_id ? ` · ${ckpt.run_id}` : ""}
                    </span>
                    <span className={`badge ${ckpt.ready ? "badge-ready" : "badge-missing"}`}>
                      {ckpt.ready
                        ? "Sẵn sàng inference"
                        : hashMismatch
                          ? "Sai SHA-256"
                          : "Thiếu trọng số / môi trường"}
                    </span>
                  </div>
                  <h3>{ckpt.name}</h3>
                  <p className="section-note">{ckpt.description}</p>
                  <div className="meta-grid">
                    <div className="meta-item">
                      <span>Tệp trọng số &amp; SHA-256</span>
                      <strong>
                        <code className="code-inline">{ckpt.filename}</code>
                        {ckpt.expected_sha256 ? ` · ${ckpt.expected_sha256.slice(0, 10)}…` : ""}
                      </strong>
                    </div>
                    <div className="meta-item">
                      <span>Tóm tắt đánh giá</span>
                      <strong>{ckpt.test_summary}</strong>
                    </div>
                  </div>
                  <div className="panel-actions">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => {
                        onSelectCheckpoint(ckpt.id);
                        onNavigate("inspect");
                      }}
                    >
                      <span>Chọn để kiểm định</span>
                      <IconArrowRight className="btn-arrow" />
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        ) : statusError ? (
          <div className="callout callout-danger" role="alert">
            <strong>Không thể tải danh sách checkpoint DTD:</strong> {statusError}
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
          <div className="grid-2" aria-busy="true" aria-label="Đang tải danh sách checkpoint">
            {[0, 1].map((idx) => (
              <div key={idx} className="panel panel-stack">
                <div className="skeleton-line" style={{ width: "42%" }} />
                <div className="skeleton-line" style={{ width: "75%", height: "1.35rem" }} />
                <div className="skeleton-line" style={{ width: "92%" }} />
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="section-block stagger-3">
        <div className="callout">
          <strong>Lưu ý khoa học:</strong> Kết quả kiểm định từ DTD phản ánh dấu hiệu bất thường
          trên miền ảnh RGB và hệ số nén JPEG DCT, không thay thế giám định pháp y chính thức.
          Trên tập {vnTestCount} ảnh sạch tiếng Việt, bản Fine-tuned (
          <code className="code-inline">{runMeta?.run_id ?? "run_01_dtd_cltd_weighted"}</code>) ghi
          nhận tỷ lệ báo động giả mức ảnh là <strong>{cleanFprPct.toFixed(2)}%</strong> ở ngưỡng
          diện tích &gt;0.1% (giảm so với{" "}
          <strong>
            {(experiments?.vn_clean_fpr.pretrained?.image_level_fpr_percent_gt_01pct ?? 12.52).toFixed(2)}%
          </strong>{" "}
          của bản Pretrained).
        </div>
      </section>
    </div>
  );
}
