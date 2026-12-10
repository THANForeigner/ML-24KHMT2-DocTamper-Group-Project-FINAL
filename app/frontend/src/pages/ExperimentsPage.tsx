import { useState } from "react";
import {
  ComparisonBarChart,
  MultiModelBarChart,
  RobustnessLineChart,
  TrainingCurveChart,
  type MultiModelMetric,
  type MultiModelView,
} from "../components/Charts";
import { ScrollableBox } from "../components/ScrollableBox";
import type { ExperimentsData, MultiModelEntry, SystemStatus } from "../types";

interface ExperimentsPageProps {
  experiments: ExperimentsData | null;
  status: SystemStatus | null;
  loadError?: string | null;
  onRetry?: () => void;
}

type MetricKey = "f1" | "iou" | "recall" | "precision";
type ReproTab = "table3" | "table5" | "table7";
type TableDensity = "comfortable" | "compact";
type FigureCategory = "all" | "qualitative" | "evaluation";
type FigureModelTab = "dtd" | "swin_uper";
type MultiModelTableTab = "pixel" | "robustness" | "benchmark";

function formatParams(params: number | null | undefined): string {
  if (params === null || params === undefined) return "—";
  return `${(params / 1e6).toFixed(2)}M`;
}

function statusBadge(entry: MultiModelEntry): { label: string; cls: string } {
  if (entry.status === "completed") return { label: "Đủ test CSV", cls: "badge-ready" };
  if (entry.status === "zeroshot") return { label: "Zero-shot", cls: "badge-neutral" };
  return { label: "Chỉ có Val", cls: "badge-missing" };
}

export function ExperimentsPage({
  experiments,
  status,
  loadError,
  onRetry,
}: ExperimentsPageProps) {
  const [metric, setMetric] = useState<MetricKey>("f1");
  const [multiView, setMultiView] = useState<MultiModelView>("all");
  const [multiMetric, setMultiMetric] = useState<MultiModelMetric>("f1");
  const [multiTableTab, setMultiTableTab] = useState<MultiModelTableTab>("pixel");
  const [reproTab, setReproTab] = useState<ReproTab>("table3");
  const [density, setDensity] = useState<TableDensity>("comfortable");
  const [figureModel, setFigureModel] = useState<FigureModelTab>("dtd");
  const [figureCategory, setFigureCategory] = useState<FigureCategory>("all");
  const [selectedFigureIdx, setSelectedFigureIdx] = useState<number>(0);

  if (!experiments) {
    if (loadError) {
      return (
        <div className="panel panel-stack" role="alert" aria-busy="false">
          <span className="eyebrow">Bảng đối chiếu · 03 / 03</span>
          <h2>Không thể tải dữ liệu thực nghiệm</h2>
          <p className="lead">{loadError}</p>
          {onRetry && (
            <div>
              <button type="button" className="btn btn-primary" onClick={onRetry}>
                Thử tải lại dữ liệu
              </button>
            </div>
          )}
        </div>
      );
    }
    return (
      <div className="panel panel-stack" aria-busy="true" aria-label="Đang tải dữ liệu thực nghiệm">
        <div className="skeleton-line" style={{ width: "35%" }} />
        <div className="skeleton-line" style={{ width: "70%", height: "1.6rem" }} />
        <div className="skeleton-line" style={{ width: "90%" }} />
        <p className="section-note">Đang tải dữ liệu thực nghiệm từ máy chủ...</p>
      </div>
    );
  }

  const vnAll = experiments.vn_comparison[0];
  const deltaF1 = vnAll.finetuned.f1 - vnAll.pretrained.f1;
  const deltaIoU = vnAll.finetuned.iou - vnAll.pretrained.iou;
  const bestGainRow = experiments.vn_comparison
    .filter((r) => r.category !== "All")
    .reduce((best, cur) =>
      cur.finetuned.f1 - cur.pretrained.f1 > best.finetuned.f1 - best.pretrained.f1 ? cur : best,
    );
  const repro = experiments.reproduction_cvpr2023;
  const telemetry = status?.telemetry;
  const runMeta = experiments.run_metadata;
  const imgMetrics = experiments.image_level_metrics ?? [];
  const bench = experiments.inference_benchmark;
  const smokeTests = experiments.smoke_tests;
  const multiComp = experiments.multi_model_comparison;
  const multiModels = multiComp?.models ?? [];

  const dtdFigures = experiments.figures ?? [];
  const swinFigures = experiments.swin_uper_figures ?? [];
  const activeModelFigures =
    figureModel === "swin_uper" && swinFigures.length > 0 ? swinFigures : dtdFigures;
  const filteredFigures =
    figureCategory === "all"
      ? activeModelFigures
      : activeModelFigures.filter((f) => f.category === figureCategory);
  const activeFigure = filteredFigures[selectedFigureIdx] ?? filteredFigures[0] ?? null;

  const bestAllModel = multiModels
    .filter((m) => m.test !== null)
    .reduce<MultiModelEntry | null>(
      (best, cur) =>
        !best || (cur.test!.all.f1 > best.test!.all.f1) ? cur : best,
      null,
    );
  const bestGenModel = multiModels
    .filter((m) => m.test !== null)
    .reduce<MultiModelEntry | null>(
      (best, cur) =>
        !best || (cur.test!.generation.f1 > best.test!.generation.f1) ? cur : best,
      null,
    );
  const bestRobModel = multiModels
    .filter((m) => m.robustness !== null)
    .reduce<MultiModelEntry | null>(
      (best, cur) =>
        !best || (cur.robustness!.q75_retention > best.robustness!.q75_retention) ? cur : best,
      null,
    );
  const smallestModel = multiModels
    .filter((m) => m.benchmark?.params != null)
    .reduce<MultiModelEntry | null>(
      (best, cur) =>
        !best || (cur.benchmark!.params! < best.benchmark!.params!) ? cur : best,
      null,
    );

  const maxAllF1 = Math.max(...multiModels.map((m) => m.test?.all.f1 ?? -1));
  const maxGenF1 = Math.max(...multiModels.map((m) => m.test?.generation.f1 ?? -1));
  const maxCmF1 = Math.max(...multiModels.map((m) => m.test?.copymove.f1 ?? -1));
  const maxSpF1 = Math.max(...multiModels.map((m) => m.test?.splicing.f1 ?? -1));
  const maxValF1 = Math.max(...multiModels.map((m) => m.val?.val_f1 ?? -1));
  const maxQ75Ret = Math.max(...multiModels.map((m) => m.robustness?.q75_retention ?? -1));

  return (
    <div className={`fade-in${density === "compact" ? " density-compact" : ""}`}>
      <header className="page-header stagger-1">
        <span className="eyebrow">Bảng đối chiếu · 03 / 03</span>
        <h1>Đặt cả 6 mô hình cạnh nhau.</h1>
        <p className="lead">
          Tổng hợp đối chiếu cả <strong>{multiModels.length || 6} checkpoint (5 kiến trúc)</strong>{" "}
          trên cùng tập kiểm thử khóa cứng <strong>Vietnam Document Forgery V02 (815 ảnh)</strong>,
          kèm báo cáo chuyên sâu <code className="code-inline">{runMeta?.run_id ?? "run_01_dtd_cltd_weighted"}</code>,
          biểu đồ Swin-UPer và tái lập DocTamperV1 (CVPR 2023).
        </p>
      </header>

      {/* SECTION 00: UNIFIED 6-MODEL COMPARISON */}
      {multiComp && multiModels.length > 0 && (
        <section className="panel panel-stack stagger-2" style={{ marginBottom: "1.5rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
            <div>
              <span className="card-index">
                00 / SO SÁNH THỰC NGHIỆM {multiModels.length} MÔ HÌNH · {multiComp.dataset.toUpperCase()}
              </span>
              <h2>Bảng đối chiếu toàn diện 6 checkpoint (5 kiến trúc)</h2>
              <p className="caption">
                {multiComp.aggregation}
              </p>
            </div>
            <span className="badge badge-ready">
              {multiModels.filter((m) => m.test !== null).length}/{multiModels.length} CÓ TEST CSV · NGƯỠNG {multiComp.threshold.toFixed(1)}
            </span>
          </div>

          <div className="grid-4">
            <div className="metric-card">
              <span className="metric-label">Tốt nhất toàn cục (All F1)</span>
              <span className="metric-value">
                {bestAllModel?.test?.all.f1.toFixed(4) ?? "0.6835"}
              </span>
              <span className="metric-sub">
                {bestAllModel?.short_name ?? "DTD Fine-tuned"} · IoU{" "}
                {bestAllModel?.test?.all.iou.toFixed(4) ?? "0.5192"}
              </span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Generation mạnh nhất</span>
              <span className="metric-value">
                {bestGenModel?.test?.generation.f1.toFixed(4) ?? "0.8601"}
              </span>
              <span className="metric-sub">
                {bestGenModel?.short_name ?? "Swin-UPer FT"} · IoU{" "}
                {bestGenModel?.test?.generation.iou.toFixed(4) ?? "0.7545"}
              </span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Giữ F1 tốt nhất ở QF=75</span>
              <span className="metric-value">
                {bestRobModel?.robustness
                  ? `${(bestRobModel.robustness.q75_retention * 100).toFixed(1)}%`
                  : "92.4%"}
              </span>
              <span className="metric-sub">
                {bestRobModel?.short_name ?? "Swin-UPer FT"} · QF=75 F1{" "}
                {bestRobModel?.robustness?.q75_f1.toFixed(4) ?? "0.5580"}
              </span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Kiến trúc gọn nhẹ nhất</span>
              <span className="metric-value">
                {formatParams(smallestModel?.benchmark?.params)}
              </span>
              <span className="metric-sub">
                {smallestModel?.short_name ?? "PSCC-Net FT"} ·{" "}
                {smallestModel?.benchmark?.weights_size_mb?.toFixed(2) ?? "10.69"} MB
              </span>
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
            <div className="tab-bar" role="tablist" aria-label="Chọn lát cắt so sánh 6 mô hình">
              {(
                [
                  ["all", "All (815)"],
                  ["generation", "Generation"],
                  ["copymove", "Copy-Move"],
                  ["splicing", "Splicing"],
                  ["q75", "JPEG QF=75"],
                  ["val", "Val (tốt nhất)"],
                ] as const
              ).map(([viewKey, label]) => (
                <button
                  key={viewKey}
                  type="button"
                  role="tab"
                  aria-selected={multiView === viewKey}
                  className={`tab-btn${multiView === viewKey ? " active" : ""}`}
                  onClick={() => setMultiView(viewKey)}
                >
                  {label}
                </button>
              ))}
            </div>

            {multiView !== "q75" && (
              <div className="tab-bar" role="tablist" aria-label="Chọn chỉ số biểu đồ 6 mô hình">
                {(multiView === "val"
                  ? ([
                      ["f1", "Val F1"],
                      ["iou", "Val IoU"],
                    ] as const)
                  : ([
                      ["f1", "F1-score"],
                      ["iou", "IoU"],
                      ["precision", "Precision"],
                      ["recall", "Recall"],
                    ] as const)
                ).map(([mk, label]) => (
                  <button
                    key={mk}
                    type="button"
                    role="tab"
                    aria-selected={multiMetric === mk}
                    className={`tab-btn${multiMetric === mk ? " active" : ""}`}
                    onClick={() => setMultiMetric(mk)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            )}
          </div>

          <MultiModelBarChart
            models={multiModels}
            view={multiView}
            metric={multiView === "val" && multiMetric !== "iou" ? "f1" : multiMetric}
          />

          <div className="table-toolbar">
            <div className="tab-bar" role="tablist" aria-label="Chọn bảng đối chiếu 6 mô hình">
              {(
                [
                  ["pixel", "Định vị Pixel & Val"],
                  ["robustness", "Độ bền nén JPEG"],
                  ["benchmark", "Benchmark suy luận"],
                ] as const
              ).map(([tabKey, label]) => (
                <button
                  key={tabKey}
                  type="button"
                  role="tab"
                  aria-selected={multiTableTab === tabKey}
                  className={`tab-btn${multiTableTab === tabKey ? " active" : ""}`}
                  onClick={() => setMultiTableTab(tabKey)}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="density-control">
              <span className="density-label">Mật độ bảng:</span>
              <div className="tab-bar" role="group" aria-label="Mật độ bảng số liệu 6 mô hình">
                <button
                  type="button"
                  className={`tab-btn${density === "comfortable" ? " active" : ""}`}
                  aria-pressed={density === "comfortable"}
                  onClick={() => setDensity("comfortable")}
                >
                  Thoải mái
                </button>
                <button
                  type="button"
                  className={`tab-btn${density === "compact" ? " active" : ""}`}
                  aria-pressed={density === "compact"}
                  onClick={() => setDensity("compact")}
                >
                  Gọn
                </button>
              </div>
            </div>
          </div>

          <ScrollableBox key={multiTableTab} className="table-wrap fade-in" cueText="Vuốt ngang để xem đầy đủ 6 mô hình →">
            {multiTableTab === "pixel" && (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Mô hình / Checkpoint</th>
                    <th>Đầu vào</th>
                    <th>Trạng thái</th>
                    <th className="num">All F1</th>
                    <th className="num">All IoU</th>
                    <th className="num">All P / R</th>
                    <th className="num">Gen F1</th>
                    <th className="num">CopyMove F1</th>
                    <th className="num">Splicing F1</th>
                    <th className="num">Val F1</th>
                  </tr>
                </thead>
                <tbody>
                  {multiModels.map((m) => {
                    const badge = statusBadge(m);
                    return (
                      <tr key={m.checkpoint_id}>
                        <td>
                          <span style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem" }}>
                            <span
                              aria-hidden="true"
                              style={{
                                width: "0.55rem",
                                height: "0.55rem",
                                borderRadius: "50%",
                                background: m.color,
                                flexShrink: 0,
                              }}
                            />
                            <strong>{m.name}</strong>
                          </span>
                        </td>
                        <td>{m.input_modality}</td>
                        <td>
                          <span className={`badge ${badge.cls}`}>{badge.label}</span>
                        </td>
                        <td className="num">
                          {m.test ? (
                            <strong className={Math.abs(m.test.all.f1 - maxAllF1) < 1e-6 ? "delta-pos" : undefined}>
                              {m.test.all.f1.toFixed(4)}
                            </strong>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td className="num">{m.test ? m.test.all.iou.toFixed(4) : "—"}</td>
                        <td className="num">
                          {m.test
                            ? `${m.test.all.precision.toFixed(3)} / ${m.test.all.recall.toFixed(3)}`
                            : "—"}
                        </td>
                        <td className="num">
                          {m.test ? (
                            <strong className={Math.abs(m.test.generation.f1 - maxGenF1) < 1e-6 ? "delta-pos" : undefined}>
                              {m.test.generation.f1.toFixed(4)}
                            </strong>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td className="num">
                          {m.test ? (
                            <strong className={Math.abs(m.test.copymove.f1 - maxCmF1) < 1e-6 ? "delta-pos" : undefined}>
                              {m.test.copymove.f1.toFixed(4)}
                            </strong>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td className="num">
                          {m.test ? (
                            <strong className={Math.abs(m.test.splicing.f1 - maxSpF1) < 1e-6 ? "delta-pos" : undefined}>
                              {m.test.splicing.f1.toFixed(4)}
                            </strong>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td className="num">
                          {m.val ? (
                            <strong className={Math.abs(m.val.val_f1 - maxValF1) < 1e-6 ? "delta-pos" : undefined}>
                              {m.val.val_f1.toFixed(4)}
                            </strong>
                          ) : (
                            "—"
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}

            {multiTableTab === "robustness" && (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Mô hình / Checkpoint</th>
                    <th>Đầu vào</th>
                    <th className="num">Original F1</th>
                    <th className="num">QF=90 F1</th>
                    <th className="num">QF=80 F1</th>
                    <th className="num">QF=75 F1</th>
                    <th className="num">Giảm ở QF=75</th>
                    <th className="num">Giữ lại (QF=75)</th>
                  </tr>
                </thead>
                <tbody>
                  {multiModels.map((m) => (
                    <tr key={m.checkpoint_id}>
                      <td>
                        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem" }}>
                          <span
                            aria-hidden="true"
                            style={{
                              width: "0.55rem",
                              height: "0.55rem",
                              borderRadius: "50%",
                              background: m.color,
                              flexShrink: 0,
                            }}
                          />
                          <strong>{m.name}</strong>
                        </span>
                      </td>
                      <td>{m.input_modality}</td>
                      <td className="num">{m.robustness ? m.robustness.original_f1.toFixed(4) : "—"}</td>
                      <td className="num">{m.robustness ? m.robustness.q90_f1.toFixed(4) : "—"}</td>
                      <td className="num">{m.robustness ? m.robustness.q80_f1.toFixed(4) : "—"}</td>
                      <td className="num">
                        {m.robustness ? <strong>{m.robustness.q75_f1.toFixed(4)}</strong> : "—"}
                      </td>
                      <td className="num">
                        {m.robustness ? `-${m.robustness.q75_drop.toFixed(4)}` : "—"}
                      </td>
                      <td className="num">
                        {m.robustness ? (
                          <strong
                            className={
                              Math.abs(m.robustness.q75_retention - maxQ75Ret) < 1e-6
                                ? "delta-pos"
                                : undefined
                            }
                          >
                            {(m.robustness.q75_retention * 100).toFixed(2)}%
                          </strong>
                        ) : (
                          "—"
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            {multiTableTab === "benchmark" && (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Mô hình / Checkpoint</th>
                    <th>Thiết bị &amp; Precision</th>
                    <th className="num">Tham số</th>
                    <th className="num">Trọng số (MB)</th>
                    <th className="num">E2E Mean (ms)</th>
                    <th className="num">E2E P95 (ms)</th>
                    <th className="num">Peak VRAM (MB)</th>
                    <th className="num">Ngưỡng Val</th>
                  </tr>
                </thead>
                <tbody>
                  {multiModels.map((m) => (
                    <tr key={m.checkpoint_id}>
                      <td>
                        <span style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem" }}>
                          <span
                            aria-hidden="true"
                            style={{
                              width: "0.55rem",
                              height: "0.55rem",
                              borderRadius: "50%",
                              background: m.color,
                              flexShrink: 0,
                            }}
                          />
                          <strong>{m.name}</strong>
                        </span>
                      </td>
                      <td>
                        {m.benchmark?.device
                          ? `${m.benchmark.device} · ${m.benchmark.precision_mode ?? "FP32"}`
                          : "Chưa đo GPU"}
                      </td>
                      <td className="num">{formatParams(m.benchmark?.params)}</td>
                      <td className="num">
                        {m.benchmark?.weights_size_mb != null
                          ? `${m.benchmark.weights_size_mb.toFixed(2)} MB`
                          : "—"}
                      </td>
                      <td className="num">
                        {m.benchmark?.e2e_mean_ms != null ? (
                          <strong>{m.benchmark.e2e_mean_ms.toFixed(2)}</strong>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="num">
                        {m.benchmark?.e2e_p95_ms != null ? m.benchmark.e2e_p95_ms.toFixed(2) : "—"}
                      </td>
                      <td className="num">
                        {m.benchmark?.peak_vram_mb != null ? m.benchmark.peak_vram_mb.toFixed(1) : "—"}
                      </td>
                      <td className="num">
                        <code className="code-inline">{m.recommended_threshold.toFixed(2)}</code>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </ScrollableBox>

          <div className="callout" style={{ fontSize: "0.86rem" }}>
            <strong>Nhận xét &amp; tính trung thực dữ liệu:</strong>{" "}
            <strong>DTD Fine-tuned</strong> dẫn đầu toàn cục (All F1 = <strong>0.6835</strong>,
            Copy-Move = <strong>0.4661</strong>, Splicing = <strong>0.5972</strong>) nhờ nhánh tần số
            DCT + lịch trình CLTD; <strong>Swin-UPer Fine-tuned</strong> đạt đỉnh trên nhóm{" "}
            <strong>Generation (F1 = 0.8601)</strong> và giữ lại tới <strong>92.42%</strong> F1 ở
            mức nén QF=75; <strong>CAT-Net v2</strong> cân bằng tốt trên ảnh nén (90.96% giữ lại,
            VRAM chỉ 635 MB); <strong>PSCC-Net</strong> nhỏ gọn nhất (2.75M tham số, Recall 0.8226)
            nhưng nhạy cảm với tái nén JPEG; <strong>MVSS-Net Fine-tuned</strong> đạt{" "}
            <code className="code-inline">All F1 = 0.5364</code> (<code className="code-inline">Generation = 0.7155</code>)
            và giữ lại tới <strong>96.27%</strong> F1 tại mức nén QF=75 — bền vững nhất toàn bảng trước tái nén JPEG
            (nhưng VRAM cao nhất ở mức 3.307 MB).
          </div>
        </section>
      )}

      {/* OFFICIAL RUN PROVENANCE CARD */}
      {runMeta && (
        <section className="panel panel-stack stagger-2" style={{ marginBottom: "1.5rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
            <div>
              <span className="card-index">PROVENANCE · MÔ HÌNH DTD ĐÃ HOÀN CHỈNH</span>
              <h2>
                {runMeta.model_id.toUpperCase()} · {runMeta.run_id}
              </h2>
            </div>
            <span className="badge badge-ready">
              {runMeta.status.toUpperCase()} · P0 ĐẦY ĐỦ · SEED {runMeta.seed}
            </span>
          </div>
          <div className="provenance-grid">
            <div className="meta-item">
              <span>Best Checkpoint (Epoch {runMeta.best_epoch}/{runMeta.epochs_completed})</span>
              <strong>
                <code className="code-inline">
                  {runMeta.best_checkpoint_sha256 ? `${runMeta.best_checkpoint_sha256.slice(0, 16)}…` : "N/A"}
                </code>
              </strong>
            </div>
            <div className="meta-item">
              <span>Dataset Manifest SHA-256</span>
              <strong>
                <code className="code-inline">
                  {runMeta.dataset_manifest_sha256 ? `${runMeta.dataset_manifest_sha256.slice(0, 16)}…` : "N/A"}
                </code>
              </strong>
            </div>
            <div className="meta-item">
              <span>Phần cứng &amp; Môi trường</span>
              <strong>
                {runMeta.gpu ?? "Tesla T4"} · PyTorch {runMeta.torch_version ?? "2.14.1"}
              </strong>
            </div>
            <div className="meta-item">
              <span>Chiến lược tối ưu</span>
              <strong>CLTD (T=350) + WeightedRandomSampler</strong>
            </div>
          </div>
        </section>
      )}

      <div className="callout callout-warn stagger-2" style={{ marginBottom: "1.5rem" }}>
        <strong>Lưu ý giao thức tính chỉ số:</strong> Số liệu tái lập CVPR 2023 dùng giao thức đánh
        giá gốc từ <code className="code-inline">qcf-568/DocTamper</code>, trong khi kết quả Việt
        Nam tuân theo <code className="code-inline">MODEL_TEST_PROTOCOL</code> (micro-average pixel
        TP/FP/FN, ngưỡng nghiêm ngặt <code className="code-inline">prob &gt; 0.5</code>). Không so
        sánh trực tiếp giá trị giữa hai giao thức như thể tương đương.
      </div>

      {/* SECTION 01: VN PRETRAINED VS FINETUNED */}
      <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
          <div>
            <span className="card-index">01 / VIETNAM DOCUMENT FORGERY V02 · 815 ẢNH TEST</span>
            <h2>Zero-shot Pretrained so với Fine-tuned DTD</h2>
            <p className="caption">
              Cùng tập test khóa cứng ({experiments.dataset_vn.total_triplets.toLocaleString("vi-VN")}{" "}
              triplets: 2.973 train · 819 val · 815 test).
            </p>
          </div>
          <div className="tab-bar" role="tablist" aria-label="Chọn chỉ số biểu đồ">
            {(
              [
                ["f1", "F1-score"],
                ["iou", "IoU"],
                ["recall", "Recall"],
                ["precision", "Precision"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                role="tab"
                aria-selected={metric === k}
                className={`tab-btn${metric === k ? " active" : ""}`}
                onClick={() => setMetric(k)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid-3">
          <div className="metric-card">
            <span className="metric-label">Fine-tuned F1 (All)</span>
            <span className="metric-value">{vnAll.finetuned.f1.toFixed(4)}</span>
            <span className="metric-sub">+{deltaF1.toFixed(4)} so với Pretrained</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">Fine-tuned IoU (All)</span>
            <span className="metric-value">{vnAll.finetuned.iou.toFixed(4)}</span>
            <span className="metric-sub">+{deltaIoU.toFixed(4)} so với Pretrained</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">Cải thiện mạnh nhất</span>
            <span className="metric-value">{bestGainRow.category}</span>
            <span className="metric-sub">
              IoU {bestGainRow.pretrained.iou.toFixed(4)} → {bestGainRow.finetuned.iou.toFixed(4)} ·
              F1 {bestGainRow.pretrained.f1.toFixed(4)} → {bestGainRow.finetuned.f1.toFixed(4)}
            </span>
          </div>
        </div>

        <ComparisonBarChart rows={experiments.vn_comparison} metric={metric} />

        <div className="table-toolbar">
          <span className="card-index" style={{ marginBottom: 0 }}>
            BẢNG SỐ LIỆU CHI TIẾT
          </span>
          <div className="density-control">
            <span className="density-label">Mật độ bảng:</span>
            <div className="tab-bar" role="group" aria-label="Mật độ bảng số liệu">
              <button
                type="button"
                className={`tab-btn${density === "comfortable" ? " active" : ""}`}
                aria-pressed={density === "comfortable"}
                onClick={() => setDensity("comfortable")}
              >
                Thoải mái
              </button>
              <button
                type="button"
                className={`tab-btn${density === "compact" ? " active" : ""}`}
                aria-pressed={density === "compact"}
                onClick={() => setDensity("compact")}
              >
                Gọn
              </button>
            </div>
          </div>
        </div>

        <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem thêm cột số liệu →">
          <table className="data-table">
            <thead>
              <tr>
                <th>Nhóm giả mạo</th>
                <th className="num">Pretrained IoU</th>
                <th className="num">Fine-tuned IoU</th>
                <th className="num">Pretrained F1</th>
                <th className="num">Fine-tuned F1</th>
                <th className="num">Δ F1</th>
                <th className="num">FT Precision</th>
                <th className="num">FT Recall</th>
              </tr>
            </thead>
            <tbody>
              {experiments.vn_comparison.map((row) => {
                const df1 = row.finetuned.f1 - row.pretrained.f1;
                return (
                  <tr key={row.category}>
                    <td>
                      <strong>{row.label}</strong>
                    </td>
                    <td className="num">{row.pretrained.iou.toFixed(4)}</td>
                    <td className="num">
                      <strong>{row.finetuned.iou.toFixed(4)}</strong>
                    </td>
                    <td className="num">{row.pretrained.f1.toFixed(4)}</td>
                    <td className="num">
                      <strong>{row.finetuned.f1.toFixed(4)}</strong>
                    </td>
                    <td className="num delta-pos">+{df1.toFixed(4)}</td>
                    <td className="num">{row.finetuned.precision.toFixed(4)}</td>
                    <td className="num">{row.finetuned.recall.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </ScrollableBox>
      </section>

      {/* SECTION 02 & 03: ROBUSTNESS & FALSE POSITIVES */}
      <div className="grid-2" style={{ marginBottom: "1.5rem" }}>
        <section className="panel panel-stack">
          <div>
            <span className="card-index">02 / ĐỘ BỀN VỮNG NÉN JPEG</span>
            <h3>Ảnh hưởng của tái nén JPEG (VN Test)</h3>
            <p className="caption">{experiments.vn_robustness_jpeg.evaluated_checkpoint}</p>
          </div>
          <RobustnessLineChart rows={experiments.vn_robustness_jpeg.rows} />
          <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem thêm cột →">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Mức nén</th>
                  <th className="num">IoU</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1-score</th>
                  <th className="num">Giữ lại</th>
                </tr>
              </thead>
              <tbody>
                {experiments.vn_robustness_jpeg.rows.map((r) => (
                  <tr key={r.quality}>
                    <td>
                      <strong>{r.quality}</strong>
                    </td>
                    <td className="num">{r.iou.toFixed(4)}</td>
                    <td className="num">{r.precision.toFixed(4)}</td>
                    <td className="num">{r.recall.toFixed(4)}</td>
                    <td className="num">
                      <strong>{r.f1.toFixed(4)}</strong>
                    </td>
                    <td className="num">
                      {r.f1_retention !== undefined ? `${(r.f1_retention * 100).toFixed(1)}%` : "100.0%"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollableBox>
          <p className="caption">{experiments.vn_robustness_jpeg.caveat}</p>
        </section>

        <section className="panel panel-stack">
          <div>
            <span className="card-index">03 / BÁO ĐỘNG GIẢ TRÊN ẢNH SẠCH</span>
            <h3>Phân tích báo động giả trên 815 ảnh sạch</h3>
            <p className="caption">{experiments.vn_clean_fpr.evaluated_checkpoint}</p>
          </div>

          <div className="grid-2">
            <div className="metric-card">
              <span className="metric-label">Pixel-level FPR (FT)</span>
              <span className="metric-value">
                {experiments.vn_clean_fpr.pixel_level_fpr_percent.toFixed(4)}%
              </span>
              <span className="metric-sub">
                Pretrained:{" "}
                {experiments.vn_clean_fpr.pretrained
                  ? `${experiments.vn_clean_fpr.pretrained.pixel_level_fpr_percent.toFixed(4)}%`
                  : "0.0579%"}
              </span>
            </div>
            <div className="metric-card warn">
              <span className="metric-label">Image-level FPR (FT)</span>
              <span className="metric-value">
                {experiments.vn_clean_fpr.image_level_fpr_percent_gt_01pct.toFixed(2)}%
              </span>
              <span className="metric-sub">
                {experiments.vn_clean_fpr.image_level_fp_count_gt_01pct} /{" "}
                {experiments.vn_clean_fpr.total_clean_images} ảnh (giảm từ{" "}
                {experiments.vn_clean_fpr.pretrained
                  ? `${experiments.vn_clean_fpr.pretrained.image_level_fpr_percent_gt_01pct.toFixed(2)}%`
                  : "12.52%"}
                )
              </span>
            </div>
          </div>

          <div className="callout callout-warn" style={{ fontSize: "0.86rem" }}>
            {experiments.vn_clean_fpr.caveat}
          </div>

          <div>
            <span className="card-index">PHÂN BỐ TẬP VIETNAM DOCUMENT FORGERY V02</span>
            <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem thêm cột →">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Tập dữ liệu</th>
                    <th className="num">Copy-Move</th>
                    <th className="num">Generation</th>
                    <th className="num">Splicing</th>
                    <th className="num">Tổng</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.dataset_vn.splits.map((s) => (
                    <tr key={s.split}>
                      <td>
                        <strong>
                          {s.split === "train"
                            ? "Train"
                            : s.split === "val"
                              ? "Val"
                              : s.split === "test"
                                ? "Test"
                                : s.split}
                        </strong>
                      </td>
                      <td className="num">{s.CopyMove}</td>
                      <td className="num">{s.Generation}</td>
                      <td className="num">{s.Splicing}</td>
                      <td className="num">
                        <strong>{s.All}</strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </ScrollableBox>
          </div>
        </section>
      </div>

      {/* SECTION 04: TRAINING CURVE */}
      <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
        <div>
          <span className="card-index">04 / QUÁ TRÌNH HUẤN LUYỆN (30 EPOCH · CLTD T=350)</span>
          <h2>Diễn biến Train Loss, Val IoU và Val F1 trên Vietnam V02</h2>
          <p className="caption">
            Checkpoint <code className="code-inline">best.pth</code> được chọn trên tập validation
            tại Epoch {runMeta?.best_epoch ?? 21} (Val F1 ={" "}
            {(runMeta?.best_val_f1 ?? 0.7124).toFixed(4)}, Val IoU ={" "}
            {(runMeta?.best_val_iou ?? 0.5532).toFixed(4)}), hoàn toàn không dùng tập test để chọn
            mô hình.
          </p>
        </div>
        <TrainingCurveChart history={experiments.vn_training_history} />
      </section>

      {/* SECTION 05: IMAGE-LEVEL CLASSIFICATION & CONFUSION MATRIX */}
      {imgMetrics.length > 0 && (
        <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
          <div>
            <span className="card-index">05 / PHÂN LOẠI CẤP ẢNH (1.630 ẢNH = 815 SẠCH + 815 GIẢ MẠO)</span>
            <h2>Đánh giá điểm làm việc &amp; Ma trận nhầm lẫn</h2>
            <p className="caption">
              So sánh điểm làm việc chuẩn chung (<code className="code-inline">pixel &gt; 0.5, area &gt; 0.1%</code>)
              và điểm tối ưu trên tập validation (<code className="code-inline">pixel &gt; 0.3, area &gt; 0.1%</code>).
            </p>
          </div>

          <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem toàn bộ chỉ số cấp ảnh →">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Điểm làm việc</th>
                  <th className="num">Accuracy</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1-score</th>
                  <th className="num">AUROC</th>
                  <th className="num">FPR</th>
                  <th className="num">TN / FP / FN / TP</th>
                </tr>
              </thead>
              <tbody>
                {imgMetrics.map((row) => (
                  <tr key={row.operating_point}>
                    <td>
                      <strong>{row.operating_point}</strong>
                    </td>
                    <td className="num">{(row.accuracy * 100).toFixed(2)}%</td>
                    <td className="num">{row.precision.toFixed(4)}</td>
                    <td className="num">{row.recall.toFixed(4)}</td>
                    <td className="num">
                      <strong>{row.f1.toFixed(4)}</strong>
                    </td>
                    <td className="num">
                      <strong>{row.auroc.toFixed(4)}</strong>
                    </td>
                    <td className="num">{(row.fpr * 100).toFixed(2)}%</td>
                    <td className="num">
                      {row.confusion_matrix.tn} / {row.confusion_matrix.fp} /{" "}
                      {row.confusion_matrix.fn} / {row.confusion_matrix.tp}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollableBox>
        </section>
      )}

      {/* SECTION 06: INFERENCE BENCHMARK & SMOKE TESTS */}
      {bench && (
        <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
            <div>
              <span className="card-index">06 / BENCHMARK SUY LUẬN &amp; KIỂM THỬ TÍCH HỢP (BƯỚC 9)</span>
              <h2>Hiệu năng thực đo trên {bench.device} ({bench.precision_mode})</h2>
              <p className="caption">
                Đo trên {bench.n_timed} ảnh {bench.input_size}, batch size = {bench.batch_size},{" "}
                {(bench.params / 1e6).toFixed(2)} triệu tham số · trọng số {bench.weights_size_mb} MB.
              </p>
            </div>
            {smokeTests && (
              <span className="badge badge-ready">
                Model {smokeTests.model.filter((t) => t.status === "PASS").length}/{smokeTests.model.length} PASS ·
                App {smokeTests.application.filter((t) => t.status === "PASS").length}/{smokeTests.application.length} PASS
              </span>
            )}
          </div>

          <div className="grid-4">
            <div className="metric-card">
              <span className="metric-label">E2E Trung bình</span>
              <span className="metric-value">{bench.e2e_mean_ms.toFixed(2)} ms</span>
              <span className="metric-sub">Pre {bench.preprocess_mean_ms} · Fwd {bench.forward_mean_ms} ms</span>
            </div>
            <div className="metric-card">
              <span className="metric-label">E2E P95</span>
              <span className="metric-value">{bench.e2e_p95_ms.toFixed(2)} ms</span>
              <span className="metric-sub">Post {bench.postprocess_mean_ms} ms</span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Peak VRAM</span>
              <span className="metric-value">{(bench.peak_vram_mb / 1024).toFixed(2)} GB</span>
              <span className="metric-sub">{bench.peak_vram_mb.toFixed(0)} MB ({bench.device})</span>
            </div>
            <div className="metric-card">
              <span className="metric-label">Dung lượng Checkpoint</span>
              <span className="metric-value">{bench.weights_size_mb.toFixed(1)} MB</span>
              <span className="metric-sub">{bench.params.toLocaleString("vi-VN")} tham số</span>
            </div>
          </div>

          {smokeTests && (
            <ScrollableBox className="table-wrap" cueText="Vuốt ngang để xem chi tiết kiểm thử →">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Bài kiểm thử ứng dụng (DTDAdapter)</th>
                    <th>Kỳ vọng</th>
                    <th>Trạng thái</th>
                    <th>Ghi chú thực đo</th>
                  </tr>
                </thead>
                <tbody>
                  {smokeTests.application.map((row) => (
                    <tr key={row.test_case}>
                      <td>
                        <strong>{row.test_case}</strong>
                      </td>
                      <td>{row.expected}</td>
                      <td>
                        <span className={`badge ${row.status === "PASS" ? "badge-ready" : "badge-missing"}`}>
                          {row.status}
                        </span>
                      </td>
                      <td>{row.notes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </ScrollableBox>
          )}
        </section>
      )}

      {/* SECTION 07: OFFICIAL FIGURES & QUALITATIVE GALLERY */}
      {(dtdFigures.length > 0 || swinFigures.length > 0) && (
        <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
            <div>
              <span className="card-index">
                07 / THƯ VIỆN BIỂU ĐỒ &amp; ĐỊNH TÍNH CHÍNH THỨC ({activeModelFigures.length} HÌNH)
              </span>
              <h2>
                Trực quan hóa kết quả{" "}
                {figureModel === "swin_uper"
                  ? "Swin-UPer · run_01_swin_uper_tuned"
                  : `DTD · ${runMeta?.run_id ?? "run_01_dtd_cltd_weighted"}`}
              </h2>
              <p className="caption">
                Ảnh gốc sinh tự động từ quá trình đánh giá chính thức và phục vụ trực tiếp từ{" "}
                <code className="code-inline">
                  {figureModel === "swin_uper"
                    ? "results/vietnam/swin_uper/run_01_swin_uper_tuned/figures/"
                    : "results/vietnam/dtd/run_01_dtd_cltd_weighted/figures/"}
                </code>
                .
              </p>
            </div>
            <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
              {swinFigures.length > 0 && (
                <div className="tab-bar" role="tablist" aria-label="Chọn mô hình xem thư viện hình">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={figureModel === "dtd"}
                    className={`tab-btn${figureModel === "dtd" ? " active" : ""}`}
                    onClick={() => {
                      setFigureModel("dtd");
                      setFigureCategory("all");
                      setSelectedFigureIdx(0);
                    }}
                  >
                    DTD ({dtdFigures.length})
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={figureModel === "swin_uper"}
                    className={`tab-btn${figureModel === "swin_uper" ? " active" : ""}`}
                    onClick={() => {
                      setFigureModel("swin_uper");
                      setFigureCategory("all");
                      setSelectedFigureIdx(0);
                    }}
                  >
                    Swin-UPer ({swinFigures.length})
                  </button>
                </div>
              )}
              <div className="tab-bar" role="tablist" aria-label="Lọc nhóm hình ảnh">
                {(
                  [
                    ["all", `Tất cả (${activeModelFigures.length})`],
                    [
                      "qualitative",
                      `Định tính (${activeModelFigures.filter((f) => f.category === "qualitative").length})`,
                    ],
                    [
                      "evaluation",
                      `Biểu đồ (${activeModelFigures.filter((f) => f.category === "evaluation").length})`,
                    ],
                  ] as const
                ).map(([cat, label]) => (
                  <button
                    key={cat}
                    type="button"
                    role="tab"
                    aria-selected={figureCategory === cat}
                    className={`tab-btn${figureCategory === cat ? " active" : ""}`}
                    onClick={() => {
                      setFigureCategory(cat);
                      setSelectedFigureIdx(0);
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="figure-selector-grid">
            {filteredFigures.map((fig, idx) => (
              <button
                key={fig.filename}
                type="button"
                className={`figure-chip${activeFigure?.filename === fig.filename ? " active" : ""}`}
                onClick={() => setSelectedFigureIdx(idx)}
              >
                <span className="figure-chip-cat">
                  {fig.category === "qualitative" ? "Định tính" : "Đánh giá"}
                </span>
                <strong>{fig.title}</strong>
              </button>
            ))}
          </div>

          {activeFigure && (
            <figure className="figure-stage">
              <img
                src={activeFigure.url}
                alt={activeFigure.title}
                loading="lazy"
              />
              <figcaption>
                <strong>{activeFigure.title}:</strong> {activeFigure.caption}{" "}
                (<code className="code-inline">{activeFigure.filename}</code>)
              </figcaption>
            </figure>
          )}
        </section>
      )}

      {/* SECTION 08: CVPR 2023 REPRODUCTION */}
      <section className="panel panel-stack" style={{ marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
          <div>
            <span className="card-index">08 / TÁI LẬP PAPER CVPR 2023</span>
            <h2>DocTamperV1 · Bảng 3, 5 và 7</h2>
            <p className="caption">
              Môi trường xác minh: {repro.gpu} · PyTorch {repro.torch} · commit{" "}
              <code className="code-inline">{repro.upstream_commit.slice(0, 8)}</code> ·{" "}
              {repro.total_evaluations.toLocaleString("vi-VN")} lượt đánh giá ảnh.
            </p>
          </div>
          <div className="tab-bar" role="tablist" aria-label="Chọn bảng tái lập CVPR 2023">
            {(
              [
                ["table3", "Bảng 3 (QF=75)"],
                ["table5", "Bảng 5 (QF=75/90)"],
                ["table7", "Bảng 7 (QF=75–90)"],
              ] as const
            ).map(([t, label]) => (
              <button
                key={t}
                type="button"
                role="tab"
                aria-selected={reproTab === t}
                className={`tab-btn${reproTab === t ? " active" : ""}`}
                onClick={() => setReproTab(t)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <ScrollableBox key={reproTab} className="table-wrap fade-in" cueText="Vuốt ngang để xem toàn bộ bảng tái lập →">
          {reproTab === "table3" && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Split</th>
                  <th className="num">Số ảnh</th>
                  <th className="num">IoU (Tái lập)</th>
                  <th className="num">IoU (Paper)</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1 (Tái lập)</th>
                  <th className="num">F1 (Paper)</th>
                  <th className="num">Tốc độ (img/s)</th>
                </tr>
              </thead>
              <tbody>
                {repro.table3.map((r) => (
                  <tr key={r.split}>
                    <td>
                      <strong>{r.split}</strong>
                    </td>
                    <td className="num">{r.samples.toLocaleString("vi-VN")}</td>
                    <td className="num">
                      <strong>{r.tampered_iou.toFixed(4)}</strong>
                    </td>
                    <td className="num">{r.paper_iou.toFixed(3)}</td>
                    <td className="num">{r.precision.toFixed(4)}</td>
                    <td className="num">{r.recall.toFixed(4)}</td>
                    <td className="num">
                      <strong>{r.f1.toFixed(4)}</strong>
                    </td>
                    <td className="num">{r.paper_f1.toFixed(3)}</td>
                    <td className="num">{r.images_per_sec.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {reproTab === "table5" && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Split</th>
                  <th className="num">JPEG QF</th>
                  <th className="num">Số ảnh</th>
                  <th className="num">IoU (Tái lập)</th>
                  <th className="num">IoU (Paper)</th>
                  <th className="num">F1-score</th>
                </tr>
              </thead>
              <tbody>
                {repro.table5.map((r) => (
                  <tr key={`${r.split}-${r.quality}`}>
                    <td>
                      <strong>{r.split}</strong>
                    </td>
                    <td className="num">QF={r.quality}</td>
                    <td className="num">{r.samples.toLocaleString("vi-VN")}</td>
                    <td className="num">
                      <strong>{r.tampered_iou.toFixed(4)}</strong>
                    </td>
                    <td className="num">{r.paper_iou.toFixed(2)}</td>
                    <td className="num">{r.f1.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {reproTab === "table7" && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Split</th>
                  <th className="num">JPEG QF</th>
                  <th className="num">Số ảnh</th>
                  <th className="num">IoU (Tái lập)</th>
                  <th className="num">IoU (Paper)</th>
                  <th className="num">F1-score</th>
                  <th className="num">Tốc độ (img/s)</th>
                </tr>
              </thead>
              <tbody>
                {repro.table7.map((r) => (
                  <tr key={`${r.split}-${r.quality}`}>
                    <td>
                      <strong>{r.split}</strong>
                    </td>
                    <td className="num">QF={r.quality}</td>
                    <td className="num">{r.samples.toLocaleString("vi-VN")}</td>
                    <td className="num">
                      <strong>{r.tampered_iou.toFixed(4)}</strong>
                    </td>
                    <td className="num">{r.paper_iou.toFixed(2)}</td>
                    <td className="num">{r.f1.toFixed(4)}</td>
                    <td className="num">{r.images_per_sec.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </ScrollableBox>
      </section>

      {/* SECTION 09: APPLICATION CONTRIBUTION & LIVE TELEMETRY */}
      <section className="panel panel-stack">
        <div>
          <span className="card-index">09 / ĐÓNG GÓP ỨNG DỤNG &amp; ĐO LƯỜNG THỰC TẾ</span>
          <h2>Đối tượng sử dụng, phạm vi áp dụng và độ trễ đo được</h2>
        </div>

        <div className="grid-2">
          <div>
            <h3>Đối tượng mục tiêu &amp; giá trị thực tiễn</h3>
            <ul className="req-list">
              {experiments.application_scope.intended_users.map((u) => (
                <li key={u}>{u}</li>
              ))}
            </ul>
            <p className="section-note" style={{ marginTop: "0.75rem" }}>
              {experiments.application_scope.practical_contribution}
            </p>
          </div>
          <div>
            <h3>Giới hạn &amp; bằng chứng độ trễ</h3>
            <ul className="req-list">
              {experiments.application_scope.limitations.map((lim) => (
                <li key={lim}>{lim}</li>
              ))}
            </ul>
            <div className="callout" style={{ marginTop: "0.85rem", fontSize: "0.85rem" }}>
              <strong>Độ trễ suy luận phiên hiện tại:</strong>{" "}
              {telemetry && telemetry.runs_recorded > 0 && telemetry.avg_total_ms !== null
                ? `${telemetry.runs_recorded} lượt chạy · trung bình ${telemetry.avg_total_ms.toFixed(1)} ms/ảnh.`
                : bench
                  ? `Chưa có lượt chạy inference thật nào trong phiên máy chủ này (mốc chuẩn ${bench.device} ${bench.precision_mode}: ${bench.e2e_mean_ms} ms/ảnh, P95 ${bench.e2e_p95_ms} ms).`
                  : "Chưa có lượt chạy inference thật nào trong phiên máy chủ này."}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
