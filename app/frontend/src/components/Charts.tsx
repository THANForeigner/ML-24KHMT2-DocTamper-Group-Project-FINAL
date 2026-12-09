import { useState } from "react";
import type { ExperimentsData, MultiModelEntry } from "../types";
import { ScrollableBox } from "./ScrollableBox";

export type MultiModelView = "all" | "generation" | "copymove" | "splicing" | "q75" | "val";
export type MultiModelMetric = "f1" | "iou" | "precision" | "recall";

interface MultiModelBarChartProps {
  models: MultiModelEntry[];
  view: MultiModelView;
  metric: MultiModelMetric;
}

function getMultiModelValue(
  model: MultiModelEntry,
  view: MultiModelView,
  metric: MultiModelMetric,
): { value: number | null; note: string } {
  if (view === "q75") {
    if (!model.robustness) {
      return {
        value: null,
        note: model.status === "val_only" ? "Chưa bàn giao CSV test" : "Không đánh giá QF=75",
      };
    }
    return {
      value: model.robustness.q75_f1,
      note: `Giữ lại ${(model.robustness.q75_retention * 100).toFixed(1)}% (drop ${model.robustness.q75_drop.toFixed(4)})`,
    };
  }
  if (view === "val") {
    if (!model.val) {
      return {
        value: null,
        note: model.status === "zeroshot" ? "Zero-shot (không huấn luyện VN)" : "Chưa có dữ liệu Val",
      };
    }
    const v = metric === "iou" ? model.val.val_iou : model.val.val_f1;
    const ep = model.val.best_epoch !== null ? `Epoch ${model.val.best_epoch}` : "Best";
    return {
      value: v,
      note: `${ep} · Val F1 ${model.val.val_f1.toFixed(4)} · Val IoU ${model.val.val_iou.toFixed(4)}`,
    };
  }
  if (!model.test) {
    return {
      value: null,
      note: "Chưa bàn giao CSV test (Val F1 = 0.6385)",
    };
  }
  const bucket = model.test[view];
  return {
    value: bucket[metric],
    note: `F1 ${bucket.f1.toFixed(4)} · IoU ${bucket.iou.toFixed(4)} · P ${bucket.precision.toFixed(4)} · R ${bucket.recall.toFixed(4)}`,
  };
}

export function MultiModelBarChart({ models, view, metric }: MultiModelBarChartProps) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [pinnedId, setPinnedId] = useState<string | null>(null);

  const width = 720;
  const rowHeight = 52;
  const padLeft = 176;
  const padRight = 104;
  const padTop = 16;
  const padBottom = 34;
  const chartWidth = width - padLeft - padRight;
  const height = padTop + models.length * rowHeight + padBottom;
  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  const rows = models.map((m) => ({
    model: m,
    ...getMultiModelValue(m, view, metric),
  }));

  const maxVal = rows.reduce((acc, r) => (r.value !== null && r.value > acc ? r.value : acc), -1);
  const activeId = hoveredId ?? pinnedId;
  const activeRow = rows.find((r) => r.model.checkpoint_id === activeId);

  const metricLabel =
    view === "q75"
      ? "F1 ở QF=75"
      : view === "val"
        ? metric === "iou"
          ? "Val IoU"
          : "Val F1"
        : metric.toUpperCase();

  const togglePinned = (id: string) => {
    setPinnedId((prev) => (prev === id ? null : id));
  };

  return (
    <div className="chart-block">
      <div className="chart-header-row">
        <div className="chart-legend" style={{ marginBottom: 0 }}>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#11665e" }} />
            RGB + DCT (DTD / CAT-Net)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#256d85" }} />
            Thuần RGB (Swin-UPer / PSCC-Net)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#c08427" }} />
            RGB + Edge/Noise (MVSS-Net)
          </span>
        </div>
        <div className="chart-readout" aria-live="polite">
          {activeRow ? (
            <>
              <strong>{activeRow.model.short_name}:</strong>{" "}
              {activeRow.value !== null ? (
                <>
                  <strong>{activeRow.value.toFixed(4)}</strong> · {activeRow.note}
                </>
              ) : (
                <span>{activeRow.note}</span>
              )}
            </>
          ) : (
            <span>Di chuột, nhấn hoặc dùng Tab lên từng mô hình để xem chi tiết ({metricLabel})</span>
          )}
        </div>
      </div>

      <ScrollableBox className="chart-scroll-wrap" cueText="Vuốt ngang để xem đầy đủ biểu đồ 6 mô hình →">
        <svg
          className="chart-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="group"
          aria-label={`Biểu đồ so sánh 6 mô hình theo ${metricLabel}`}
        >
          {ticks.map((t) => {
            const x = padLeft + t * chartWidth;
            return (
              <g key={t}>
                <line
                  x1={x}
                  y1={padTop}
                  x2={x}
                  y2={height - padBottom}
                  stroke="#e3e7e1"
                  strokeWidth="1"
                />
                <text
                  x={x}
                  y={height - 10}
                  textAnchor="middle"
                  fontSize="12"
                  fill="#536570"
                  fontFamily="Space Grotesk, sans-serif"
                >
                  {t.toFixed(2)}
                </text>
              </g>
            );
          })}

          {rows.map((row, idx) => {
            const { model, value, note } = row;
            const y0 = padTop + idx * rowHeight + 8;
            const isHot = activeId === model.checkpoint_id;
            const isLeader = value !== null && maxVal > 0 && Math.abs(value - maxVal) < 1e-6;
            const barW = value !== null ? Math.max(3, value * chartWidth) : 0;

            return (
              <g
                key={model.checkpoint_id}
                tabIndex={0}
                role="button"
                aria-pressed={pinnedId === model.checkpoint_id}
                aria-label={`${model.name}: ${value !== null ? `${metricLabel} ${value.toFixed(4)}` : note}`}
                onMouseEnter={() => setHoveredId(model.checkpoint_id)}
                onMouseLeave={() => setHoveredId(null)}
                onFocus={() => setHoveredId(model.checkpoint_id)}
                onBlur={() => setHoveredId(null)}
                onClick={() => togglePinned(model.checkpoint_id)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    togglePinned(model.checkpoint_id);
                  }
                }}
                style={{ cursor: "pointer" }}
              >
                <rect
                  x={4}
                  y={y0 - 6}
                  width={width - 8}
                  height={44}
                  rx="8"
                  fill={isHot ? "#eef4f1" : "transparent"}
                />
                <text
                  x={padLeft - 12}
                  y={y0 + 13}
                  textAnchor="end"
                  fontSize="12.5"
                  fontWeight={isLeader ? "700" : "600"}
                  fill="#172c35"
                >
                  {model.short_name}
                </text>
                <text
                  x={padLeft - 12}
                  y={y0 + 28}
                  textAnchor="end"
                  fontSize="10.5"
                  fill="#5e6f78"
                >
                  {model.input_modality}
                </text>

                {value !== null ? (
                  <>
                    <rect
                      x={padLeft}
                      y={y0 + 6}
                      width={chartWidth}
                      height={20}
                      rx="5"
                      fill="#f1f4ef"
                    />
                    <rect
                      className="chart-bar"
                      x={padLeft}
                      y={y0 + 6}
                      width={barW}
                      height={20}
                      rx="5"
                      fill={model.color}
                      fillOpacity={isHot ? 1 : 0.9}
                    />
                    <text
                      x={padLeft + barW + 8}
                      y={y0 + 20}
                      fontSize="12.5"
                      fontWeight={isLeader ? "700" : "600"}
                      fill={isLeader ? "#0b4e49" : "#172c35"}
                      fontFamily="Space Grotesk, sans-serif"
                    >
                      {value.toFixed(4)}
                      {isLeader ? " ★" : ""}
                    </text>
                  </>
                ) : (
                  <>
                    <rect
                      x={padLeft}
                      y={y0 + 6}
                      width={chartWidth}
                      height={20}
                      rx="5"
                      fill="#f7f8f5"
                      stroke="#cfd7d2"
                      strokeDasharray="4 4"
                    />
                    <text
                      x={padLeft + 10}
                      y={y0 + 20}
                      fontSize="11.5"
                      fill="#6b7a82"
                      fontStyle="italic"
                    >
                      {note}
                    </text>
                  </>
                )}
              </g>
            );
          })}
        </svg>
      </ScrollableBox>
    </div>
  );
}

interface ComparisonBarChartProps {
  rows: ExperimentsData["vn_comparison"];
  metric: "iou" | "f1" | "recall" | "precision";
}

export function ComparisonBarChart({ rows, metric }: ComparisonBarChartProps) {
  const [hovered, setHovered] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(null);
  const width = 680;
  const rowHeight = 64;
  const padLeft = 152;
  const padRight = 72;
  const padTop = 18;
  const padBottom = 34;
  const chartWidth = width - padLeft - padRight;
  const height = padTop + rows.length * rowHeight + padBottom;
  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  const activeCategory = hovered ?? pinned;
  const activeRow = rows.find((r) => r.category === activeCategory);

  const togglePinned = (category: string) => {
    setPinned((prev) => (prev === category ? null : category));
  };

  return (
    <div className="chart-block">
      <div className="chart-header-row">
        <div className="chart-legend" style={{ marginBottom: 0 }}>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#9bb5ae" }} />
            Pretrained DTD (Zero-shot)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#11665e" }} />
            Fine-tuned DTD (VN)
          </span>
        </div>
        <div className="chart-readout" aria-live="polite">
          {activeRow ? (
            <>
              <strong>{activeRow.label}:</strong> Pre {activeRow.pretrained[metric].toFixed(4)} → FT{" "}
              <strong>{activeRow.finetuned[metric].toFixed(4)}</strong> (Δ{" "}
              {activeRow.finetuned[metric] - activeRow.pretrained[metric] >= 0 ? "+" : ""}
              {(activeRow.finetuned[metric] - activeRow.pretrained[metric]).toFixed(4)})
            </>
          ) : (
            <span>Di chuột, nhấn hoặc dùng Tab lên từng nhóm để xem độ chênh lệch</span>
          )}
        </div>
      </div>
      <ScrollableBox className="chart-scroll-wrap" cueText="Vuốt ngang để xem đầy đủ biểu đồ →">
        <svg
          className="chart-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="group"
          aria-label={`Biểu đồ so sánh ${metric.toUpperCase()} giữa Pretrained và Fine-tuned DTD`}
        >
        {ticks.map((t) => {
          const x = padLeft + t * chartWidth;
          return (
            <g key={t}>
              <line x1={x} y1={padTop} x2={x} y2={height - padBottom} stroke="#e3e7e1" strokeWidth="1" />
              <text
                x={x}
                y={height - 10}
                textAnchor="middle"
                fontSize="12"
                fill="#536570"
                fontFamily="Space Grotesk, sans-serif"
              >
                {t.toFixed(2)}
              </text>
            </g>
          );
        })}

        {rows.map((row, idx) => {
          const y0 = padTop + idx * rowHeight + 8;
          const preVal = row.pretrained[metric];
          const ftVal = row.finetuned[metric];
          const preW = Math.max(2, preVal * chartWidth);
          const ftW = Math.max(2, ftVal * chartWidth);
          const isHot = activeCategory === row.category;

          return (
            <g
              key={row.category}
              tabIndex={0}
              role="button"
              aria-pressed={pinned === row.category}
              aria-label={`${row.label}: Pretrained ${metric.toUpperCase()} ${preVal.toFixed(4)}, Fine-tuned ${ftVal.toFixed(4)}`}
              onMouseEnter={() => setHovered(row.category)}
              onMouseLeave={() => setHovered(null)}
              onFocus={() => setHovered(row.category)}
              onBlur={() => setHovered(null)}
              onClick={() => togglePinned(row.category)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  togglePinned(row.category);
                }
              }}
              style={{ cursor: "pointer" }}
            >
              <rect
                x={4}
                y={y0 - 10}
                width={width - 8}
                height={58}
                rx="8"
                fill={isHot ? "#eef4f1" : "transparent"}
              />
              <text
                x={padLeft - 12}
                y={y0 + 21}
                textAnchor="end"
                fontSize="12"
                fontWeight="600"
                fill="#172c35"
              >
                {row.label}
              </text>

              <rect className="chart-bar" x={padLeft} y={y0} width={preW} height={15} rx="4" fill="#9bb5ae" />
              <text
                x={padLeft + preW + 6}
                y={y0 + 12}
                fontSize="12"
                fill="#536570"
                fontFamily="Space Grotesk, sans-serif"
              >
                {preVal.toFixed(4)}
              </text>

              <rect
                className="chart-bar"
                x={padLeft}
                y={y0 + 19}
                width={ftW}
                height={15}
                rx="4"
                fill={isHot ? "#0b4e49" : "#11665e"}
              />
              <text
                x={padLeft + ftW + 6}
                y={y0 + 31}
                fontSize="12"
                fontWeight="700"
                fill="#0b4e49"
                fontFamily="Space Grotesk, sans-serif"
              >
                {ftVal.toFixed(4)}
              </text>
            </g>
          );
        })}
      </svg>
      </ScrollableBox>
    </div>
  );
}

interface RobustnessLineChartProps {
  rows: ExperimentsData["vn_robustness_jpeg"]["rows"];
}

export function RobustnessLineChart({ rows }: RobustnessLineChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [pinnedIdx, setPinnedIdx] = useState<number | null>(null);
  const width = 460;
  const height = 240;
  const pad = { top: 28, right: 24, bottom: 38, left: 52 };
  const insetLeft = 36;
  const insetRight = 24;
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const innerW = plotW - insetLeft - insetRight;

  const xAt = (i: number) =>
    pad.left + insetLeft + (rows.length > 1 ? (i / (rows.length - 1)) * innerW : innerW / 2);
  const yAt = (val: number) => pad.top + (1 - val) * plotH;

  const f1Points = rows.map((r, i) => `${xAt(i)},${yAt(r.f1)}`).join(" ");
  const iouPoints = rows.map((r, i) => `${xAt(i)},${yAt(r.iou)}`).join(" ");
  const activeIdx = hoveredIdx ?? pinnedIdx;
  const active = activeIdx !== null ? rows[activeIdx] : null;

  const togglePinnedIdx = (idx: number) => {
    setPinnedIdx((prev) => (prev === idx ? null : idx));
  };

  return (
    <div className="chart-block">
      <div className="chart-header-row">
        <div className="chart-legend" style={{ marginBottom: 0 }}>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#11665e" }} />
            F1-score
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#b45b20" }} />
            IoU
          </span>
        </div>
        <div className="chart-readout" aria-live="polite">
          {active ? (
            <>
              <strong>{active.quality}:</strong> F1 {active.f1.toFixed(4)} · IoU{" "}
              {active.iou.toFixed(4)} · P {active.precision.toFixed(4)} · R{" "}
              {active.recall.toFixed(4)}
            </>
          ) : (
            <span>Di chuột, nhấn hoặc dùng Tab lên từng mốc nén</span>
          )}
        </div>
      </div>
      <ScrollableBox className="chart-scroll-wrap chart-scroll-compact" cueText="Vuốt ngang để xem đầy đủ biểu đồ →">
        <svg
          className="chart-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="group"
          aria-label="Biểu đồ độ bền vững nén JPEG của Fine-tuned DTD"
        >
        {[0, 0.25, 0.5, 0.75, 1.0].map((v) => (
          <g key={v}>
            <line x1={pad.left} y1={yAt(v)} x2={width - pad.right} y2={yAt(v)} stroke="#e3e7e1" strokeWidth="1" />
            <text
              x={pad.left - 8}
              y={yAt(v) + 4}
              textAnchor="end"
              fontSize="13"
              fill="#536570"
              fontFamily="Space Grotesk, sans-serif"
            >
              {v.toFixed(2)}
            </text>
          </g>
        ))}

        <polyline fill="none" stroke="#11665e" strokeWidth="3" points={f1Points} />
        <polyline fill="none" stroke="#b45b20" strokeWidth="2.5" strokeDasharray="6 4" points={iouPoints} />

        {rows.map((r, i) => {
          const x = xAt(i);
          const isHot = activeIdx === i;
          return (
            <g
              key={r.quality}
              tabIndex={0}
              role="button"
              aria-pressed={pinnedIdx === i}
              aria-label={`${r.quality}: F1 ${r.f1.toFixed(4)}, IoU ${r.iou.toFixed(4)}`}
              onMouseEnter={() => setHoveredIdx(i)}
              onMouseLeave={() => setHoveredIdx(null)}
              onFocus={() => setHoveredIdx(i)}
              onBlur={() => setHoveredIdx(null)}
              onClick={() => togglePinnedIdx(i)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  togglePinnedIdx(i);
                }
              }}
              style={{ cursor: "pointer" }}
            >
              <rect x={x - 36} y={pad.top} width={72} height={plotH} fill="transparent" />
              {isHot && (
                <line
                  x1={x}
                  y1={pad.top}
                  x2={x}
                  y2={height - pad.bottom}
                  stroke="#11665e"
                  strokeOpacity="0.25"
                  strokeWidth="2"
                />
              )}
              <circle
                cx={x}
                cy={yAt(r.f1)}
                r={isHot ? 7 : 5.5}
                fill="#11665e"
                stroke="#fffefa"
                strokeWidth="2"
              />
              <text
                x={x}
                y={yAt(r.f1) - 10}
                textAnchor="middle"
                fontSize="13"
                fontWeight="700"
                fill="#0b4e49"
                fontFamily="Space Grotesk, sans-serif"
              >
                {r.f1.toFixed(3)}
              </text>

              <circle
                cx={x}
                cy={yAt(r.iou)}
                r={isHot ? 6.5 : 5}
                fill="#b45b20"
                stroke="#fffefa"
                strokeWidth="2"
              />
              <text
                x={x}
                y={yAt(r.iou) + 18}
                textAnchor="middle"
                fontSize="13"
                fontWeight="700"
                fill="#b45b20"
                fontFamily="Space Grotesk, sans-serif"
              >
                {r.iou.toFixed(3)}
              </text>

              <text
                x={x}
                y={height - 10}
                textAnchor="middle"
                fontSize="13"
                fontWeight="600"
                fill="#172c35"
                fontFamily="Space Grotesk, sans-serif"
              >
                {r.quality}
              </text>
            </g>
          );
        })}
      </svg>
      </ScrollableBox>
    </div>
  );
}

interface TrainingCurveChartProps {
  history: ExperimentsData["vn_training_history"];
}

export function TrainingCurveChart({ history }: TrainingCurveChartProps) {
  const [hoveredEpoch, setHoveredEpoch] = useState<number | null>(null);
  const [pinnedEpoch, setPinnedEpoch] = useState<number | null>(null);
  const width = 680;
  const height = 256;
  const pad = { top: 28, right: 28, bottom: 40, left: 54 };
  const insetX = 18;
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const innerW = plotW - insetX * 2;

  const maxEpoch = history[history.length - 1]?.epoch ?? 30;
  const xAt = (epoch: number) => pad.left + insetX + ((epoch - 1) / Math.max(1, maxEpoch - 1)) * innerW;
  const yAt = (val: number) => pad.top + (1 - val) * plotH;

  const f1Line = history.map((h) => `${xAt(h.epoch)},${yAt(h.val_f1)}`).join(" ");
  const iouLine = history.map((h) => `${xAt(h.epoch)},${yAt(h.val_iou)}`).join(" ");
  const lossLine = history.map((h) => `${xAt(h.epoch)},${yAt(h.train_loss)}`).join(" ");
  const bestEpoch = history.reduce((acc, cur) => (cur.val_f1 > acc.val_f1 ? cur : acc), history[0]);
  const selectedEpoch = hoveredEpoch ?? pinnedEpoch;
  const active = history.find((h) => h.epoch === selectedEpoch) ?? bestEpoch;

  const selectEpochFromClientX = (svgEl: SVGSVGElement, clientX: number, pin: boolean) => {
    const rect = svgEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const svgX = ((clientX - rect.left) / rect.width) * width;
    const minX = pad.left + insetX;
    const ratio = Math.min(1, Math.max(0, (svgX - minX) / Math.max(1, innerW)));
    const idx = Math.round(ratio * (history.length - 1));
    const chosen = history[idx]?.epoch ?? bestEpoch.epoch;
    if (pin) {
      setPinnedEpoch(chosen);
    } else {
      setHoveredEpoch(chosen);
    }
  };

  const stepEpoch = (delta: number) => {
    const cur = selectedEpoch ?? bestEpoch.epoch;
    const next = Math.min(maxEpoch, Math.max(1, cur + delta));
    setHoveredEpoch(null);
    setPinnedEpoch(next);
  };

  return (
    <div className="chart-block">
      <div className="chart-header-row">
        <div className="chart-legend" style={{ marginBottom: 0 }}>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#11665e" }} />
            Val F1
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#5f9c92" }} />
            Val IoU
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#b45b20" }} />
            Train Loss
          </span>
        </div>
        <div className="chart-readout" aria-live="polite">
          <strong>Epoch {active.epoch}:</strong> Val F1{" "}
          <strong>{active.val_f1.toFixed(4)}</strong> · Val IoU {active.val_iou.toFixed(4)} · Loss{" "}
          {active.train_loss.toFixed(4)}
          {active.saved_best ? " · Lưu Best" : ""}
        </div>
      </div>
      <p className="caption" style={{ margin: "-0.15rem 0 0" }}>
        Di chuột, chạm hoặc dùng phím mũi tên ← → trên biểu đồ để đối chiếu từng epoch.
      </p>
      <ScrollableBox className="chart-scroll-wrap" cueText="Vuốt ngang để xem đầy đủ biểu đồ →">
        <svg
          className="chart-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="group"
          aria-label="Đường cong huấn luyện 30 epoch của DTD trên VN-DocTampered"
        >
        {[0, 0.25, 0.5, 0.75, 1.0].map((v) => (
          <g key={v}>
            <line x1={pad.left} y1={yAt(v)} x2={width - pad.right} y2={yAt(v)} stroke="#e3e7e1" strokeWidth="1" />
            <text
              x={pad.left - 8}
              y={yAt(v) + 4}
              textAnchor="end"
              fontSize="13"
              fill="#536570"
              fontFamily="Space Grotesk, sans-serif"
            >
              {v.toFixed(2)}
            </text>
          </g>
        ))}

        {[1, 5, 10, 15, 20, 25, 30].map((ep) => (
          <text
            key={ep}
            x={xAt(ep)}
            y={height - 10}
            textAnchor="middle"
            fontSize="12"
            fill="#536570"
            fontFamily="Space Grotesk, sans-serif"
          >
            E{ep}
          </text>
        ))}

        <polyline fill="none" stroke="#b45b20" strokeWidth="2" strokeDasharray="5 4" points={lossLine} />
        <polyline fill="none" stroke="#5f9c92" strokeWidth="2.2" points={iouLine} />
        <polyline fill="none" stroke="#11665e" strokeWidth="3" points={f1Line} />

        <line
          x1={xAt(active.epoch)}
          y1={pad.top}
          x2={xAt(active.epoch)}
          y2={height - pad.bottom}
          stroke="#b45b20"
          strokeOpacity="0.35"
          strokeDasharray="3 3"
        />

        <rect
          tabIndex={0}
          role="slider"
          aria-label="Chọn epoch trên đường cong huấn luyện bằng phím mũi tên trái phải hoặc chạm"
          aria-valuemin={1}
          aria-valuemax={maxEpoch}
          aria-valuenow={active.epoch}
          aria-valuetext={`Epoch ${active.epoch}: Val F1 ${active.val_f1.toFixed(4)}, Val IoU ${active.val_iou.toFixed(4)}, Loss ${active.train_loss.toFixed(4)}`}
          x={pad.left}
          y={pad.top}
          width={plotW}
          height={plotH}
          fill="transparent"
          style={{ cursor: "pointer" }}
          onMouseMove={(e) => {
            const svg = e.currentTarget.ownerSVGElement;
            if (svg) selectEpochFromClientX(svg, e.clientX, false);
          }}
          onMouseLeave={() => setHoveredEpoch(null)}
          onClick={(e) => {
            const svg = e.currentTarget.ownerSVGElement;
            if (svg) selectEpochFromClientX(svg, e.clientX, true);
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") {
              e.preventDefault();
              stepEpoch(-1);
            } else if (e.key === "ArrowRight") {
              e.preventDefault();
              stepEpoch(1);
            } else if (e.key === "Home") {
              e.preventDefault();
              setHoveredEpoch(null);
              setPinnedEpoch(1);
            } else if (e.key === "End") {
              e.preventDefault();
              setHoveredEpoch(null);
              setPinnedEpoch(maxEpoch);
            }
          }}
        />

        <circle
          cx={xAt(active.epoch)}
          cy={yAt(active.val_f1)}
          r="6"
          fill="#b45b20"
          stroke="#fffefa"
          strokeWidth="2.5"
        />
        <text
          x={active.epoch > 22 ? xAt(active.epoch) - 10 : xAt(active.epoch) + 10}
          y={yAt(active.val_f1) - 10}
          textAnchor={active.epoch > 22 ? "end" : "start"}
          fontSize="12"
          fontWeight="700"
          fill="#b45b20"
          fontFamily="Space Grotesk, sans-serif"
        >
          E{active.epoch} · {active.val_f1.toFixed(4)}
        </text>
      </svg>
      </ScrollableBox>
    </div>
  );
}
