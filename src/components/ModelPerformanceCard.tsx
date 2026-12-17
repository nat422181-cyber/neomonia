import { useState } from 'react';
import type { EvaluationMetrics, RocPoint } from '../types.ts';

interface ModelPerformanceCardProps {
  metrics: EvaluationMetrics | null;
  loading: boolean;
  error: string | null;
}

function formatPct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function RocCurvePlot({ rocCurve, auroc }: { rocCurve: RocPoint[]; auroc: number }) {
  const [hovered, setHovered] = useState<RocPoint | null>(null);

  const width = 320;
  const height = 240;
  const pad = { top: 16, right: 18, bottom: 38, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const toX = (fpr: number) => pad.left + fpr * plotW;
  const toY = (tpr: number) => pad.top + (1 - tpr) * plotH;

  const linePoints = rocCurve.map((p) => `${toX(p.fpr).toFixed(1)},${toY(p.tpr).toFixed(1)}`).join(' ');
  const areaPoints = `${toX(0)},${toY(0)} ${linePoints} ${toX(1)},${toY(0)}`;

  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-900">ROC curve</h3>
        <span className="text-xs font-mono tabular-nums text-slate-600">
          AUROC = {auroc.toFixed(3)}
        </span>
      </div>

      <div className="border border-slate-200 rounded-lg bg-slate-50/60 p-3">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full max-w-[340px] mx-auto block overflow-visible"
          role="img"
          aria-label={`ROC curve with area under curve ${auroc.toFixed(3)}`}
        >
          {/* Grid lines */}
          {ticks.map((t) => (
            <g key={t}>
              <line
                x1={pad.left}
                y1={toY(t)}
                x2={pad.left + plotW}
                y2={toY(t)}
                stroke="#e2e8f0"
                strokeWidth="1"
              />
              <line
                x1={toX(t)}
                y1={pad.top}
                x2={toX(t)}
                y2={pad.top + plotH}
                stroke="#e2e8f0"
                strokeWidth="1"
              />
              <text
                x={pad.left - 8}
                y={toY(t) + 3}
                textAnchor="end"
                className="fill-slate-500 text-[10px] font-mono"
              >
                {t.toFixed(1)}
              </text>
              <text
                x={toX(t)}
                y={pad.top + plotH + 14}
                textAnchor="middle"
                className="fill-slate-500 text-[10px] font-mono"
              >
                {t.toFixed(1)}
              </text>
            </g>
          ))}

          {/* Random baseline diagonal */}
          <line
            x1={toX(0)}
            y1={toY(0)}
            x2={toX(1)}
            y2={toY(1)}
            stroke="#94a3b8"
            strokeWidth="1.25"
            strokeDasharray="4 4"
          />

          {/* Shaded AUC area */}
          <polygon points={areaPoints} fill="rgba(37, 99, 235, 0.10)" />

          {/* ROC polyline */}
          <polyline
            fill="none"
            stroke="#2563eb"
            strokeWidth="2.25"
            strokeLinejoin="round"
            strokeLinecap="round"
            points={linePoints}
          />

          {/* Interactive data points */}
          {rocCurve.map((pt, idx) => (
            <circle
              key={idx}
              cx={toX(pt.fpr)}
              cy={toY(pt.tpr)}
              r={hovered === pt ? 4.5 : 3}
              fill={hovered === pt ? '#1d4ed8' : 'transparent'}
              stroke={hovered === pt ? '#ffffff' : 'transparent'}
              strokeWidth="1.5"
              className="cursor-crosshair"
              onMouseEnter={() => setHovered(pt)}
              onMouseLeave={() => setHovered(null)}
            />
          ))}

          {/* Axis labels */}
          <text
            x={pad.left + plotW / 2}
            y={height - 4}
            textAnchor="middle"
            className="fill-slate-600 text-[10.5px] font-medium"
          >
            False Positive Rate (1 - Specificity)
          </text>
          <text
            x={12}
            y={pad.top + plotH / 2}
            textAnchor="middle"
            transform={`rotate(-90 12 ${pad.top + plotH / 2})`}
            className="fill-slate-600 text-[10.5px] font-medium"
          >
            True Positive Rate (Recall)
          </text>
        </svg>

        <div className="mt-2 min-h-[18px] text-center text-[11px] font-mono tabular-nums text-slate-500">
          {hovered ? (
            <span>
              Threshold {hovered.threshold.toFixed(2)} · TPR {(hovered.tpr * 100).toFixed(0)}% · FPR {(hovered.fpr * 100).toFixed(0)}%
            </span>
          ) : (
            <span>Dashed line indicates random chance (AUROC = 0.500)</span>
          )}
        </div>
      </div>
    </div>
  );
}

export function ModelPerformanceCard({ metrics, loading, error }: ModelPerformanceCardProps) {
  return (
    <section
      aria-labelledby="model-performance-heading"
      className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 space-y-6"
    >
      <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-2 border-b border-slate-200 pb-4">
        <div>
          <h2 id="model-performance-heading" className="text-lg font-semibold text-slate-900">
            Model performance
          </h2>
          <p className="mt-0.5 text-sm text-slate-600">
            Evaluated on an independent held-out test set without retraining.
          </p>
        </div>
        {metrics && (
          <div className="text-xs text-slate-500 font-mono tabular-nums">
            Seed {metrics.seed} · {metrics.baseModel}
          </div>
        )}
      </div>

      {loading && (
        <div className="py-6 text-sm text-slate-500">Loading saved evaluation metrics...</div>
      )}

      {error && !loading && (
        <div className="p-4 rounded-lg border border-rose-200 bg-rose-50 text-sm text-rose-800">
          {error}
        </div>
      )}

      {metrics && !loading && (
        <>
          {/* Dataset split counts */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm bg-slate-50 border border-slate-200 rounded-lg px-4 py-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-600">Training images</span>
              <span className="font-mono tabular-nums font-medium text-slate-900">
                14,372 Normal / 14,372 Pneumonia (28,744 total)
              </span>
            </div>
            <div className="flex items-center justify-between gap-2 sm:border-l sm:border-slate-200 sm:pl-4">
              <span className="text-slate-600">Held-out test set</span>
              <span className="font-mono tabular-nums font-medium text-slate-900">
                {metrics.testCounts.normal} Normal / {metrics.testCounts.pneumonia} Pneumonia ({metrics.testCounts.total} total)
              </span>
            </div>
          </div>

          {/* 6 Evaluation Metrics */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
            {[
              { label: 'Accuracy', value: formatPct(metrics.accuracy) },
              { label: 'Precision', value: formatPct(metrics.precision) },
              { label: 'Recall (Sensitivity)', value: formatPct(metrics.recall) },
              { label: 'Specificity', value: formatPct(metrics.specificity) },
              { label: 'F1 score', value: formatPct(metrics.f1Score) },
              { label: 'AUROC', value: metrics.auroc.toFixed(3) },
            ].map((stat) => (
              <div
                key={stat.label}
                className="border border-slate-200 rounded-lg px-3.5 py-3 bg-white"
              >
                <div className="text-xs text-slate-500 truncate">{stat.label}</div>
                <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
                  {stat.value}
                </div>
              </div>
            ))}
          </div>

          {/* ROC Curve */}
          <div className="pt-2 max-w-md mx-auto">
            <RocCurvePlot rocCurve={metrics.rocCurve} auroc={metrics.auroc} />
          </div>
        </>
      )}
    </section>
  );
}
