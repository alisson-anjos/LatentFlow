import { ModelAtlas } from './atlas/ModelAtlas';
import { IgnoredTargetsModal } from './IgnoredTargetsModal';
import { SampleLossChart, type SampleLossPoint } from './SampleLossChart';
import { trainingNotice } from '../lib/trainingNotice';
import {
  Activity,
  ListFilter,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  ExternalLink,
  Flame,
  Maximize2,
  RotateCcw,
  Terminal,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useI18n } from '../i18n';
import { AlignmentPlot } from './AlignmentPlot';
import { ArtifactMedia } from './ArtifactMedia';
import { SampleCompareView, type SampleCompareMode } from './SampleCompareView';
import { StepSamples } from './StepSamples';
import { ErrorFix } from './ErrorFix';
import PreviewGallery, { type GalleryEntry } from './PreviewGallery';
import type { LogEntry, NodeMetricSnapshot, SamplePreview, StepMetric, StepSampleRef } from '../types/graph';

interface TelemetryDockProps {
  open: boolean;
  /** Phone layout: the dock takes the whole screen below the top bar and cannot collapse. */
  fill?: boolean;
  /** Phone layout: the summary strip shows step, ETA and loss on their own row above the actions. */
  stacked?: boolean;
  onToggle: () => void;
  isRunning: boolean;
  backendEngine: string;
  isAlignmentWorkflow?: boolean;
  activeRunId?: string | null;
  phaseProgress?: { phase: string; label: string; percent: number; detail?: string } | null;
  metrics: StepMetric[];
  samples: SamplePreview[];
  logs: LogEntry[];
  onNotice: (level: LogEntry["level"], message: string) => void;
  perNodeMetrics?: Record<string, NodeMetricSnapshot>;
  selectedNodeId?: string | null;
  nodeLabels?: Record<string, string>;
}

type MetricSeriesKey = 'loss' | 'grad_norm' | 'lr' | 'psnr' | 'step_ms' | 'vram_mb' | 'gpu_temp' | 'gpu_power' | 'blocks' | 'align';
type XAxisMode = 'step' | 'time';

const METRIC_META: Record<
  MetricSeriesKey,
  { label: string; short: string; color: string; unit: string; digits: number }
> = {
  loss: { label: 'Loss', short: 'Loss', color: '#34d399', unit: '', digits: 4 },
  grad_norm: { label: 'Grad Norm', short: 'Grad', color: '#fbbf24', unit: '', digits: 3 },
  lr: { label: 'Learning Rate', short: 'LR', color: '#a78bfa', unit: '', digits: 6 },
  psnr: { label: 'PSNR', short: 'PSNR', color: '#38bdf8', unit: ' dB', digits: 2 },
  step_ms: { label: 'Step Time', short: 'ms/step', color: '#fb923c', unit: ' ms', digits: 0 },
  vram_mb: { label: 'VRAM', short: 'VRAM', color: '#f472b6', unit: ' MB', digits: 0 },
  gpu_temp: { label: 'GPU Temp', short: 'Temp', color: '#f87171', unit: '°C', digits: 0 },
  gpu_power: { label: 'GPU Power', short: 'Power', color: '#facc15', unit: ' W', digits: 0 },
  blocks: { label: 'Block Activity Heatmap', short: 'Blocks', color: '#f97316', unit: '', digits: 4 },
  align: { label: "Plato's Key Token Alignment", short: 'Align', color: '#22d3ee', unit: '', digits: 4 },
};

function formatElapsed(sec: number): string {
  if (sec < 60) return `${Math.round(sec)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  if (m < 60) return `${m}m${s.toString().padStart(2, '0')}s`;
  const h = Math.floor(m / 60);
  return `${h}h${(m % 60).toString().padStart(2, '0')}m`;
}

function extractCheckpointStepTag(filename: string, kind: string): { label: string; isFinal: boolean } {
  const low = filename.toLowerCase();
  const ep = low.match(/epoch0*(\d+)/);
  const st = low.match(/step0*(\d+)/);
  if (ep && st) return { label: `Ep ${ep[1]} · Step ${st[1]}`, isFinal: false };
  if (st) return { label: `Step ${st[1]}`, isFinal: false };
  if (kind === 'optimizer_state' || low.includes('latest_optimizer')) {
    return { label: 'Latest', isFinal: false };
  }
  if (kind === 'platos_key') return { label: 'Key', isFinal: true };
  return { label: 'FINAL', isFinal: true };
}

function getMetricValue(m: StepMetric, key: MetricSeriesKey): number | null {
  if (key === 'blocks' || key === 'align') return null;
  const v = m[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

interface StepArtifact extends StepSampleRef {
  step: number;
  batch: StepSampleRef[];
}

const LEGACY_X0_LABEL = 'predicted x0 of the last training sample';
const isPredictedX0 = (sample: SamplePreview) =>
  sample.preview_kind === 'predicted_x0' || sample.prompt === LEGACY_X0_LABEL;

interface InteractiveChartProps {
  metrics: StepMetric[];
  series: MetricSeriesKey;
  xAxis: XAxisMode;
  smoothing: number;
  showRaw: boolean;
  logScale: boolean;
  clipOutliers: boolean;
  zoomRange: [number, number] | null;
  onZoomChange: (range: [number, number] | null) => void;
  onOpenSample: (sample: StepArtifact) => void;
  height?: number;
}

function InteractiveMetricChart({
  metrics,
  series,
  xAxis,
  smoothing,
  showRaw,
  logScale,
  clipOutliers,
  zoomRange,
  onZoomChange,
  onOpenSample,
  height = 96,
}: InteractiveChartProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [pinnedIdx, setPinnedIdx] = useState<number | null>(null);
  const [dragStartFrac, setDragStartFrac] = useState<number | null>(null);
  const [dragCurrFrac, setDragCurrFrac] = useState<number | null>(null);

  const meta = METRIC_META[series];

  // Build cumulative elapsed seconds + EMA series over full data before slicing zoom window
  const enriched = useMemo(() => {
    let cumSec = 0;
    const t0 = metrics[0]?.created_at ?? null;
    let ema: number | null = null;
    let emaNum = 0;
    let emaDen = 0;
    const alpha = Math.max(0.01, 1 - smoothing);
    const decay = 1 - alpha;
    return metrics.map((m, idx) => {
      if (t0 && typeof m.created_at === 'number' && m.created_at >= t0) {
        cumSec = m.created_at - t0;
      } else {
        cumSec += (m.step_ms || 0) / 1000;
      }
      const raw = getMetricValue(m, series);
      if (raw !== null) {
        // TensorBoard / Adam bias-corrected EMA so a noisy first point never biases the left side of the curve
        emaNum = decay * emaNum + alpha * raw;
        emaDen = decay * emaDen + alpha;
        ema = emaDen > 0 ? emaNum / emaDen : raw;
      }
      return {
        idx,
        m,
        elapsedSec: cumSec,
        raw,
        ema,
      };
    });
  }, [metrics, series, smoothing]);

  const sliced = useMemo(() => {
    if (!zoomRange) return enriched;
    const [lo, hi] = zoomRange;
    const sub = enriched.filter((p) => p.m.step >= lo && p.m.step <= hi);
    return sub.length >= 2 ? sub : enriched;
  }, [enriched, zoomRange]);

  // Stable step-aligned bucket downsampling (zero flicker / zero index-shift aliasing on live updates!)
  const plotted = useMemo(() => {
    const maxPts = 320;
    if (sliced.length <= maxPts) return sliced;
    const firstStep = sliced[0].m.step;
    const lastStep = sliced[sliced.length - 1].m.step;
    const rawBucket = Math.max(1, (lastStep - firstStep) / maxPts);
    // Snap bucket width to power of 2 (1, 2, 4, 8, 16, 32, ...) so existing buckets stay rock-solid as steps arrive
    const bucketWidth = Math.pow(2, Math.max(0, Math.ceil(Math.log2(rawBucket))));
    const out: typeof sliced = [];
    let curKey = -1;
    let sumRaw = 0;
    let cntRaw = 0;
    let lastInBucket = sliced[0];
    for (let i = 0; i < sliced.length; i++) {
      const pt = sliced[i];
      const key = Math.floor(pt.m.step / bucketWidth);
      if (curKey !== -1 && key !== curKey) {
        out.push({
          ...lastInBucket,
          raw: cntRaw > 0 ? sumRaw / cntRaw : lastInBucket.raw,
        });
        sumRaw = 0;
        cntRaw = 0;
      }
      curKey = key;
      if (pt.raw !== null) {
        sumRaw += pt.raw;
        cntRaw += 1;
      }
      lastInBucket = pt;
    }
    if (curKey !== -1) {
      out.push({
        ...lastInBucket,
        raw: cntRaw > 0 ? sumRaw / cntRaw : lastInBucket.raw,
      });
    }
    return out;
  }, [sliced]);

  const validPoints = plotted.filter((p) => p.raw !== null);

  if (metrics.length < 2) {
    return (
      <div className="flex-1 flex items-center justify-center text-[11px] text-slate-600">
        Start training to plot live interactive telemetry curves
      </div>
    );
  }

  if (validPoints.length < 2) {
    return (
      <div className="flex-1 flex items-center justify-center text-[11px] text-slate-500">
        No {meta.label} readings recorded for this run yet
      </div>
    );
  }

  const transformY = (v: number) => (logScale ? Math.log10(Math.max(v, 1e-7)) : v);

  // Compute Y bounds from stable downsampled series with gentle padding so axis never twitches
  const valsForBounds = validPoints
    .map((p) => (showRaw ? (p.raw as number) : (p.ema ?? (p.raw as number))))
    .map(transformY)
    .sort((a, b) => a - b);

  let yMin = valsForBounds[0];
  let yMax = valsForBounds[valsForBounds.length - 1];
  if (clipOutliers && valsForBounds.length >= 10) {
    yMin = valsForBounds[Math.floor(valsForBounds.length * 0.01)];
    yMax = valsForBounds[Math.floor(valsForBounds.length * 0.98)];
  }
  const ySpan = Math.max(yMax - yMin, 1e-6);

  const w = 520;
  const h = height;
  const padY = 8;

  const xMinVal = xAxis === 'step' ? plotted[0].m.step : plotted[0].elapsedSec;
  const xMaxVal = xAxis === 'step' ? plotted[plotted.length - 1].m.step : plotted[plotted.length - 1].elapsedSec;
  const xSpan = Math.max(xMaxVal - xMinVal, 1e-6);

  const toX = (p: (typeof plotted)[number]) => {
    const xv = xAxis === 'step' ? p.m.step : p.elapsedSec;
    return ((xv - xMinVal) / xSpan) * w;
  };
  const toY = (v: number) => {
    const tv = Math.min(yMax, Math.max(yMin, transformY(v)));
    return h - ((tv - yMin) / ySpan) * (h - padY * 2) - padY;
  };

  const rawPolyline = validPoints.map((p) => `${toX(p).toFixed(1)},${toY(p.raw as number).toFixed(1)}`).join(' ');
  const emaPolyline = validPoints
    .filter((p) => p.ema !== null)
    .map((p) => `${toX(p).toFixed(1)},${toY(p.ema as number).toFixed(1)}`)
    .join(' ');

  const getFrac = (clientX: number) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return 0;
    return Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
  };

  const findNearestIndex = (frac: number) => {
    const targetX = frac * w;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < plotted.length; i++) {
      const d = Math.abs(toX(plotted[i]) - targetX);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  };

  const activeIdx = pinnedIdx !== null && pinnedIdx < plotted.length ? pinnedIdx : hoverIdx;
  const activePt = activeIdx !== null && activeIdx < plotted.length ? plotted[activeIdx] : null;

  // without a hovered or pinned point the bar follows the newest step, so its samples are always on screen
  const shownPt = activePt ?? plotted[plotted.length - 1] ?? null;

  const displayMin = logScale ? Math.pow(10, yMin) : yMin;
  const displayMax = logScale ? Math.pow(10, yMax) : yMax;

  return (
    <div className="relative flex-1 flex flex-col min-h-0 select-none">
      <div className="relative flex-1 min-h-0 flex flex-col">
        {/* Y-Axis Min / Max Labels */}
        <div className="absolute top-0.5 left-1 text-[9px] font-mono text-slate-500 pointer-events-none z-10">
          {displayMax.toFixed(meta.digits)}
          {meta.unit}
        </div>
        <div className="absolute bottom-3.5 left-1 text-[9px] font-mono text-slate-500 pointer-events-none z-10">
          {displayMin.toFixed(meta.digits)}
          {meta.unit}
        </div>

        <svg
          ref={svgRef}
          viewBox={`0 0 ${w} ${h}`}
          preserveAspectRatio="none"
          className="w-full flex-1 min-h-12 cursor-crosshair"
          onMouseDown={(e) => {
            if (e.button !== 0) return;
            const f = getFrac(e.clientX);
            setDragStartFrac(f);
            setDragCurrFrac(f);
          }}
          onMouseMove={(e) => {
            const f = getFrac(e.clientX);
            if (dragStartFrac !== null) {
              setDragCurrFrac(f);
            }
            setHoverIdx(findNearestIndex(f));
          }}
          onMouseUp={() => {
            if (dragStartFrac !== null && dragCurrFrac !== null) {
              const delta = Math.abs(dragCurrFrac - dragStartFrac);
              if (delta > 0.03) {
                const loIdx = findNearestIndex(Math.min(dragStartFrac, dragCurrFrac));
                const hiIdx = findNearestIndex(Math.max(dragStartFrac, dragCurrFrac));
                const loStep = plotted[loIdx].m.step;
                const hiStep = plotted[hiIdx].m.step;
                if (hiStep > loStep) {
                  onZoomChange([loStep, hiStep]);
                  setPinnedIdx(null);
                }
              } else {
                const idx = findNearestIndex(dragCurrFrac);
                setPinnedIdx((prev) => (prev === idx ? null : idx));
              }
            }
            setDragStartFrac(null);
            setDragCurrFrac(null);
          }}
          onMouseLeave={() => {
            setHoverIdx(null);
            setDragStartFrac(null);
            setDragCurrFrac(null);
          }}
          onWheel={(e) => {
            e.preventDefault();
            const f = getFrac(e.clientX);
            const currLo = zoomRange ? zoomRange[0] : enriched[0].m.step;
            const currHi = zoomRange ? zoomRange[1] : enriched[enriched.length - 1].m.step;
            const span = currHi - currLo;
            if (span < 2 && e.deltaY < 0) return;
            const factor = e.deltaY < 0 ? 0.75 : 1.35;
            const newSpan = Math.max(4, Math.min(enriched[enriched.length - 1].m.step - enriched[0].m.step, span * factor));
            const anchor = currLo + f * span;
            const nLo = Math.max(enriched[0].m.step, Math.round(anchor - f * newSpan));
            const nHi = Math.min(enriched[enriched.length - 1].m.step, Math.round(nLo + newSpan));
            if (nLo <= enriched[0].m.step && nHi >= enriched[enriched.length - 1].m.step) {
              onZoomChange(null);
            } else {
              onZoomChange([nLo, nHi]);
            }
          }}
        >
          {/* Horizontal grid lines */}
          {[0.25, 0.5, 0.75].map((r) => (
            <line
              key={r}
              x1={0}
              x2={w}
              y1={h * r}
              y2={h * r}
              stroke="#1e293b"
              strokeWidth="0.8"
              strokeDasharray="3 3"
            />
          ))}

          {/* Raw curve */}
          {showRaw && (
            <polyline
              fill="none"
              stroke={meta.color}
              strokeOpacity={smoothing > 0 ? 0.28 : 0.95}
              strokeWidth={smoothing > 0 ? '1.1' : '1.9'}
              strokeLinejoin="round"
              strokeLinecap="round"
              points={rawPolyline}
            />
          )}

          {/* Smoothed EMA curve */}
          {smoothing > 0 && emaPolyline && (
            <polyline
              fill="none"
              stroke={meta.color}
              strokeWidth="2.1"
              strokeLinejoin="round"
              strokeLinecap="round"
              points={emaPolyline}
            />
          )}

          {/* Drag-to-zoom selection overlay */}
          {dragStartFrac !== null && dragCurrFrac !== null && Math.abs(dragCurrFrac - dragStartFrac) > 0.01 && (
            <rect
              x={Math.min(dragStartFrac, dragCurrFrac) * w}
              y={0}
              width={Math.abs(dragCurrFrac - dragStartFrac) * w}
              height={h}
              fill="rgba(99, 102, 241, 0.22)"
              stroke="#818cf8"
              strokeWidth="1"
            />
          )}

          {/* Crosshair + Active Point Dot */}
          {activePt && activePt.raw !== null && (
            <>
              <line
                x1={toX(activePt)}
                x2={toX(activePt)}
                y1={0}
                y2={h}
                stroke="#94a3b8"
                strokeWidth="0.9"
                strokeDasharray="2 2"
              />
              <circle
                cx={toX(activePt)}
                cy={toY(smoothing > 0 && activePt.ema !== null ? activePt.ema : activePt.raw)}
                r="3.2"
                fill={meta.color}
                stroke="#090b10"
                strokeWidth="1.2"
              />
            </>
          )}
        </svg>

        {/* X-Axis Range Footer */}
        <div className="flex shrink-0 items-center justify-between text-[9px] font-mono text-slate-500 px-0.5">
          <span>{xAxis === 'step' ? `step ${plotted[0].m.step}` : formatElapsed(plotted[0].elapsedSec)}</span>
          <span className="text-[8.5px] text-slate-600">drag to zoom · wheel · click point to pin</span>
          <span>
            {xAxis === 'step'
              ? `step ${plotted[plotted.length - 1].m.step}`
              : formatElapsed(plotted[plotted.length - 1].elapsedSec)}
          </span>
        </div>
      </div>

      {/* Interactive Inspector Bar (Hover or Pinned Step Details + Sample Link) */}
      {shownPt && (
        <div className="lf-step-bar mt-1 min-h-9 shrink-0 px-2 py-1 rounded-lg bg-slate-900/95 border border-slate-700/80 flex flex-wrap items-center justify-between gap-x-2 gap-y-1 text-[10px] font-mono">
          <div className="flex flex-1 flex-wrap items-center gap-x-2 gap-y-0.5 min-w-0 text-slate-300">
            <span className="text-white font-semibold">
              #{shownPt.m.step} {pinnedIdx !== null ? '📌' : ''}
            </span>
            <span className="text-slate-400">{formatElapsed(shownPt.elapsedSec)}</span>
            <span style={{ color: meta.color }}>
              {meta.short}:{' '}
              <strong>
                {shownPt.raw !== null ? shownPt.raw.toFixed(meta.digits) : '—'}
                {meta.unit}
              </strong>
              {smoothing > 0 && shownPt.ema !== null && (
                <span className="text-slate-400"> (EMA {shownPt.ema.toFixed(meta.digits)})</span>
              )}
            </span>
            {series !== 'grad_norm' && (
              <span className="text-amber-300/90">grad {(shownPt.m.grad_norm ?? 0).toFixed(3)}</span>
            )}
            {series !== 'step_ms' && (
              <span className="text-slate-400">{Math.round(shownPt.m.step_ms)}ms</span>
            )}
            {typeof shownPt.m.gpu_temp === 'number' && (
              <span className="inline-flex items-center gap-0.5 text-rose-300">
                <Flame className="w-2.5 h-2.5" />
                {Math.round(shownPt.m.gpu_temp)}°C
              </span>
            )}
            {typeof shownPt.m.gpu_power === 'number' && (
              <span className="inline-flex items-center gap-0.5 text-yellow-300">
                <Zap className="w-2.5 h-2.5" />
                {Math.round(shownPt.m.gpu_power)}W
              </span>
            )}
          </div>

          <StepSamples metric={shownPt.m} onOpen={(sample, step, batch) => onOpenSample({ ...sample, step, batch })} />
        </div>
      )}
    </div>
  );
}

function BlockActivityHeatmap({
  metrics,
  compact,
}: {
  metrics: StepMetric[];
  compact: boolean;
}) {
  const [mode, setMode] = useState<'latest' | 'avg'>('latest');
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const computed = useMemo(() => {
    const withBlocks = metrics.filter(
      (m) => Array.isArray(m.block_grads) && m.block_grads.length > 0
    );
    if (withBlocks.length === 0) return null;

    const latestMetric = withBlocks[withBlocks.length - 1];
    const latestArr = latestMetric.block_grads!;
    const count = latestArr.length;

    let values: number[];
    if (mode === 'latest' || withBlocks.length === 1) {
      values = latestArr;
    } else {
      const sums = new Array<number>(count).fill(0);
      let n = 0;
      for (const m of withBlocks) {
        const arr = m.block_grads;
        if (arr && arr.length === count) {
          for (let i = 0; i < count; i++) sums[i] += arr[i];
          n++;
        }
      }
      values = n > 0 ? sums.map((s) => s / n) : latestArr;
    }

    const maxVal = Math.max(...values, 1e-12);
    const ranked = values
      .map((val, idx) => ({ idx, val, ratio: val / maxVal }))
      .sort((a, b) => b.val - a.val);
    const topHot = ranked.slice(0, 3);
    const coldCount = values.filter((v) => v / maxVal < 0.05).length;

    return {
      step: latestMetric.step,
      stepsCount: withBlocks.length,
      values,
      maxVal,
      topHot,
      coldCount,
    };
  }, [metrics, mode]);

  if (!computed) {
    return (
      <div className="h-full flex flex-col items-center justify-center text-center px-3 gap-1">
        <div className="text-[11px] text-slate-400 font-medium">
          Block Activity / Gradient Heatmap
        </div>
        <div className="text-[10px] text-slate-500 leading-snug max-w-xs">
          Optional (OFF by default · 0 ms overhead). Enable <strong className="text-slate-300">Track Block Activity Heatmap</strong> in <strong className="text-slate-300">Trainer Engine</strong> to stream live per-block gradient updates.
        </div>
      </div>
    );
  }

  const { values, maxVal, step, stepsCount, topHot, coldCount } = computed;
  const colsClass =
    values.length >= 20
      ? 'grid-cols-10'
      : values.length >= 12
        ? 'grid-cols-6'
        : 'grid-cols-5';

  const classify = (ratio: number) => {
    if (ratio < 0.05) {
      return {
        label: 'Cold / Idle',
        cls: 'bg-slate-900/90 border-slate-700/70 text-slate-500',
      };
    }
    if (ratio < 0.25) {
      return {
        label: 'Low',
        cls: 'bg-sky-950/90 border-sky-700/60 text-sky-300',
      };
    }
    if (ratio < 0.5) {
      return {
        label: 'Active',
        cls: 'bg-emerald-900/80 border-emerald-500/60 text-emerald-200',
      };
    }
    if (ratio < 0.75) {
      return {
        label: 'High',
        cls: 'bg-amber-600/45 border-amber-400/75 text-amber-100',
      };
    }
    return {
      label: 'Hot / Peak',
      cls: 'bg-rose-600/65 border-rose-400 text-white shadow-[0_0_8px_rgba(244,63,94,0.45)]',
    };
  };

  const hovered =
    hoverIdx !== null && hoverIdx < values.length
      ? {
          idx: hoverIdx,
          val: values[hoverIdx],
          ratio: values[hoverIdx] / maxVal,
          meta: classify(values[hoverIdx] / maxVal),
        }
      : null;

  return (
    <div className="w-full h-full flex flex-col min-h-0 gap-1">
      {/* Top bar: Mode toggle + legend */}
      <div className="flex items-center justify-between gap-2 text-[9.5px] font-mono text-slate-400 shrink-0">
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setMode('latest')}
            className={`px-1.5 py-0.5 rounded border cursor-pointer ${
              mode === 'latest'
                ? 'bg-orange-500/20 border-orange-400/60 text-orange-200'
                : 'bg-slate-900 border-slate-800 text-slate-500 hover:text-slate-300'
            }`}
          >
            Step #{step}
          </button>
          <button
            type="button"
            onClick={() => setMode('avg')}
            className={`px-1.5 py-0.5 rounded border cursor-pointer ${
              mode === 'avg'
                ? 'bg-orange-500/20 border-orange-400/60 text-orange-200'
                : 'bg-slate-900 border-slate-800 text-slate-500 hover:text-slate-300'
            }`}
            title={`Average gradient norm across ${stepsCount} logged steps`}
          >
            Run Avg ({stepsCount})
          </button>
          <span className="text-slate-500 ml-1">{values.length} blocks</span>
        </div>

        <div className="flex items-center gap-1.5 text-[9px]">
          <span className="inline-flex items-center gap-0.5 text-slate-500">
            <span className="w-2 h-2 rounded-xs bg-slate-800 border border-slate-600" />
            Cold
          </span>
          <span className="inline-flex items-center gap-0.5 text-sky-300">
            <span className="w-2 h-2 rounded-xs bg-sky-900 border border-sky-600" />
            Low
          </span>
          <span className="inline-flex items-center gap-0.5 text-emerald-300">
            <span className="w-2 h-2 rounded-xs bg-emerald-800 border border-emerald-500" />
            Mid
          </span>
          <span className="inline-flex items-center gap-0.5 text-amber-200">
            <span className="w-2 h-2 rounded-xs bg-amber-600/70 border border-amber-400" />
            High
          </span>
          <span className="inline-flex items-center gap-0.5 text-rose-200">
            <span className="w-2 h-2 rounded-xs bg-rose-600 border border-rose-400" />
            Hot
          </span>
        </div>
      </div>

      {/* Heatmap Matrix */}
      <div
        className={`flex-1 min-h-0 overflow-y-auto grid ${colsClass} gap-1 content-start pr-0.5`}
      >
        {values.map((val, idx) => {
          const ratio = val / maxVal;
          const { cls } = classify(ratio);
          const isHovered = hoverIdx === idx;
          return (
            <div
              key={idx}
              onMouseEnter={() => setHoverIdx(idx)}
              onMouseLeave={() => setHoverIdx(null)}
              className={`rounded border font-mono flex flex-col items-center justify-center transition-transform select-none cursor-crosshair ${cls} ${
                compact ? 'py-0.5 text-[8.5px] leading-tight' : 'py-2 text-[11px]'
              } ${isHovered ? 'scale-105 ring-1 ring-white z-10' : ''}`}
              title={`Block B${String(idx).padStart(2, '0')} · grad=${val.toFixed(5)} (${Math.round(ratio * 100)}% of peak)`}
            >
              <span className="font-semibold">B{String(idx).padStart(2, '0')}</span>
              {!compact && (
                <span className="text-[9px] opacity-80">{Math.round(ratio * 100)}%</span>
              )}
            </div>
          );
        })}
      </div>

      {/* Hover / Summary Status Strip */}
      <div className="px-2 py-1 rounded-lg bg-slate-900/95 border border-slate-700/80 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono shrink-0">
        {hovered ? (
          <div className="flex items-center gap-2.5 text-slate-200">
            <strong className="text-white">
              Block B{String(hovered.idx).padStart(2, '0')}
            </strong>
            <span className="text-orange-300">grad {hovered.val.toFixed(5)}</span>
            <span className="text-slate-300">{Math.round(hovered.ratio * 100)}% of peak</span>
            <span className="text-slate-400">· {hovered.meta.label}</span>
          </div>
        ) : (
          <div className="flex items-center gap-2.5 text-slate-300 truncate">
            <span className="text-rose-300">
              Hot:{' '}
              <strong>
                {topHot.map((t) => `B${String(t.idx).padStart(2, '0')}`).join(', ')}
              </strong>
            </span>
            <span className="text-slate-400">
              Cold (&lt;5%): <strong className="text-slate-200">{coldCount}/{values.length}</strong>
            </span>
          </div>
        )}
        <span className="text-slate-500 text-[9px]">peak {maxVal.toFixed(4)}</span>
      </div>
    </div>
  );
}

function sameSampleKey(s: SamplePreview): string {
  return (s.prompt?.trim() || s.sample_name || s.sample_path || '').toLowerCase();
}

export function TelemetryDock({
  open: openProp,
  fill = false,
  stacked = false,
  onToggle,
  isRunning,
  backendEngine,
  isAlignmentWorkflow = false,
  activeRunId,
  phaseProgress,
  metrics,
  samples,
  logs,
  onNotice,
  perNodeMetrics = {},
  selectedNodeId = null,
  nodeLabels = {},
}: TelemetryDockProps) {
  const { t } = useI18n();
  const open = openProp || fill;
  const [outputView, setOutputView] = useState<'samples' | 'selected' | 'all_nodes'>('samples');
  const selectedSnap = selectedNodeId ? perNodeMetrics[selectedNodeId] : undefined;
  const nodeOutputEntries = useMemo(() => Object.entries(perNodeMetrics), [perNodeMetrics]);

  // Auto-switch to Selected Node output inspector when user selects a Data Preview / probed node with live details
  useEffect(() => {
    if (selectedNodeId && perNodeMetrics[selectedNodeId]?.details) {
      setOutputView('selected');
    }
  }, [selectedNodeId, perNodeMetrics]);
  const [series, setSeries] = useState<MetricSeriesKey>(() => isAlignmentWorkflow ? 'align' : 'loss');
  useEffect(() => {
    setSeries(isAlignmentWorkflow ? 'align' : 'loss');
  }, [isAlignmentWorkflow]);
  const [xAxis, setXAxis] = useState<XAxisMode>('step');
  const [smoothing, setSmoothing] = useState<number>(0.85);
  const [showRaw, setShowRaw] = useState<boolean>(true);
  const [logScale, setLogScale] = useState<boolean>(false);
  const [clipOutliers, setClipOutliers] = useState<boolean>(false);
  const [zoomRange, setZoomRange] = useState<[number, number] | null>(null);
  const [expandedModal, setExpandedModal] = useState<boolean>(false);
  const [sampleLightbox, setSampleLightbox] = useState<StepArtifact | null>(null);
  const [timelineIdx, setTimelineIdx] = useState<number | null>(null);
  const [compareMode, setCompareMode] = useState<'single' | SampleCompareMode>('single');
  const [compareBaseIdx, setCompareBaseIdx] = useState<number | null>(null);
  const [compareSplit, setCompareSplit] = useState<number>(50);
  const [compareOpacity, setCompareOpacity] = useState<number>(50);
  const [diffBoost, setDiffBoost] = useState<boolean>(true);
  const [sampleWindow, setSampleWindow] = useState<'6' | '12' | 'all'>('6');
  const timelineScrollRef = useRef<HTMLDivElement | null>(null);

  // Keyboard navigation (← / → across all, ↑ / ↓ across the same sample, Esc to close)
  useEffect(() => {
    if (timelineIdx === null) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA') return;
      if (e.key === 'Escape') {
        setTimelineIdx(null);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setTimelineIdx((prev) => (prev !== null && prev > 0 ? prev - 1 : prev));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setTimelineIdx((prev) => (prev !== null && prev < samples.length - 1 ? prev + 1 : prev));
      } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
        e.preventDefault();
        setTimelineIdx((prev) => {
          if (prev === null || !samples[prev]) return prev;
          const key = sameSampleKey(samples[prev]);
          if (!key) return prev;
          const series = samples
            .map((item, idx) => (sameSampleKey(item) === key ? idx : -1))
            .filter((idx) => idx >= 0);
          const pos = series.indexOf(prev);
          if (series.length < 2 || pos < 0) return prev;
          if (e.key === 'ArrowUp' && pos > 0) return series[pos - 1];
          if (e.key === 'ArrowDown' && pos < series.length - 1) return series[pos + 1];
          return prev;
        });
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [timelineIdx, samples]);
  const [artifactInfo, setArtifactInfo] = useState<{
    filename: string;
    width: number;
    height: number;
    size_kb: number;
    caption: string;
    kind?: string;
    image_url: string | null;
    media_url?: string | null;
  } | null>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [copiedDiag, setCopiedDiag] = useState<'none' | 'logs' | 'report'>('none');
  const [autoScrollLogs, setAutoScrollLogs] = useState(true);
  const consoleBoxRef = useRef<HTMLDivElement | null>(null);
  const [mobileDockTab, setMobileDockTab] = useState<'charts' | 'samples' | 'console'>('charts');
  const [exportMenuOpen, setExportMenuOpen] = useState(false);
  const chartContainerRef = useRef<HTMLDivElement | null>(null);
  const [ckptDrawerOpen, setCkptDrawerOpen] = useState(false);
  type Checkpoint = { filename: string; rel_path: string; folder: string; size_mb: number; kind: string };
  const [historyScope, setHistoryScope] = useState<{ runId: typeof activeRunId } | null>(null);
  const [runListing, setRunListing] = useState<{ runId: string; files: Checkpoint[] }>();
  const [allCkpts, setAllCkpts] = useState<Checkpoint[]>([]);
  const [ckptRefresh, setCkptRefresh] = useState(0);
  const ckptScope = historyScope && historyScope.runId === activeRunId ? 'all' : 'run';
  const setCkptScope = (scope: 'all' | 'run') => setHistoryScope(scope === 'all' ? { runId: activeRunId } : null);
  const runCkpts = runListing?.runId === activeRunId ? runListing?.files || [] : [];
  const dockCkpts = ckptScope === 'all' ? allCkpts : runCkpts;
  const fetchDockCheckpoints = () => setCkptRefresh((value) => value + 1);
  const checkpointLog = [...logs].reverse().find((log) => /\[Checkpoint\]|saved ->/.test(log.message))?.id;

  useEffect(() => {
    const controller = new AbortController();
    const read = async (url: string, receive: (files: Checkpoint[]) => void) => {
      try {
        const response = await fetch(url, { signal: controller.signal });
        const files = response.ok ? await response.json() : [];
        if (!controller.signal.aborted && Array.isArray(files)) receive(files);
      } catch {
        if (!controller.signal.aborted) receive([]);
      }
    };
    if (activeRunId) {
      void read(`/api/checkpoints?run_id=${encodeURIComponent(activeRunId)}`, (files) => {
        setRunListing({ runId: activeRunId, files });
      });
    }
    if (ckptDrawerOpen) void read('/api/checkpoints', setAllCkpts);
    return () => controller.abort();
  }, [activeRunId, ckptDrawerOpen, ckptRefresh, isRunning, checkpointLog]);

  useEffect(() => {
    if (autoScrollLogs && consoleBoxRef.current) {
      consoleBoxRef.current.scrollTop = consoleBoxRef.current.scrollHeight;
    }
  }, [logs, autoScrollLogs]);

  const triggerDownloadText = (filename: string, content: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const [ignoredOpen, setIgnoredOpen] = useState(false);
  const [sampleHistory, setSampleHistory] = useState<{ runId: string; path: string; points: SampleLossPoint[]; runLoss: { step: number; loss: number }[] } | null>(null);
  const samplePath = sampleLightbox?.path;
  const pointsForSample = (rows: Pick<StepMetric, 'step' | 'loss' | 'sample_path' | 'step_samples'>[], path: string) =>
    rows.flatMap((row) => {
      if (!Number.isFinite(row.loss)) return [];
      const targets = row.step_samples?.length ? row.step_samples.map((item) => item.path) : [row.sample_path];
      return targets.includes(path) ? [{ step: row.step, loss: row.loss, shared: targets.length > 1 }] : [];
    });

  useEffect(() => {
    if (!activeRunId || !samplePath) return;
    const controller = new AbortController();
    fetch(`/api/runs/${encodeURIComponent(activeRunId)}`, { signal: controller.signal })
      .then(async (response) => response.ok ? response.json() : null)
      .then((run) => {
        if (controller.signal.aborted) return;
        const rows: StepMetric[] = run?.metrics || [];
        setSampleHistory({ runId: activeRunId, path: samplePath, points: pointsForSample(rows, samplePath),
          runLoss: rows.map(({ step, loss }) => ({ step, loss })) });
      })
      .catch(() => {
        if (!controller.signal.aborted) setSampleHistory({ runId: activeRunId, path: samplePath, points: [], runLoss: [] });
      });
    return () => controller.abort();
  }, [activeRunId, samplePath]);

  const historical = sampleHistory?.runId === activeRunId && sampleHistory?.path === samplePath ? sampleHistory : null;
  const samplePoints = samplePath ? Array.from(new Map([
    ...(historical?.points || []), ...pointsForSample(metrics, samplePath),
  ].map((point) => [point.step, point])).values()).sort((a, b) => a.step - b.step) : [];

  const runLoss = samplePath ? [...new Map([...(historical?.runLoss || []), ...metrics]
    .filter((point) => Number.isFinite(point.loss)).map((point) => [point.step, point.loss])).values()] : [];
  const runMean = runLoss.length ? runLoss.reduce((total, loss) => total + loss, 0) / runLoss.length : null;
  const highLoss = runLoss.length >= 10 ? runLoss.sort((a, b) => a - b)[Math.ceil(runLoss.length * 0.9) - 1] : null;

  const [sampleAction, setSampleAction] = useState('');
  const [excludedTargets, setExcludedTargets] = useState<Record<string, number>>({});

  useEffect(() => {
    const controller = new AbortController();
    setExcludedTargets({});
    setSampleAction('');
    if (activeRunId) {
      void fetch(`/api/runs/${encodeURIComponent(activeRunId)}/sample-exclusions`, { signal: controller.signal })
        .then(async (response) => {
          if (response.ok && !controller.signal.aborted) {
            const data = await response.json();
            if (!controller.signal.aborted) setExcludedTargets(data.sample_exclusions);
          }
        }).catch(() => undefined);
    }
    return () => controller.abort();
  }, [activeRunId]);

  const deleteCheckpoint = async (checkpoint: Checkpoint) => {
    if (!window.confirm(t('ckpt.delete_confirm').replace('{file}', checkpoint.filename))) return;
    try {
      const result = await fetch(`/api/checkpoints/file?path=${encodeURIComponent(checkpoint.rel_path)}`, { method: 'DELETE' });
      if (!result.ok) {
        const message = t(result.status === 409 ? 'ckpt.delete_busy' : 'ckpt.delete_failed');
        setSampleAction(message);
        onNotice('error', `[Checkpoint] ${message}`);
        return;
      }
      setSampleAction('');
      onNotice('info', `[Checkpoint] ${t('ckpt.deleted').replace('{file}', checkpoint.filename)}`);
      setCkptRefresh((value) => value + 1);
    } catch {
      setSampleAction(t('ckpt.delete_failed'));
      onNotice('error', `[Checkpoint] ${t('ckpt.delete_failed')}`);
    }
  };

  const changeExclusion = async (sample: Pick<StepArtifact, "path" | "step">, exclude: boolean) => {
    if (!activeRunId) return;
    setSampleAction('');
    try {
      const query = new URLSearchParams({ step: String(sample.step), path: sample.path, exclude: String(exclude) });
      const response = await fetch(`/api/runs/${encodeURIComponent(activeRunId)}/sample-exclusions?${query}`, { method: 'PUT' });
      if (!response.ok) throw new Error();
      const data = await response.json();
      setExcludedTargets(data.sample_exclusions);
      onNotice('info', `[Telemetry] ${t(exclude ? 'telemetry.target_skipped' : 'telemetry.target_restored').replace('{file}', sample.path)}`);
    } catch {
      setSampleAction(t('telemetry.sample_action_error'));
      onNotice('error', `[Telemetry] ${t('telemetry.sample_action_error')}`);
    }
  };

  const exportRun = async (format: 'csv' | 'json' | 'html') => {
    setExportMenuOpen(false);
    setSampleAction('');
    try {
      const response = activeRunId ? await fetch(`/api/runs/${encodeURIComponent(activeRunId)}`) : null;
      if (response && !response.ok) throw new Error();
      const run = response ? await response.json() : {};
      const raw: Record<string, unknown>[] = run.metrics?.length ? run.metrics : metrics.map((metric) => ({ ...metric }));
      const emaFactor = Math.min(0.99, smoothing);
      let previous: number | undefined;
      const rows = raw.map((row): Record<string, unknown> => {
        if (typeof row.loss === 'number') previous = previous === undefined ? row.loss : previous * emaFactor + row.loss * (1 - emaFactor);
        return { ...row, loss_ema: previous };
      });
      const report = { ...run, metrics: rows, logs: isRunning ? logs : run.logs ?? logs,
        checkpoints: runCkpts, loss_ema_factor: emaFactor, exported_at: new Date().toISOString() };
      const name = `latentflow_${activeRunId || Date.now()}`;
      if (format === 'json') {
        triggerDownloadText(`${name}.json`, JSON.stringify(report, null, 2), 'application/json;charset=utf-8');
      } else if (format === 'csv') {
        const keys = [...new Set(rows.flatMap((row) => Object.keys(row)))];
        const cell = (value: unknown) => {
          const rawText = value == null ? '' : typeof value === 'object' ? JSON.stringify(value) : String(value);
          const safeText = typeof value === 'string' && /^[=+@\-\t\r]/.test(rawText) ? "'" + rawText : rawText;
          return '"' + safeText.replace(/"/g, '""') + '"';
        };
        triggerDownloadText(`${name}.csv`, [keys.map(cell).join(','), ...rows.map((row) => keys.map((key) => cell(row[key])).join(','))].join('\r\n'), 'text/csv;charset=utf-8');
      } else {
        const escape = (value: string) => value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        const loss = rows.map((row) => Number(row.loss_ema));
        const values = loss.filter(Number.isFinite);
        const max = values.reduce((peak, value) => Math.max(peak, value), 1e-12);
        const points = loss.flatMap((value, index) => Number.isFinite(value)
          ? [`${index * 900 / Math.max(1, loss.length - 1)},${190 - 180 * value / max}`] : []).join(' ');
        const { metrics: _metrics, samples: _samples, target_image: _target, ...summary } = report;
        const html = `<!doctype html><meta charset="utf-8"><title>LatentFlow telemetry</title>
          <style>body{font:15px system-ui;margin:2rem;color:#172033}svg,pre{background:#eef2f8;border-radius:8px;max-width:100%}pre{padding:1rem;white-space:pre-wrap;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%}td,th{padding:.35rem;text-align:left;border-bottom:1px solid #ccd}</style>
          <h1>${escape(String(run.workflow_name || 'LatentFlow telemetry'))}</h1>
          <h2>Loss EMA</h2><svg width="900" viewBox="0 0 900 200"><polyline fill="none" stroke="#078763" stroke-width="2" points="${points}"/></svg>
          <h2>Run details</h2><pre>${escape(JSON.stringify(summary, null, 2))}</pre>
          <h2>Steps</h2><table><thead><tr><th>Step</th><th>Loss</th><th>EMA</th><th>Target</th></tr></thead><tbody>
          ${rows.map((row) => '<tr>' + [row.step, row.loss, row.loss_ema, row.sample_name].map((value) => '<td>' + escape(String(value ?? '')) + '</td>').join('') + '</tr>').join('')}
          </tbody></table>`;
        triggerDownloadText(`${name}.html`, html, 'text/html;charset=utf-8');
      }
      onNotice('info', `[Telemetry] ${t('telemetry.report_exported').replace('{file}', `${name}.${format}`)}`);
    } catch {
      setSampleAction(t('telemetry.report_error'));
      onNotice('error', `[Telemetry] ${t('telemetry.report_error')}`);
    }
  };

  const handleExportChartSvg = () => {
    const svg = chartContainerRef.current?.querySelector('svg');
    if (!svg) return;
    const cloned = svg.cloneNode(true) as SVGElement;
    cloned.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    const bg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    bg.setAttribute('width', '100%');
    bg.setAttribute('height', '100%');
    bg.setAttribute('fill', '#090b10');
    cloned.insertBefore(bg, cloned.firstChild);
    triggerDownloadText(
      `latentflow_chart_${series}_${Date.now()}.svg`,
      new XMLSerializer().serializeToString(cloned),
      'image/svg+xml;charset=utf-8',
    );
    setExportMenuOpen(false);
  };

  const handleCopyLogs = async (includeSystemReport: boolean) => {
    const logText = logs
      .map((l) => `[${l.ts}] [${l.level.toUpperCase()}] ${l.message}`)
      .join('\n');

    let finalStr = logText || '(no console logs yet)';
    if (includeSystemReport) {
      let sysInfo: Record<string, unknown> = {};
      let healthInfo: Record<string, unknown> = {};
      try {
        const [sr, hr] = await Promise.all([fetch('/api/system'), fetch('/api/health')]);
        if (sr.ok) sysInfo = await sr.json();
        if (hr.ok) healthInfo = await hr.json();
      } catch {
        // ignore network errors
      }
      const peakVram = metrics.reduce((mx, m) => Math.max(mx, m.vram_mb || 0), 0);
      const peakTemp = metrics.reduce((mx, m) => Math.max(mx, m.gpu_temp || 0), 0);
      const peakPower = metrics.reduce((mx, m) => Math.max(mx, m.gpu_power || 0), 0);
      const avgStepMs =
        metrics.length > 0
          ? metrics.reduce((s, m) => s + (m.step_ms || 0), 0) / metrics.length
          : 0;
      const gpus = Array.isArray(sysInfo.gpus) ? (sysInfo.gpus as Record<string, unknown>[]) : [];
      const gpuLines =
        gpus.length > 0
          ? gpus
              .map(
                (g, i) =>
                  `- GPU ${i}: ${g.name || 'Unknown'} | VRAM ${g.memory_used_mb ?? '?'}/${g.memory_total_mb ?? '?'} MB | Util ${g.utilization_pct ?? '?'}% | Temp ${g.temperature_c ?? '?'}°C | Power ${g.power_w ?? '?'}W`
              )
              .join('\n')
          : '- GPU: None / CPU mode';

      finalStr = [
        '### LatentFlow Diagnostic & Issue Report',
        `- **Version**: ${String(healthInfo.version || 'unknown')}`,
        `- **Engine**: ${backendEngine || 'idle'}`,
        `- **Progress**: ${latest ? `Step ${latest.step}/${latest.max_steps} (${progress}%) | Loss ${(latest.loss ?? 0).toFixed(5)} | Grad ${(latest.grad_norm ?? 0).toFixed(4)}` : 'Not started'}`,
        `- **Run Peaks**: Peak VRAM \`${peakVram} MB\` | Avg Step \`${avgStepMs.toFixed(1)} ms\`${peakTemp > 0 ? ` | Peak Temp \`${Math.round(peakTemp)}°C\`` : ''}${peakPower > 0 ? ` | Peak Power \`${Math.round(peakPower)}W\`` : ''}`,
        `- **Host RAM / CPU**: RAM ${sysInfo.ram_used_gb ?? '?'}/${sysInfo.ram_total_gb ?? '?'} GB | CPU ${sysInfo.cpu_percent ?? '?'}%`,
        gpuLines,
        '',
        '<details><summary>Engine Console Logs (' + logs.length + ' lines)</summary>',
        '',
        '```text',
        logText || '(no console logs yet)',
        '```',
        '</details>',
      ].join('\n');
    }

    try {
      await navigator.clipboard.writeText(finalStr);
      setCopiedDiag(includeSystemReport ? 'report' : 'logs');
      setTimeout(() => setCopiedDiag('none'), 2200);
    } catch {
      // fallback textarea copy
      const ta = document.createElement('textarea');
      ta.value = finalStr;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      setCopiedDiag(includeSystemReport ? 'report' : 'logs');
      setTimeout(() => setCopiedDiag('none'), 2200);
    }
  };

  useEffect(() => {
    if (!expandedModal && timelineIdx === null && !sampleLightbox && !ckptDrawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (sampleLightbox) setSampleLightbox(null);
        else if (timelineIdx !== null) setTimelineIdx(null);
        else if (expandedModal) setExpandedModal(false);
        else if (ckptDrawerOpen) setCkptDrawerOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [expandedModal, timelineIdx, sampleLightbox, ckptDrawerOpen]);

  useEffect(() => {
    setArtifactInfo(null);
    setCopiedPrompt(false);
    if (!sampleLightbox) {
      return;
    }
    let active = true;
    fetch(`/api/dataset/artifact?path=${encodeURIComponent(sampleLightbox.path)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (active && data) setArtifactInfo(data);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [sampleLightbox]);

  const latest = metrics[metrics.length - 1];
  const progress = latest ? Math.min(100, Math.round((latest.step / Math.max(1, latest.max_steps)) * 100)) : 0;

  const { stepSpeedLabel, etaLabel, elapsedLabel } = useMemo(() => {
    const fmtDur = (sec: number): string => {
      if (!Number.isFinite(sec) || sec <= 0) return '0s';
      const s = Math.round(sec);
      if (s < 60) return `${s}s`;
      const m = Math.floor(s / 60);
      const remS = s % 60;
      if (m < 60) return `${m}m ${String(remS).padStart(2, '0')}s`;
      const h = Math.floor(m / 60);
      const remM = m % 60;
      return `${h}h ${String(remM).padStart(2, '0')}m`;
    };
    if (!latest) return { stepSpeedLabel: '', etaLabel: '', elapsedLabel: '' };
    const recent = metrics.slice(-8).filter((m) => typeof m.step_ms === 'number' && m.step_ms > 0);
    const avgMs =
      recent.length > 0
        ? recent.reduce((acc, m) => acc + (m.step_ms || 0), 0) / recent.length
        : typeof latest.elapsed_s === 'number' && latest.step > 0
          ? (latest.elapsed_s * 1000) / latest.step
          : 0;
    const speed =
      avgMs <= 0 ? '' : avgMs >= 1000 ? `${(avgMs / 1000).toFixed(2)}s/step` : `${Math.round(avgMs)}ms/step`;
    const remainingSteps = Math.max(0, (latest.max_steps || 0) - (latest.step || 0));
    const eta =
      remainingSteps === 0
        ? 'Done'
        : avgMs > 0
          ? `~${fmtDur((remainingSteps * avgMs) / 1000)}`
          : '—';
    const totalStepMs = metrics.reduce((acc, m) => acc + (typeof m.step_ms === 'number' && m.step_ms > 0 ? m.step_ms : 0), 0);
    const elapsedSec =
      typeof latest.elapsed_s === 'number' && latest.elapsed_s > 0
        ? latest.elapsed_s
        : totalStepMs > 0
          ? totalStepMs / 1000
          : 0;
    const elapsed = elapsedSec > 0 ? fmtDur(elapsedSec) : '';
    return { stepSpeedLabel: speed, etaLabel: eta, elapsedLabel: elapsed };
  }, [metrics, latest]);

  const hasTemp = useMemo(() => metrics.some((m) => typeof m.gpu_temp === 'number'), [metrics]);
  const hasPower = useMemo(() => metrics.some((m) => typeof m.gpu_power === 'number'), [metrics]);
  const hasAlign = useMemo(
    () => metrics.some((m) => Array.isArray(m.alignment_points) && m.alignment_points.length > 0),
    [metrics]
  );

  const availableSeries: MetricSeriesKey[] = [
    'loss',
    'grad_norm',
    'lr',
    'psnr',
    'step_ms',
    'vram_mb',
    ...(hasTemp ? (['gpu_temp'] as const) : []),
    ...(hasPower ? (['gpu_power'] as const) : []),
    'blocks',
    ...(hasAlign || isAlignmentWorkflow ? (['align'] as const) : []),
  ];

  const renderControls = (compact: boolean) => (
    <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
      {/* Metric Selector Pills */}
      <div className="flex min-w-0 max-md:w-full flex-wrap max-md:flex-nowrap max-md:overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden items-center gap-1">
        {availableSeries.map((k) => {
          const m = METRIC_META[k];
          const active = series === k;
          return (
            <button
              key={k}
              type="button"
              onClick={() => setSeries(k)}
              className={`px-1.5 py-0.5 rounded-md text-[9.5px] font-mono border cursor-pointer transition-colors shrink-0 ${
                active
                  ? 'bg-slate-800 border-slate-500 text-white font-semibold'
                  : 'bg-slate-950/70 border-slate-800 text-slate-400 hover:text-slate-200'
              }`}
              style={active ? { borderColor: m.color, color: m.color } : undefined}
            >
              {m.short}
            </button>
          );
        })}
      </div>

      {/* TensorBoard Controls: Smoothing, X-Axis, Log, Raw, Outliers, Reset Zoom, Expand */}
      <div className="flex min-w-0 flex-wrap items-center gap-1.5 text-[9.5px] font-mono text-slate-400">
        {series !== 'blocks' && series !== 'align' && (
          <>
            <label className="flex items-center gap-1" title="EMA Smoothing (TensorBoard style)">
              <span>EMA</span>
              <input
                type="range"
                min={0}
                max={0.98}
                step={0.02}
                value={smoothing}
                onChange={(e) => setSmoothing(parseFloat(e.target.value))}
                className="w-12 accent-emerald-400 cursor-pointer"
              />
              <span className="w-7 text-slate-300">{smoothing.toFixed(2)}</span>
            </label>

            <button
              type="button"
              onClick={() => setXAxis((v) => (v === 'step' ? 'time' : 'step'))}
              className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-700/80 text-slate-300 hover:text-white cursor-pointer"
              title="Toggle X-Axis: Step vs Elapsed Time"
            >
              X:{xAxis === 'step' ? 'Step' : 'Time'}
            </button>

            <button
              type="button"
              onClick={() => setShowRaw((v) => !v)}
              className={`px-1.5 py-0.5 rounded border cursor-pointer ${
                showRaw ? 'bg-slate-800 border-slate-600 text-slate-200' : 'bg-slate-950 border-slate-800 text-slate-500'
              }`}
              title="Show/Hide Raw Unsmoothed Curve"
            >
              Raw
            </button>

            <button
              type="button"
              onClick={() => setLogScale((v) => !v)}
              className={`px-1.5 py-0.5 rounded border cursor-pointer ${
                logScale ? 'bg-indigo-600/30 border-indigo-400 text-indigo-200' : 'bg-slate-950 border-slate-800 text-slate-500'
              }`}
              title="Toggle Log10 Y-Axis"
            >
              Log
            </button>

            {!compact && (
              <button
                type="button"
                onClick={() => setClipOutliers((v) => !v)}
                className={`px-1.5 py-0.5 rounded border cursor-pointer ${
                  clipOutliers
                    ? 'bg-amber-500/20 border-amber-400/60 text-amber-200'
                    : 'bg-slate-950 border-slate-800 text-slate-500'
                }`}
                title="Ignore 2% extreme outlier spikes"
              >
                Clip 98%
              </button>
            )}

            {zoomRange && (
              <button
                type="button"
                onClick={() => setZoomRange(null)}
                className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-indigo-600/30 border border-indigo-400/60 text-indigo-200 hover:bg-indigo-600/45 cursor-pointer"
                title="Reset Zoom"
              >
                <RotateCcw className="w-2.5 h-2.5" />
                <span>Reset</span>
              </button>
            )}
          </>
        )}

        {compact && (
          <button
            type="button"
            onClick={() => setExpandedModal(true)}
            className="p-1 rounded bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-300 hover:text-white cursor-pointer"
            title="Open Full TensorBoard-Style Chart Explorer"
          >
            <Maximize2 className="w-3 h-3" />
          </button>
        )}
      </div>
    </div>
  );

  return (
    <>
      <div className={`${fill ? 'flex-1 min-h-0 flex flex-col' : 'shrink-0'} bg-[#0d111a]/95 border-t border-slate-800/80 backdrop-blur-md`}>
        {/* Summary Strip */}
        <div
          onClick={fill ? undefined : onToggle}
          className={`${stacked ? 'flex-wrap py-1.5 gap-y-1.5' : 'h-10'} ${fill ? '' : 'cursor-pointer hover:bg-slate-900/60'} px-3 sm:px-4 flex items-center justify-between gap-2 transition-colors min-w-0`}
        >
          <div className={`flex items-center gap-3 text-xs min-w-0 overflow-hidden ${stacked ? 'w-full' : ''}`}>
            <div className={`${stacked && (latest || phaseProgress) ? 'hidden' : 'flex'} items-center gap-2 font-semibold text-slate-200 whitespace-nowrap shrink-0`}>
              <Activity className={`w-3.5 h-3.5 ${isRunning ? 'text-emerald-400 animate-pulse' : 'text-slate-500'}`} />
              <span>{t('telemetry.title')}</span>
            </div>

            {phaseProgress ? (
              <div className="flex items-center gap-2 font-mono text-[11px] text-sky-200 min-w-0">
                <span className="px-1.5 py-0.5 rounded bg-sky-500/20 border border-sky-400/40 text-[9.5px] uppercase tracking-wider text-sky-300 shrink-0 animate-pulse">
                  {phaseProgress.phase}
                </span>
                <span className="truncate max-w-[260px] text-slate-200">{phaseProgress.label}</span>
                <strong className="text-sky-300 shrink-0">{Math.round(phaseProgress.percent)}%</strong>
                {phaseProgress.detail && (
                  <span className="hidden md:inline text-slate-400 shrink-0">{phaseProgress.detail}</span>
                )}
              </div>
            ) : latest ? (
              <div className={`flex items-center gap-3 font-mono text-[11px] text-slate-300 whitespace-nowrap overflow-hidden ${stacked ? 'flex-wrap gap-y-1' : ''}`}>
                <span>
                  Step <strong className="text-white">{latest.step}/{latest.max_steps}</strong> ({progress}%)
                </span>
                {stepSpeedLabel && (
                  <span
                    className="px-1.5 py-0.5 rounded bg-cyan-500/10 border border-cyan-400/30 text-cyan-200"
                    title={elapsedLabel ? `Elapsed: ${elapsedLabel}` : 'Rolling average time per step'}
                  >
                    {stepSpeedLabel}
                  </span>
                )}
                {etaLabel && (
                  <span
                    className="px-1.5 py-0.5 rounded bg-emerald-500/10 border border-emerald-400/30 text-emerald-200"
                    title={elapsedLabel ? `Elapsed: ${elapsedLabel} · Estimated time remaining` : 'Estimated time remaining'}
                  >
                    ETA <strong>{etaLabel}</strong>
                  </span>
                )}
                <span>
                  Loss <strong className="text-teal-300">{(latest.loss ?? 0).toFixed(5)}</strong>
                </span>
                {typeof latest.psnr === 'number' && (
                  <span className="hidden sm:inline">
                    PSNR <strong className="text-sky-300">{latest.psnr.toFixed(1)} dB</strong>
                  </span>
                )}
                {typeof latest.grad_norm === 'number' && (
                  <span className="hidden md:inline">
                    Grad <strong className="text-amber-300">{latest.grad_norm.toFixed(3)}</strong>
                  </span>
                )}
                {typeof latest.gpu_temp === 'number' && (
                  <span className="hidden lg:inline text-rose-300">{Math.round(latest.gpu_temp)}°C</span>
                )}
                {typeof latest.gpu_power === 'number' && (
                  <span className="hidden lg:inline text-yellow-300">{Math.round(latest.gpu_power)}W</span>
                )}
                <span className="hidden xl:inline text-slate-500">{backendEngine}</span>
              </div>
            ) : (
              <span className="hidden md:inline text-[11px] text-slate-500 truncate">
                {t('telemetry.idle_hint')}
              </span>
            )}
          </div>

          <div className={`flex items-center gap-2 sm:gap-3 relative ${stacked ? 'w-full min-w-0' : 'shrink-0'}`}>
            <ModelAtlas key={activeRunId || "idle"} run={activeRunId} metrics={metrics} running={isRunning} />
            {activeRunId && (
              <div className="relative">
                <button type="button" title={t('samples.ignored_list')} aria-label={t('samples.ignored_list')}
                  aria-haspopup="dialog" aria-expanded={ignoredOpen} onClick={(event) => {
                    event.stopPropagation();
                    setIgnoredOpen((open) => !open);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[10.5px] text-slate-200 hover:bg-slate-800">
                  <ListFilter className="h-3 w-3 text-amber-300" />
                  <span className="hidden xl:inline">{t('samples.ignored_list')}</span>
                  <span>{Object.keys(excludedTargets).length}</span>
                </button>
              </div>
            )}
            <div className="relative">
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setExportMenuOpen((v) => !v);
                }}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-[10.5px] font-mono text-slate-300 hover:text-white whitespace-nowrap cursor-pointer transition-colors"
                title="Export telemetry metrics (CSV, JSON) & chart SVG"
              >
                <Download className="w-3 h-3 text-cyan-400 shrink-0" />
                <span className="hidden sm:inline">{t('telemetry.export')}</span>
              </button>
              {exportMenuOpen && (
                <div
                  onClick={(e) => e.stopPropagation()}
                  className="absolute right-0 bottom-8 w-44 rounded-xl bg-[#0e131f]/98 border border-slate-700/80 shadow-2xl p-1.5 z-50 space-y-0.5 text-[11px]"
                >
                  <button type="button" onClick={() => void exportRun('html')}
                    className="w-full text-left px-2.5 py-1.5 rounded-lg hover:bg-slate-800 text-slate-200 cursor-pointer">
                    {t('telemetry.export_report')}
                  </button>
                  <button
                    type="button"
                    disabled={metrics.length === 0}
                    onClick={() => void exportRun("csv")}
                    className="w-full text-left px-2.5 py-1.5 rounded-lg hover:bg-slate-800 text-slate-200 disabled:opacity-40 cursor-pointer"
                  >
                    {t('telemetry.export_csv')}
                  </button>
                  <button
                    type="button"
                    onClick={() => void exportRun("json")}
                    className="w-full text-left px-2.5 py-1.5 rounded-lg hover:bg-slate-800 text-slate-200 cursor-pointer"
                  >
                    {t('telemetry.export_json')}
                  </button>
                  <button
                    type="button"
                    disabled={metrics.length === 0}
                    onClick={handleExportChartSvg}
                    className="w-full text-left px-2.5 py-1.5 rounded-lg hover:bg-slate-800 text-slate-200 disabled:opacity-40 cursor-pointer"
                  >
                    {t('telemetry.export_svg')}
                  </button>
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setExportMenuOpen(false);
                setCkptDrawerOpen(!ckptDrawerOpen);
              }}
              className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-lg border text-[10.5px] font-mono whitespace-nowrap cursor-pointer transition-colors ${
                dockCkpts.length > 0
                  ? 'bg-emerald-500/15 hover:bg-emerald-500/25 border-emerald-500/40 text-emerald-200'
                  : 'bg-slate-900 hover:bg-slate-800 border-slate-700/80 text-slate-400 hover:text-slate-200'
              }`}
              title="Open Checkpoints slide-over drawer"
            >
              <Download className="w-3 h-3 shrink-0" />
              <span>
                {t('ckpt.button')} ({runCkpts.length})
              </span>
            </button>

            {phaseProgress ? (
              <div className={`${stacked ? 'flex-1 min-w-8' : 'w-36'} h-2 rounded-full bg-slate-800 overflow-hidden`}>
                <div
                  className="h-full bg-gradient-to-r from-sky-500 via-cyan-400 to-indigo-400 transition-all duration-300"
                  style={{ width: `${Math.max(4, Math.min(100, phaseProgress.percent))}%` }}
                />
              </div>
            ) : latest && (
              <div className={`${stacked ? 'flex-1 min-w-8' : 'w-28'} h-1.5 rounded-full bg-slate-800 overflow-hidden`}>
                <div
                  className="h-full bg-gradient-to-r from-indigo-500 to-emerald-400 transition-all duration-200"
                  style={{ width: `${progress}%` }}
                />
              </div>
            )}
            {fill ? null : open ? (
              <ChevronDown className="w-4 h-4 text-slate-400" />
            ) : (
              <ChevronUp className="w-4 h-4 text-slate-400" />
            )}
          </div>
        </div>

        {/* Expanded Live Panel: Tabbed on <lg screens, 3-Column on >=lg */}
        {open && (
          <div className={`border-t border-slate-800/60 flex flex-col ${fill ? 'flex-1 min-h-0' : ''}`}>
            <div className="flex lg:hidden flex-nowrap overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden items-center gap-1 px-3 pt-2">
              {(
                [
                  { id: 'charts', label: t('telemetry.charts') },
                  { id: 'samples', label: `${t('telemetry.samples')} (${samples.length})` },
                  { id: 'console', label: t('telemetry.console') },
                ] as const
              ).map((mt) => (
                <button
                  key={mt.id}
                  type="button"
                  onClick={() => setMobileDockTab(mt.id)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold whitespace-nowrap cursor-pointer border ${
                    mobileDockTab === mt.id
                      ? 'bg-indigo-600/25 border-indigo-400/50 text-indigo-200'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {mt.label}
                </button>
              ))}
            </div>

          <div className={`${fill ? 'flex-1 min-h-0 grid-rows-[minmax(0,1fr)]' : 'h-[280px] sm:h-56'} px-3 sm:px-4 pb-3 pt-1.5 grid grid-cols-1 lg:grid-cols-12 gap-3`}>
            {/* TensorBoard-style Interactive Telemetry Chart */}
            <div className={`${mobileDockTab === 'charts' ? 'flex' : 'hidden'} lg:flex lg:col-span-5 flex-col min-h-0`}>
              {renderControls(true)}
              <div ref={chartContainerRef} className="flex-1 bg-slate-950/85 rounded-xl border border-slate-800/80 p-2 flex flex-col min-h-0">
                {series === 'blocks' ? (
                  <BlockActivityHeatmap metrics={metrics} compact={true} />
                ) : series === 'align' ? (
                  <AlignmentPlot metrics={metrics} compact={true} runId={activeRunId} />
                ) : (
                  <InteractiveMetricChart
                    metrics={metrics}
                    series={series}
                    xAxis={xAxis}
                    smoothing={smoothing}
                    showRaw={showRaw}
                    logScale={logScale}
                    clipOutliers={clipOutliers}
                    zoomRange={zoomRange}
                    onZoomChange={setZoomRange}
                    onOpenSample={setSampleLightbox}
                  />
                )}
              </div>
            </div>

            {/* Sample Evolution / Node & Workflow Outputs Strip */}
            <div className={`${mobileDockTab === 'samples' ? 'flex' : 'hidden'} lg:flex lg:col-span-3 flex-col min-h-0`}>
              <div className="flex items-center justify-between gap-1 mb-1">
                <div className="flex items-center gap-1 min-w-0">
                  <button
                    type="button"
                    onClick={() => setOutputView('samples')}
                    className={`px-1.5 py-0.5 rounded text-[9.5px] uppercase tracking-wider font-semibold border whitespace-nowrap cursor-pointer transition-colors ${
                      outputView === 'samples'
                        ? 'bg-indigo-500/20 border-indigo-400/50 text-indigo-200'
                        : 'bg-slate-950/70 border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {metrics.length > 0 ? t('telemetry.samples') : 'Outputs'} ({samples.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setOutputView('selected')}
                    className={`px-1.5 py-0.5 rounded text-[9.5px] uppercase tracking-wider font-semibold border whitespace-nowrap cursor-pointer transition-colors ${
                      outputView === 'selected'
                        ? 'bg-cyan-500/20 border-cyan-400/50 text-cyan-200'
                        : 'bg-slate-950/70 border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                    title="Inspect live outputs of the currently selected node"
                  >
                    Node
                  </button>
                  <button
                    type="button"
                    onClick={() => setOutputView('all_nodes')}
                    className={`px-1.5 py-0.5 rounded text-[9.5px] uppercase tracking-wider font-semibold border whitespace-nowrap cursor-pointer transition-colors ${
                      outputView === 'all_nodes'
                        ? 'bg-emerald-500/20 border-emerald-400/50 text-emerald-200'
                        : 'bg-slate-950/70 border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                    title="View outputs from all executed nodes in this workflow"
                  >
                    All ({nodeOutputEntries.length})
                  </button>
                </div>
                {outputView === 'samples' && (
                  <div className="flex items-center gap-0.5 text-[9px] font-mono shrink-0">
                    {(['6', '12', 'all'] as const).map((wOpt) => (
                      <button
                        key={wOpt}
                        type="button"
                        onClick={() => setSampleWindow(wOpt)}
                        className={`px-1.5 py-0.5 rounded border whitespace-nowrap cursor-pointer ${
                          sampleWindow === wOpt
                            ? 'bg-indigo-500/25 border-indigo-400/50 text-indigo-200'
                            : 'bg-slate-950 border-slate-800 text-slate-500 hover:text-slate-300'
                        }`}
                      >
                        {wOpt === 'all' ? 'All' : `Last ${wOpt}`}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              {outputView === 'selected' ? (
                <div className="flex-1 overflow-y-auto bg-slate-950/70 rounded-xl border border-slate-800/80 p-2.5 space-y-2">
                  {!selectedNodeId ? (
                    <div className="h-full flex items-center justify-center text-[10.5px] text-slate-500 text-center px-2">
                      Click any node on the canvas (e.g. Data Preview, VAE Encoder, Dataset Loader) to inspect its live outputs here.
                    </div>
                  ) : !selectedSnap ? (
                    <div className="h-full flex flex-col items-center justify-center text-[10.5px] text-slate-500 text-center px-2 gap-1">
                      <span className="font-semibold text-slate-300">{nodeLabels[selectedNodeId] || selectedNodeId}</span>
                      <span>Run the workflow (or &ldquo;Run Up To Here&rdquo;) to inspect live outputs for this node.</span>
                    </div>
                  ) : (
                    <>
                      <div className="flex items-center justify-between gap-2 text-[10px]">
                        <span className="font-semibold text-cyan-300 truncate">
                          {nodeLabels[selectedNodeId] || selectedNodeId}
                        </span>
                        <span className="font-mono text-slate-300 shrink-0">
                          {selectedSnap.primary_label}: <strong className="text-white">{selectedSnap.primary_value}</strong>
                        </span>
                      </div>
                      {selectedSnap.details?.detected_type && (
                        <div className="flex items-center justify-between gap-2 text-[9.5px] font-mono">
                          <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 border border-indigo-500/35 text-indigo-200">
                            {String(selectedSnap.details.detected_type)}
                          </span>
                          <span className="text-slate-400 truncate">
                            from {String(selectedSnap.details.source || '—')}
                          </span>
                        </div>
                      )}
                      {Array.isArray(selectedSnap.details?.gallery) ? (
                        <PreviewGallery key={selectedNodeId} entries={selectedSnap.details.gallery as GalleryEntry[]}
                          total={Number(selectedSnap.details.total || 0)} />
                      ) : selectedSnap.preview_image && (
                        <img
                          src={selectedSnap.preview_image}
                          alt={nodeLabels[selectedNodeId] || selectedNodeId}
                          className="w-full max-h-24 object-contain rounded-lg bg-black/50 border border-slate-800"
                        />
                      )}
                      {selectedSnap.details?.kind === 'text' && (
                        <div className="p-2 rounded-lg bg-slate-900/90 border border-violet-500/30 text-[11px] font-mono text-violet-200 leading-relaxed break-words">
                          {String(selectedSnap.details.text || '')}
                        </div>
                      )}
                      {selectedSnap.details?.kind === 'tensor' && (
                        <div className="p-2 rounded-lg bg-slate-900/90 border border-indigo-500/30 text-[10.5px] font-mono space-y-0.5">
                          <div className="text-indigo-300 font-semibold">{String(selectedSnap.details.shape || '')}</div>
                          <div className="text-slate-400 text-[9.5px]">{String(selectedSnap.details.stats || '')}</div>
                        </div>
                      )}
                      {selectedSnap.details?.kind === 'json' && (
                        <pre className="p-2 rounded-lg bg-slate-900/90 border border-slate-800 text-[9.5px] font-mono text-slate-300 overflow-x-auto whitespace-pre-wrap">
                          {String(selectedSnap.details.text || '')}
                        </pre>
                      )}
                      {!selectedSnap.details && selectedSnap.secondary_label && (
                        <div className="text-[10px] font-mono text-slate-400">
                          {selectedSnap.secondary_label}: <span className="text-slate-200">{selectedSnap.secondary_value}</span>
                        </div>
                      )}
                    </>
                  )}
                </div>
              ) : outputView === 'all_nodes' ? (
                <div className="flex-1 overflow-y-auto bg-slate-950/70 rounded-xl border border-slate-800/80 p-2 space-y-1.5">
                  {nodeOutputEntries.length === 0 ? (
                    <div className="h-full flex items-center justify-center text-[10.5px] text-slate-500 text-center px-2">
                      Run any workflow to see all generated node outputs here.
                    </div>
                  ) : (
                    nodeOutputEntries.map(([nid, snap]) => (
                      <div
                        key={nid}
                        className="p-2 rounded-lg bg-slate-900/90 border border-slate-800/90 space-y-1"
                      >
                        <div className="flex items-center justify-between gap-2 text-[10px]">
                          <span className="font-semibold text-slate-200 truncate">{nodeLabels[nid] || nid}</span>
                          <span className="font-mono text-emerald-300 shrink-0">
                            {snap.primary_label}: {snap.primary_value}
                          </span>
                        </div>
                        {snap.details?.kind === 'text' && (
                          <div className="text-[10px] font-mono text-violet-200 line-clamp-2 break-words">
                            {String(snap.details.text || '')}
                          </div>
                        )}
                        {snap.details?.kind === 'tensor' && (
                          <div className="text-[9.5px] font-mono text-indigo-300">
                            {String(snap.details.shape || '')} · {String(snap.details.stats || '')}
                          </div>
                        )}
                        {Array.isArray(snap.details?.gallery) && (
                          <PreviewGallery entries={snap.details.gallery as GalleryEntry[]} total={Number(snap.details.total || 0)} />
                        )}
                      </div>
                    ))
                  )}
                </div>
              ) : (
                <div
                  ref={timelineScrollRef}
                  onWheel={(e) => {
                    if (timelineScrollRef.current && Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
                      timelineScrollRef.current.scrollLeft += e.deltaY;
                    }
                  }}
                  className="flex-1 flex items-center gap-2 overflow-x-auto overflow-y-hidden bg-slate-950/70 rounded-xl border border-slate-800/80 p-2"
                >
                  {samples.length === 0 ? (
                    <div className="text-[10.5px] text-slate-500 mx-auto text-center px-2 leading-snug">
                      {t('telemetry.no_samples')}
                    </div>
                  ) : (
                    (() => {
                      const indexed = samples.map((s, origIdx) => ({ s, origIdx }));
                      const sliced =
                        sampleWindow === 'all' ? indexed : indexed.slice(-Number(sampleWindow));
                      return sliced.reverse().map(({ s, origIdx }) => (
                        <button
                          key={`${s.step}-${origIdx}`}
                          type="button"
                          onClick={() => setTimelineIdx(origIdx)}
                          className="shrink-0 flex flex-col items-center gap-1 bg-slate-900/90 hover:bg-slate-800/90 p-1 rounded-lg border border-slate-800 hover:border-indigo-400/70 transition-colors cursor-pointer"
                          title={`Click to inspect Input → Output & Prompt at step ${s.step}`}
                        >
                          <div className="relative">
                            {s.video_url ? (
                              <>
                                <video
                                  src={s.video_url}
                                  poster={s.image}
                                  muted
                                  loop
                                  playsInline
                                  preload="metadata"
                                  onMouseEnter={(e) => { void e.currentTarget.play().catch(() => {}); }}
                                  onMouseLeave={(e) => { e.currentTarget.pause(); e.currentTarget.currentTime = 0; }}
                                  className="w-24 h-24 object-cover rounded-md"
                                />
                                <span className="pointer-events-none absolute top-1 right-1 px-1 py-0.5 rounded bg-black/75 text-[8px] font-mono text-emerald-300 border border-emerald-400/40 leading-none">
                                  ▶ MP4
                                </span>
                              </>
                            ) : (
                              <img
                                src={s.image}
                                alt={`Step ${s.step}`}
                                className="w-24 h-24 object-cover rounded-md"
                              />
                            )}
                            {s.ref_images && s.ref_images.length > 0 && (
                              <div className="absolute bottom-1 left-1 flex items-center gap-0.5 bg-black/65 p-0.5 rounded-md backdrop-blur-xs">
                                {s.ref_images.slice(0, 3).map((refUrl, rIdx) => (
                                  <img
                                    key={rIdx}
                                    src={refUrl}
                                    alt={`Ref ${rIdx + 1}`}
                                    className="w-5 h-5 object-cover rounded-xs border border-sky-400/70"
                                  />
                                ))}
                              </div>
                            )}
                          </div>
                          <span className="text-[9px] font-mono text-slate-400 max-w-[96px] truncate">
                            {isPredictedX0(s) ? `x₀ · #${s.step}` : s.prompt || `step ${s.step}`}
                            {typeof s.loss === 'number' ? ` · ${s.loss.toFixed(3)}` : s.input_image ? ' · I/O' : ''}
                          </span>
                        </button>
                      ));
                    })()
                  )}
                </div>
              )}
            </div>

            {/* Engine Console */}
            <div className={`${mobileDockTab === 'console' ? 'flex' : 'hidden'} lg:flex lg:col-span-4 flex-col min-h-0`}>
              <div className="flex items-center justify-between gap-1.5 mb-1">
                <div className="flex items-center gap-1.5 text-[10px] uppercase tracking-wider font-semibold text-slate-400 whitespace-nowrap">
                  <Terminal className="w-3 h-3 shrink-0" />
                  <span>{t('telemetry.console')}</span>
                </div>
                <div className="flex items-center gap-1.5 text-[9px] font-mono shrink-0">
                  <label
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-slate-300 cursor-pointer select-none whitespace-nowrap"
                    title={t('telemetry.auto_scroll_tip')}
                  >
                    <input
                      type="checkbox"
                      checked={autoScrollLogs}
                      onChange={(e) => setAutoScrollLogs(e.target.checked)}
                      className="accent-indigo-500 w-2.5 h-2.5 cursor-pointer"
                    />
                    <span>{t('telemetry.auto_scroll')}</span>
                  </label>
                  <button
                    type="button"
                    onClick={() => handleCopyLogs(false)}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-slate-300 hover:text-white whitespace-nowrap cursor-pointer"
                    title="Copy console logs to clipboard"
                  >
                    <Copy className="w-2.5 h-2.5 shrink-0" />
                    <span>{copiedDiag === 'logs' ? t('common.copied') : t('telemetry.copy_logs')}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleCopyLogs(true)}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-indigo-500/20 hover:bg-indigo-500/35 border border-indigo-400/40 text-indigo-200 whitespace-nowrap cursor-pointer"
                    title="Copy Markdown Issue Report (GPU, RAM, Peak VRAM/Temp/Power + Console Logs)"
                  >
                    <Copy className="w-2.5 h-2.5 shrink-0" />
                    <span>{copiedDiag === 'report' ? t('common.copied') : t('telemetry.copy_report')}</span>
                  </button>
                </div>
              </div>
              <div
                ref={consoleBoxRef}
                className="flex-1 overflow-y-auto select-text bg-slate-950/90 rounded-xl border border-slate-800/80 p-2 font-mono text-[10.5px] space-y-1"
              >
                {logs.length === 0 ? (
                  <div className="text-slate-600">{t('telemetry.console_ready')}</div>
                ) : (
                  logs.slice(-60).map((entry) => (
                    <div
                      key={entry.id}
                      className={`leading-snug ${
                        entry.level === 'error'
                          ? 'text-rose-400'
                          : entry.level === 'warn'
                            ? 'text-amber-300'
                            : 'text-slate-300'
                      }`}
                    >
                      <span className="text-slate-600 mr-1.5">[{entry.ts}]</span>
                      <span>{trainingNotice(entry.message, t)}{entry.level === 'error' && <ErrorFix message={entry.message} />}</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
          </div>
        )}
      </div>

      {/* Right-Edge Slide-Over Flyout for Saved Checkpoints (never collides with MiniMap or Dock) */}
      {ckptDrawerOpen && (
        <div
          onClick={() => setCkptDrawerOpen(false)}
          className="fixed inset-0 z-[55] bg-black/40 backdrop-blur-[2px] flex justify-end"
        >
          <aside
            onClick={(e) => e.stopPropagation()}
            className="w-[390px] max-w-[92vw] h-full bg-[#0b101d]/98 border-l border-slate-700/80 shadow-2xl flex flex-col p-4 gap-3"
          >
            <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
              <div>
                <h3 className="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
                  <Download className="w-3.5 h-3.5" />
                  {t('ckpt.title')} ({dockCkpts.length})
                </h3>
                <p className="text-[10px] text-slate-400 mt-0.5">
                  {ckptScope === 'run'
                    ? 'Filtered to artifacts generated by this workflow / run'
                    : 'All saved LoRAs, Plato\u2019s Keys & optimizer states'}
                </p>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={fetchDockCheckpoints}
                  className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[10px] font-mono text-slate-300 cursor-pointer"
                  title="Refresh checkpoint list"
                >
                  {t('ckpt.refresh')}
                </button>
                <button
                  type="button"
                  onClick={() => setCkptDrawerOpen(false)}
                  className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            {ckptDrawerOpen && (
              <div className="flex items-center gap-1 p-1 rounded-xl bg-slate-950/90 border border-slate-800">
                <button
                  type="button"
                  onClick={() => setCkptScope('run')}
                  className={`flex-1 py-1 rounded-lg text-[11px] font-semibold cursor-pointer transition-colors ${
                    ckptScope === 'run'
                      ? 'bg-emerald-600/30 text-emerald-200 border border-emerald-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {t('ckpt.this_workflow')} ({runCkpts.length})
                </button>
                <button
                  type="button"
                  onClick={() => setCkptScope('all')}
                  className={`flex-1 py-1 rounded-lg text-[11px] font-semibold cursor-pointer transition-colors ${
                    ckptScope === 'all'
                      ? 'bg-indigo-600/30 text-indigo-200 border border-indigo-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {t('ckpt.all_history')} ({allCkpts.length})
                </button>
              </div>
            )}

            <div className="flex-1 overflow-y-auto space-y-2 pr-1">
              {dockCkpts.length === 0 ? (
                <div className="text-xs text-slate-500 text-center py-12 px-4 space-y-2">
                  <div>
                    {ckptScope === 'run'
                      ? 'No checkpoints saved for this workflow/run yet.'
                      : 'No saved .safetensors checkpoints yet.'}
                  </div>
                  {ckptScope === 'run' && allCkpts.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setCkptScope('all')}
                      className="text-indigo-400 hover:text-indigo-300 underline cursor-pointer text-[11px]"
                    >
                      Browse {allCkpts.length} artifacts from all runs →
                    </button>
                  )}
                </div>
              ) : (
                dockCkpts.map((ck) => {
                  const stepTag = extractCheckpointStepTag(ck.filename, ck.kind);
                  return (
                  <div
                    key={ck.rel_path}
                    className="p-2.5 rounded-xl bg-slate-900/90 border border-slate-800 hover:border-emerald-500/40 transition-colors flex items-center justify-between gap-2"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[9px] font-mono uppercase shrink-0 ${
                            ck.kind === 'platos_key'
                              ? 'bg-amber-500/20 text-amber-300 border border-amber-400/30'
                              : ck.kind === 'optimizer_state'
                                ? 'bg-slate-700/60 text-slate-300 border border-slate-600'
                                : 'bg-emerald-500/20 text-emerald-300 border border-emerald-400/30'
                          }`}
                        >
                          {ck.kind === 'platos_key' ? 'Key' : ck.kind === 'optimizer_state' ? 'State' : 'LoRA'}
                        </span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[9.5px] font-mono font-bold shrink-0 border ${
                            stepTag.isFinal
                              ? 'bg-emerald-500/25 text-emerald-200 border-emerald-400/50'
                              : 'bg-cyan-500/20 text-cyan-200 border-cyan-400/40'
                          }`}
                        >
                          {stepTag.label}
                        </span>
                        <span className="text-[11px] font-mono font-semibold text-slate-100 truncate" title={ck.rel_path}>
                          {ck.filename}
                        </span>
                      </div>
                      <div className="text-[10px] font-mono text-slate-500 mt-0.5 truncate">
                        {ck.folder} · <span className="text-slate-300">{ck.size_mb.toFixed(1)} MB</span>
                      </div>
                    </div>
                    <a
                      href={`/api/checkpoints/download?path=${encodeURIComponent(ck.rel_path)}`}
                      download={ck.filename}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-emerald-600/25 hover:bg-emerald-600/45 border border-emerald-500/45 text-[10.5px] font-semibold text-emerald-200 shrink-0 transition-colors"
                    >
                      <Download className="w-3 h-3" />
                      <span>{t('ckpt.download')}</span>
                    </a>
                    <button type="button" disabled={isRunning}
                      title={t('ckpt.delete')} aria-label={t('ckpt.delete')}
                      onClick={() => void deleteCheckpoint(ck)}
                      className="shrink-0 rounded-lg p-2 text-rose-300 hover:bg-rose-500/20 disabled:opacity-40">
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                  );
                })
              )}
            </div>
          </aside>
        </div>
      )}

      {/* Full-Size TensorBoard Chart Explorer Modal */}
      {expandedModal && (
        <div
          onClick={() => setExpandedModal(false)}
          className="fixed inset-0 z-50 bg-black/75 backdrop-blur-md flex items-center justify-center p-2 sm:p-6"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-5xl h-[90dvh] sm:h-[74vh] rounded-2xl bg-[#0b0f1a]/98 border border-slate-700/70 shadow-2xl flex flex-col overflow-y-auto p-2 sm:p-5"
          >
            <div className="flex items-center justify-between mb-3">
              <div>
                <h3 className="text-sm font-bold text-white">Telemetry &amp; Loss Curve Explorer</h3>
                <p className="text-xs text-slate-400">
                  {t('samples.chart_actions_hint')}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setExpandedModal(false)}
                className="p-2 rounded-xl text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {renderControls(false)}

            <div className="flex-1 bg-slate-950/90 rounded-2xl border border-slate-800 p-4 flex flex-col min-h-0">
              {series === 'blocks' ? (
                <BlockActivityHeatmap metrics={metrics} compact={false} />
              ) : series === 'align' ? (
                <AlignmentPlot metrics={metrics} compact={false} runId={activeRunId} />
              ) : (
                <InteractiveMetricChart
                  metrics={metrics}
                  series={series}
                  xAxis={xAxis}
                  smoothing={smoothing}
                  showRaw={showRaw}
                  logScale={logScale}
                  clipOutliers={clipOutliers}
                  zoomRange={zoomRange}
                  onZoomChange={setZoomRange}
                  onOpenSample={setSampleLightbox}
                  height={260}
                />
              )}
            </div>
          </div>
        </div>
      )}

      {/* Sample Transformation Timeline Lightbox (Input -> Output + Prompt + Prev/Next Step) */}
      {timelineIdx !== null && samples[timelineIdx] && (() => {
        const cur = samples[timelineIdx];
        const legacyX0 = cur.prompt === LEGACY_X0_LABEL;
        const predictedX0 = isPredictedX0(cur);
        const stepMetric = legacyX0 ? metrics.find((metric) => metric.step === cur.step) : undefined;
        const prompt = legacyX0
          ? stepMetric?.step_samples?.find((sample) => sample.path === stepMetric.sample_path)?.caption
          : cur.prompt;
        const hasPrev = timelineIdx > 0;
        const hasNext = timelineIdx < samples.length - 1;
        const curKey = sameSampleKey(cur);
        const sameSeries = curKey
          ? samples
              .map((item, idx) => (sameSampleKey(item) === curKey ? idx : -1))
              .filter((idx) => idx >= 0)
          : [timelineIdx];
        const seriesPos = sameSeries.indexOf(timelineIdx);
        const hasSamePrev = sameSeries.length > 1 && seriesPos > 0;
        const hasSameNext = sameSeries.length > 1 && seriesPos >= 0 && seriesPos < sameSeries.length - 1;
        const effectiveBaseIdx =
          compareBaseIdx !== null &&
          compareBaseIdx >= 0 &&
          compareBaseIdx < samples.length &&
          compareBaseIdx !== timelineIdx
            ? compareBaseIdx
            : sameSeries.length > 1
              ? (sameSeries[0] !== timelineIdx ? sameSeries[0] : sameSeries[sameSeries.length - 1])
              : timelineIdx > 0
                ? timelineIdx - 1
                : samples.length > 1
                  ? 1
                  : null;
        const baseSample = effectiveBaseIdx !== null ? samples[effectiveBaseIdx] : null;
        const sampleSrc = (item: SamplePreview) =>
          item.sample_path && !isPredictedX0(item)
            ? `/api/dataset/image?path=${encodeURIComponent(item.sample_path)}&max_size=768`
            : item.image;
        const modeOptions: Array<{ id: 'single' | SampleCompareMode; label: string }> = [
          { id: 'single', label: t('telemetry.compare_single') },
          { id: 'side_by_side', label: t('telemetry.compare_side_by_side') },
          { id: 'slider', label: t('telemetry.compare_slider') },
          { id: 'overlay', label: t('telemetry.compare_overlay') },
          { id: 'diff', label: t('telemetry.compare_diff') },
        ];
        return (
          <div
            onClick={() => setTimelineIdx(null)}
            className="fixed inset-0 z-[60] bg-black/80 backdrop-blur-md flex items-center justify-center p-6"
          >
            <div
              onClick={(e) => e.stopPropagation()}
              className="max-w-5xl w-full h-[82vh] max-h-[820px] flex flex-col rounded-2xl bg-[#0e131f] border border-slate-700 shadow-2xl overflow-hidden"
            >
              <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between gap-3 shrink-0">
                <div className="min-w-0 flex-1 text-xs font-mono text-slate-200 flex items-center gap-2 overflow-hidden">
                  <strong className="text-emerald-300 shrink-0">Sample Timeline · Step #{cur.step}</strong>
                  {typeof cur.loss === 'number' && (
                    <span className="shrink-0 px-1.5 py-0.5 rounded bg-rose-500/20 border border-rose-400/35 text-[10px] text-rose-200">
                      loss {(cur.loss ?? 0).toFixed(5)}
                    </span>
                  )}
                  {typeof cur.timestep === 'number' && (
                    <span className="shrink-0 px-1.5 py-0.5 rounded bg-cyan-500/20 border border-cyan-400/35 text-[10px] text-cyan-200">
                      t={cur.timestep.toFixed(2)}
                    </span>
                  )}
                  {cur.sample_name && (
                    <span className="text-slate-400 truncate min-w-0" title={cur.sample_name}>
                      ({cur.sample_name})
                    </span>
                  )}
                  <span className="text-[10px] text-slate-500 shrink-0">
                    {timelineIdx + 1} / {samples.length}
                  </span>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  {sameSeries.length > 1 && (
                    <>
                      <button
                        type="button"
                        disabled={!hasSamePrev}
                        onClick={() => hasSamePrev && setTimelineIdx(sameSeries[seriesPos - 1])}
                        title={
                          hasSamePrev
                            ? `${t('telemetry.same_sample_prev')} (Step #${samples[sameSeries[seriesPos - 1]].step})`
                            : t('telemetry.same_sample_prev')
                        }
                        aria-label={t('telemetry.same_sample_prev')}
                        className="w-7 h-7 inline-flex items-center justify-center rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-30 text-[12px] font-mono text-sky-200 cursor-pointer shrink-0"
                      >
                        ↑
                      </button>
                      <button
                        type="button"
                        disabled={!hasSameNext}
                        onClick={() => hasSameNext && setTimelineIdx(sameSeries[seriesPos + 1])}
                        title={
                          hasSameNext
                            ? `${t('telemetry.same_sample_next')} (Step #${samples[sameSeries[seriesPos + 1]].step})`
                            : t('telemetry.same_sample_next')
                        }
                        aria-label={t('telemetry.same_sample_next')}
                        className="w-7 h-7 inline-flex items-center justify-center rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-30 text-[12px] font-mono text-sky-200 cursor-pointer shrink-0"
                      >
                        ↓
                      </button>
                    </>
                  )}
                  <button
                    type="button"
                    disabled={!hasPrev}
                    onClick={() => hasPrev && setTimelineIdx(timelineIdx - 1)}
                    className="w-[74px] h-7 inline-flex items-center justify-center whitespace-nowrap rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-30 text-[11px] font-mono text-slate-200 cursor-pointer shrink-0"
                  >
                    ← Prev
                  </button>
                  <button
                    type="button"
                    disabled={!hasNext}
                    onClick={() => hasNext && setTimelineIdx(timelineIdx + 1)}
                    className="w-[74px] h-7 inline-flex items-center justify-center whitespace-nowrap rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-30 text-[11px] font-mono text-slate-200 cursor-pointer shrink-0"
                  >
                    Next →
                  </button>
                  <button
                    type="button"
                    onClick={() => setTimelineIdx(null)}
                    className="w-7 h-7 inline-flex items-center justify-center rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer shrink-0"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              </div>

              {samples.length >= 2 && (
                <div className="px-4 py-1.5 border-b border-slate-800/80 bg-slate-900/60 flex flex-wrap items-center justify-between gap-2 shrink-0">
                  <div className="flex items-center gap-1 overflow-x-auto min-w-0">
                    {sameSeries.length > 1 && sameSeries.map((idx) => {
                      const item = samples[idx];
                      const active = idx === timelineIdx;
                      const isBase = compareMode !== 'single' && idx === effectiveBaseIdx;
                      return (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => setTimelineIdx(idx)}
                          className={`px-2 py-0.5 rounded-md text-[10px] font-mono whitespace-nowrap border cursor-pointer transition-colors ${
                            active
                              ? 'bg-emerald-500/20 border-emerald-400/60 text-emerald-200'
                              : isBase
                                ? 'bg-sky-500/20 border-sky-400/60 text-sky-200'
                                : 'bg-slate-800/80 border-slate-700 text-slate-300 hover:bg-slate-700'
                          }`}
                        >
                          #{item.step}
                        </button>
                      );
                    })}
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                    <div className="flex items-center gap-1">
                      {modeOptions.map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => setCompareMode(opt.id)}
                          className={`px-2 py-0.5 rounded-md text-[10px] font-mono whitespace-nowrap border cursor-pointer transition-colors ${
                            compareMode === opt.id
                              ? 'bg-indigo-500/25 border-indigo-400/70 text-indigo-100'
                              : 'bg-slate-800/80 border-slate-700 text-slate-300 hover:bg-slate-700'
                          }`}
                        >
                          {opt.label}
                        </button>
                      ))}
                    </div>
                    {compareMode !== 'single' && effectiveBaseIdx !== null && (
                      <label className="flex items-center gap-1 text-[10px] font-mono text-slate-400">
                        <span>{t('telemetry.compare_vs')}</span>
                        <select
                          value={effectiveBaseIdx}
                          onChange={(e) => setCompareBaseIdx(Number(e.target.value))}
                          className="bg-slate-950 border border-slate-700 rounded-md px-1.5 py-0.5 text-[10px] font-mono text-sky-200 max-w-[180px] focus:outline-none focus:border-indigo-400"
                        >
                          {samples.map((item, idx) =>
                            idx === timelineIdx ? null : (
                              <option key={idx} value={idx}>
                                Step #{item.step} · {(item.prompt || item.sample_name || `#${idx + 1}`).slice(0, 28)}
                              </option>
                            )
                          )}
                        </select>
                      </label>
                    )}
                  </div>
                </div>
              )}

              <div className="flex-1 min-h-0 p-4 flex flex-col gap-3 bg-slate-950 overflow-hidden">
                {compareMode !== 'single' && baseSample ? (
                  <SampleCompareView
                    mode={compareMode}
                    baseSample={baseSample}
                    currentSample={cur}
                    baseSrc={sampleSrc(baseSample)}
                    currentSrc={sampleSrc(cur)}
                    split={compareSplit}
                    onSplitChange={setCompareSplit}
                    opacity={compareOpacity}
                    onOpacityChange={setCompareOpacity}
                    diffBoost={diffBoost}
                    onDiffBoostChange={setDiffBoost}
                    labels={{
                      boost: t('telemetry.compare_boost'),
                      play: 'Play',
                      pause: 'Pause',
                    }}
                  />
                ) : (() => {
                  const refs = cur.ref_images && cur.ref_images.length > 0
                    ? cur.ref_images
                    : cur.input_image
                      ? [cur.input_image]
                      : [];
                  const cols =
                    1 +
                    refs.length +
                    (cur.noisy_image ? 1 : 0) +
                    (cur.target_image ? 1 : 0);
                  const gridCls =
                    cols >= 4
                      ? 'grid-cols-2 md:grid-cols-4'
                      : cols === 3
                        ? 'grid-cols-1 md:grid-cols-3'
                        : cols === 2
                          ? 'grid-cols-1 md:grid-cols-2'
                          : 'grid-cols-1';
                  return (
                    <div className={`flex-1 min-h-0 grid gap-3 ${gridCls}`}>
                      {refs.map((refSrc, rIdx) => (
                        <div key={rIdx} className="h-full min-h-0 flex flex-col items-center gap-1.5 bg-slate-900/70 p-2 rounded-xl border border-sky-500/35 overflow-hidden">
                          <span className="text-[10px] font-mono uppercase tracking-wider text-sky-300 shrink-0">
                            {refs.length === 1 ? 'Input / Guide' : `Ref #${rIdx + 1}${rIdx === 0 ? ' (Guide)' : ''}`}
                          </span>
                          <div className="flex-1 min-h-0 w-full flex items-center justify-center overflow-hidden">
                            <img
                              src={refSrc}
                              alt={`Ref ${rIdx + 1}`}
                              className="max-h-full max-w-full object-contain rounded-lg"
                            />
                          </div>
                        </div>
                      ))}
                      {cur.noisy_image && (
                        <div className="h-full min-h-0 flex flex-col items-center gap-1.5 bg-slate-900/70 p-2 rounded-xl border border-rose-500/35 overflow-hidden">
                          <span className="text-[10px] font-mono uppercase tracking-wider text-rose-300 shrink-0">
                            Noisy Input xₜ{typeof cur.timestep === 'number' ? ` (t=${cur.timestep.toFixed(2)})` : ''}
                          </span>
                          <div className="flex-1 min-h-0 w-full flex items-center justify-center overflow-hidden">
                            <img
                              src={cur.noisy_image}
                              alt="Noisy Input"
                              className="max-h-full max-w-full object-contain rounded-lg"
                            />
                          </div>
                        </div>
                      )}
                      <div className="h-full min-h-0 flex flex-col items-center gap-1.5 bg-slate-900/70 p-2 rounded-xl border border-emerald-500/35 overflow-hidden">
                        <span className="text-[10px] font-mono uppercase tracking-wider text-emerald-300 shrink-0">
                          {cur.video_url
                            ? `Validation Video (Step ${cur.step})`
                            : metrics.length === 0 && typeof cur.loss !== 'number' && !cur.noisy_image
                              ? `Workflow Output · ${cur.sample_name || `Item #${cur.step}`}`
                              : `Predicted x₀ (Step ${cur.step})`}
                        </span>
                        <div className="flex-1 min-h-0 w-full flex items-center justify-center overflow-hidden">
                          {cur.video_url ? (
                            <video
                              key={cur.video_url}
                              src={cur.video_url}
                              poster={cur.image}
                              controls
                              autoPlay
                              loop
                              playsInline
                              className="max-h-full max-w-full rounded-lg"
                            />
                          ) : (
                            <img
                              src={
                                cur.sample_path && !predictedX0
                                  ? `/api/dataset/image?path=${encodeURIComponent(cur.sample_path)}&max_size=768`
                                  : cur.image
                              }
                              alt={`Step ${cur.step}`}
                              className="max-h-full max-w-full object-contain rounded-lg"
                            />
                          )}
                        </div>
                      </div>
                      {cur.target_image && (
                        <div className="h-full min-h-0 flex flex-col items-center gap-1.5 bg-slate-900/70 p-2 rounded-xl border border-amber-500/35 overflow-hidden">
                          <span className="text-[10px] font-mono uppercase tracking-wider text-amber-300 shrink-0">
                            Target (Ground Truth)
                          </span>
                          <div className="flex-1 min-h-0 w-full flex items-center justify-center overflow-hidden">
                            <img
                              src={cur.target_image}
                              alt="Target"
                              className="max-h-full max-w-full object-contain rounded-lg"
                            />
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })()}

                {(prompt || predictedX0) && (
                  <div className="shrink-0 rounded-xl bg-slate-900/90 border border-slate-800 p-3 space-y-1">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-violet-300 font-semibold">
                      {t(predictedX0 ? 'samples.training_caption' : 'telemetry.prompt_caption')}
                    </span>
                    <p className="text-xs text-slate-200 leading-relaxed whitespace-pre-wrap max-h-24 overflow-y-auto">
                      {prompt || t('samples.no_training_caption')}
                    </p>
                  </div>
                )}
              </div>
            </div>
          </div>
        );
      })()}

      {ignoredOpen && activeRunId && (
        <IgnoredTargetsModal key={activeRunId} runId={activeRunId} exclusions={excludedTargets} metrics={metrics}
          onRestore={(path, step) => changeExclusion({ path, step }, false)} onClose={() => setIgnoredOpen(false)} />
      )}

      {/* Dataset Artifact Preview Lightbox (Lightweight <=768px WebP + Source/Target + Prompt) */}
      {sampleAction && <div role="alert" className="fixed bottom-4 right-4 z-[90] rounded bg-rose-950 p-3 text-rose-100">{sampleAction}<button className="ml-3" onClick={() => setSampleAction('')}>×</button></div>}
      {sampleLightbox && (
        <div
          onClick={() => setSampleLightbox(null)}
          className="fixed inset-0 z-[60] bg-black/80 backdrop-blur-md flex items-center justify-center p-2 sm:p-6"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            role="dialog" aria-modal="true" aria-label={sampleLightbox.name}
            className="max-w-4xl w-full h-[92dvh] sm:h-[86dvh] max-h-[840px] flex flex-col rounded-2xl bg-[#0e131f] border border-slate-700 shadow-2xl overflow-hidden"
          >
            <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between gap-3 shrink-0">
              <div className="min-w-0 text-xs font-mono text-slate-200 flex items-center gap-2">
                <span className="shrink-0">#{sampleLightbox.step}</span>
                <span>·</span>
                <strong className="truncate text-indigo-300">{sampleLightbox.name}</strong>
                {artifactInfo && artifactInfo.width > 0 && (
                  <span className="hidden md:inline shrink-0 text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">
                    {artifactInfo.width}×{artifactInfo.height} · {artifactInfo.size_kb} KB (preview ≤768px WebP)
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={() => setSampleLightbox(null)}
                className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="flex-1 min-h-0 p-2 sm:p-4 flex flex-col gap-3 bg-slate-950 overflow-y-auto">
              {sampleLightbox.batch.length > 1 && (
                <label className="flex shrink-0 items-center gap-2 text-xs text-slate-300">
                  {t('layout.target')}
                  <select value={sampleLightbox.path} className="min-w-0 flex-1 truncate rounded border border-slate-700 bg-slate-900 p-1.5"
                    onChange={(event) => {
                      const next = sampleLightbox.batch.find((sample) => sample.path === event.target.value);
                      if (next) setSampleLightbox({ ...next, step: sampleLightbox.step, batch: sampleLightbox.batch });
                    }}>
                    {sampleLightbox.batch.map((sample) => <option key={sample.path} value={sample.path}>{sample.name}</option>)}
                  </select>
                </label>
              )}
              <div className="grid flex-1 grid-cols-[repeat(auto-fit,minmax(min(100%,180px),1fr))] gap-3">
                {[sampleLightbox, ...(sampleLightbox.references || [])].map((item, index) => {
                  const label = index ? t('node.preview_input', { number: index }) : t('layout.target');
                  const path = encodeURIComponent(item.path);
                  const info = index === 0 && artifactInfo?.filename === item.name ? artifactInfo : {
                    kind: item.kind,
                    media_url: `/api/dataset/media?path=${path}`,
                    image_url: item.kind === 'video' ? `/api/dataset/image?path=${path}&max_size=768` : null,
                    caption: item.kind === 'text' && index === 0 ? sampleLightbox.caption : undefined,
                  };
                  return (
                    <figure key={`${index}:${item.path}`} className="flex min-w-0 flex-col gap-2 rounded-xl border border-slate-800 bg-slate-900/70 p-2">
                      <figcaption className="truncate text-center text-xs text-slate-300" title={item.path}>
                        <span className={index ? 'text-sky-300' : 'text-emerald-300'}>{label}</span>
                        {' · '}{[item.folder, item.name].filter(Boolean).join('/')}
                      </figcaption>
                      <div className="flex min-h-10 flex-1 items-center justify-center overflow-hidden [&&_img]:max-h-[36vh] [&&_video]:max-h-[36vh]">
                        <ArtifactMedia info={info} path={item.path} name={item.name} />
                      </div>
                    </figure>
                  );
                })}
              </div>

              <SampleLossChart key={sampleLightbox.path} points={samplePoints} selectedStep={sampleLightbox.step}
                loading={Boolean(activeRunId && !historical)} runMean={runMean} highLoss={highLoss} />

              {/* Prompt / Caption Box */}
              <div className="shrink-0 rounded-xl bg-slate-900/90 border border-slate-800 p-3 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-violet-300 font-semibold">
                    {t('samples.training_caption')}
                  </span>
                  {sampleLightbox.caption && (
                    <button
                      type="button"
                      onClick={() => {
                        navigator.clipboard?.writeText(sampleLightbox.caption!);
                        setCopiedPrompt(true);
                        setTimeout(() => setCopiedPrompt(false), 1500);
                      }}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] font-mono text-slate-300 cursor-pointer"
                    >
                      <Copy className="w-2.5 h-2.5" />
                      <span>{copiedPrompt ? 'Copied!' : 'Copy'}</span>
                    </button>
                  )}
                </div>
                <p className="text-xs text-slate-200 leading-relaxed whitespace-pre-wrap max-h-28 overflow-y-auto">
                  {sampleLightbox.caption || t('samples.no_training_caption')}
                </p>
                {artifactInfo?.caption && artifactInfo.caption !== sampleLightbox.caption && (
                  <details className="text-[11px] text-slate-400">
                    <summary className="cursor-pointer">{t('samples.file_caption')}</summary>
                    <p className="mt-1 max-h-20 overflow-y-auto whitespace-pre-wrap">{artifactInfo.caption}</p>
                  </details>
                )}
              </div>
              <div className="text-[10px] font-mono text-slate-500 break-all">{sampleLightbox.path}</div>
            </div>
            {activeRunId && (
              <div className="flex shrink-0 justify-end border-t border-slate-800 px-3 py-2">
                <button type="button" className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-200 hover:bg-amber-500/20"
                  onClick={() => void changeExclusion(sampleLightbox, !(sampleLightbox.path in excludedTargets))}>
                  {t(sampleLightbox.path in excludedTargets ? 'telemetry.restore_target' : 'telemetry.skip_target')}
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
