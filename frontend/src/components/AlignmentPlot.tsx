import { Download, ImageDown, Maximize2, Minus, Pause, Play, Plus, RotateCcw, Tag, Waypoints, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { createPortal } from 'react-dom';
import { useTween } from '../hooks/useTween';
import { useI18n } from '../i18n';
import type { AlignmentPoint, StepMetric } from '../types/graph';

const PAD = 22;
const MAX_ZOOM = 60;

interface View {
  x: number;
  y: number;
  zoom: number;
}
const HOME: View = { x: 0, y: 0, zoom: 1 };
const GLIDE_MS = 700;
/** the replay gives the first alignment, where nearly all the movement is, more time */
const FIRST_GLIDE_MS = 2200;
/** mean movement (plot units, which span -1..1) worth a replay frame of its own */
const VISIBLE_MOVE = 0.004;
/** a donor point this close to its target (in plot units, which span -1..1) counts as matched */
const MATCH = 0.06;

const donorAt = (p: AlignmentPoint, before: boolean) => (before ? [p.bx, p.by] : [p.dx, p.dy]);
const gap = (p: AlignmentPoint, before: boolean) => {
  const [x, y] = donorAt(p, before);
  return Math.hypot(x - p.tx, y - p.ty);
};
const meanGap = (points: AlignmentPoint[], before: boolean) => points.reduce((sum, p) => sum + gap(p, before), 0) / points.length;

/** Mean distance the donor points travel from frame ``from`` to frame ``to``; -1 is before any alignment. */
function movement(frames: StepMetric[], from: number, to: number): number {
  const first = frames[0].alignment_points as AlignmentPoint[];
  const at = (i: number) => (i < 0 ? first.map((p) => [p.bx, p.by]) : (frames[i].alignment_points as AlignmentPoint[]).map((p) => [p.dx, p.dy]));
  const a = at(from);
  const b = at(to);
  const count = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < count; i += 1) sum += Math.hypot(b[i][0] - a[i][0], b[i][1] - a[i][1]);
  return sum / Math.max(1, count);
}

/** The frames a replay stops at: each one has visibly moved since the previous stop, and the last is included. */
function replayStops(frames: StepMetric[]): number[] {
  const stops = [-1];
  for (let i = 0; i < frames.length; i += 1) {
    if (i === 0 || i === frames.length - 1 || movement(frames, stops[stops.length - 1], i) >= VISIBLE_MOVE) stops.push(i);
  }
  return stops;
}

/** Red (poor) to green (aligned) for a cosine similarity. */
const cosineColour = (cos: number) => `hsl(${Math.round(Math.max(0, Math.min(1, cos)) * 140)} 80% 58%)`;

function save(url: string, name: string) {
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
}

/** Every refinement step in one table, so the whole movement can be studied elsewhere. */
function exportCsv(frames: StepMetric[]) {
  const quote = (v: string) => `"${v.replace(/"/g, '""')}"`;
  const rows = frames.flatMap((f) =>
    (f.alignment_points ?? []).map((p) => [f.step, quote(p.label), p.cos, p.tx, p.ty, p.bx, p.by, p.dx, p.dy].join(',')));
  const url = URL.createObjectURL(new Blob([['step,label,cosine,target_x,target_y,before_x,before_y,aligned_x,aligned_y', ...rows].join('\n')], { type: 'text/csv' }));
  save(url, 'alignment.csv');
  URL.revokeObjectURL(url);
}

/** The plot as it is on screen (zoom included), as a PNG at twice its drawing size. */
function exportPng(svg: SVGSVGElement, name: string) {
  const { width, height } = svg.viewBox.baseVal;
  const copy = svg.cloneNode(true) as SVGSVGElement;
  copy.setAttribute('width', String(width * 2));
  copy.setAttribute('height', String(height * 2));
  const image = new Image();
  image.onload = () => {
    const canvas = document.createElement('canvas');
    canvas.width = width * 2;
    canvas.height = height * 2;
    const context = canvas.getContext('2d');
    if (!context) return;
    context.fillStyle = '#020617';
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0);
    save(canvas.toDataURL('image/png'), name);
  };
  image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(copy))}`;
}

/** The scatter itself: wheel to zoom at the pointer, drag to pan, double click to reset. */
function Scatter({
  points, trails, width, height, before, showLabels, showLines, byCosine, query, active, onActive, glide,
}: {
  glide: number;
  points: AlignmentPoint[];
  width: number;
  /** per point, the donor positions it has been through (oldest first); null hides trails */
  trails: number[][][] | null;
  height: number;
  before: boolean;
  showLabels: boolean;
  showLines: boolean;
  byCosine: boolean;
  query: string;
  active: number | null;
  onActive: (index: number | null, pin?: boolean) => void;
}) {
  const [view, setView] = useState<View>(HOME);
  const { t } = useI18n();
  const svg = useRef<SVGSVGElement | null>(null);
  const drag = useRef<{ x: number; y: number; view: View } | null>(null);

  /** Pointer position in drawing units of the unzoomed plot. */
  const toPlot = (clientX: number, clientY: number) => {
    const matrix = svg.current?.getScreenCTM();
    if (!matrix) return { x: width / 2, y: height / 2 };
    const p = new DOMPoint(clientX, clientY).matrixTransform(matrix.inverse());
    return { x: p.x, y: p.y };
  };

  const zoomAt = (factor: number, at: { x: number; y: number }) =>
    setView((v) => {
      const zoom = Math.max(1, Math.min(MAX_ZOOM, v.zoom * factor));
      if (zoom === 1) return HOME;
      // keep the point under the cursor where it is
      return { zoom, x: at.x - ((at.x - v.x) * zoom) / v.zoom, y: at.y - ((at.y - v.y) * zoom) / v.zoom };
    });

  useEffect(() => {
    const element = svg.current;
    if (!element) return;
    // React registers wheel listeners as passive, which would scroll the page behind the plot
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      zoomAt(e.deltaY < 0 ? 1.25 : 0.8, toPlot(e.clientX, e.clientY));
    };
    element.addEventListener('wheel', wheel, { passive: false });
    return () => element.removeEventListener('wheel', wheel);
  });

  const down = (e: ReactPointerEvent) => {
    drag.current = { ...toPlot(e.clientX, e.clientY), view };
    (e.target as Element).setPointerCapture?.(e.pointerId);
  };
  const move = (e: ReactPointerEvent) => {
    const start = drag.current;
    if (!start || start.view.zoom === 1) return;
    const now = toPlot(e.clientX, e.clientY);
    setView({ zoom: start.view.zoom, x: start.view.x + now.x - start.x, y: start.view.y + now.y - start.y });
  };

  const px = (v: number) => view.x + (PAD + ((v + 1) / 2) * (width - PAD * 2)) * view.zoom;
  const py = (v: number) => view.y + (PAD + ((1 - v) / 2) * (height - PAD * 2)) * view.zoom;
  const gliding = useTween(points.flatMap((p) => donorAt(p, before)), glide);
  const needle = query.trim().toLowerCase();
  // with many points, names appear as you zoom in
  const labelEvery = Math.max(1, Math.ceil(points.length / (24 * view.zoom)));

  return (
    <div className="relative w-full h-full">
      <svg
        ref={svg}
        viewBox={`0 0 ${width} ${height}`}
        className={`lf-alignment w-full h-full touch-none ${view.zoom > 1 ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'}`}
        data-zoom={view.zoom.toFixed(2)}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={() => (drag.current = null)}
        onPointerLeave={() => (drag.current = null)}
        onDoubleClick={() => setView(HOME)}
      >
        <line x1={px(0)} y1={0} x2={px(0)} y2={height} stroke="#1e293b" strokeDasharray="3 3" />
        <line x1={0} y1={py(0)} x2={width} y2={py(0)} stroke="#1e293b" strokeDasharray="3 3" />
        {points.map((p, index) => {
          const tx = px(p.tx);
          const ty = py(p.ty);
          const cx = px(gliding[index * 2]);
          const cy = py(gliding[index * 2 + 1]);
          const matched = Math.hypot(gliding[index * 2] - p.tx, gliding[index * 2 + 1] - p.ty) < MATCH;
          const trail = trails?.[index];
          const on = active === index;
          const faded = needle !== '' && !p.label.toLowerCase().includes(needle);
          const colour = byCosine ? cosineColour(p.cos) : '#f59e0b';
          return (
            <g
              key={`${p.label}-${index}`}
              opacity={faded ? 0.15 : 1}
              onPointerEnter={() => onActive(index)}
              onPointerLeave={() => onActive(null)}
              onClick={() => onActive(index, true)}
            >
              {trail && (
                <polyline
                  points={[...trail.slice(0, -1).map(([x, y]) => `${px(x)},${py(y)}`), `${cx},${cy}`].join(' ')}
                  fill="none"
                  stroke={on ? '#ffffff' : colour}
                  strokeOpacity={on ? 0.9 : 0.35}
                  strokeWidth={on ? 1.5 : 0.8}
                />
              )}
              {matched && <circle cx={tx} cy={ty} r={7} fill="none" stroke="#34d399" strokeOpacity={0.8} strokeWidth={1} />}
              {showLines && <line x1={tx} y1={ty} x2={cx} y2={cy} stroke={on ? '#ffffff' : before ? '#f59e0b55' : '#22d3ee77'} strokeWidth={on ? 1.4 : 0.8} strokeDasharray="2 2" />}
              <circle cx={tx} cy={ty} r={on ? 5.5 : 3.8} fill="#22d3ee" fillOpacity={0.8} stroke="#083344" />
              <circle cx={cx} cy={cy} r={on ? 5 : 3.2} fill={colour} stroke="#ffffff" strokeWidth={on ? 1.4 : 0.6} />
              {showLabels && (on || index % labelEvery === 0) && (
                <text x={tx + 6} y={ty + 3} fill={on ? '#ffffff' : '#94a3b8'} fontSize={8.5} fontFamily="monospace">
                  {p.label.length > 28 && !on ? `${p.label.slice(0, 27)}…` : p.label}
                </text>
              )}
            </g>
          );
        })}
        <g className="lf-alignment-legend" pointerEvents="none" transform={`translate(8, ${height - 55})`}>
          <rect width={Math.min(width - 16, 330)} height={49} rx={5} fill="#020617" fillOpacity={0.9} stroke="#334155" />
          <circle cx={10} cy={12} r={3.5} fill="#f59e0b" />
          <text x={20} y={15} fill="#fbbf24" fontSize={10}>{t(byCosine ? 'align.donor_cosine' : 'align.donor')}</text>
          <circle cx={10} cy={27} r={3.5} fill="#22d3ee" />
          <text x={20} y={30} fill="#67e8f9" fontSize={10}>{t('align.target')}</text>
          <circle cx={10} cy={41} r={4} fill="none" stroke="#34d399" />
          <text x={20} y={44} fill="#6ee7b7" fontSize={10}>{t('align.matched')}</text>
        </g>
      </svg>
      <div className="absolute top-1 right-1 flex items-center gap-1 text-[9px] font-mono">
        {view.zoom > 1 && <span className="px-1 rounded bg-slate-900/90 text-slate-300">{view.zoom.toFixed(1)}×</span>}
        {[
          { title: 'Zoom in', icon: Plus, run: () => zoomAt(1.5, { x: width / 2, y: height / 2 }) },
          { title: 'Zoom out', icon: Minus, run: () => zoomAt(1 / 1.5, { x: width / 2, y: height / 2 }) },
          { title: 'Reset view', icon: RotateCcw, run: () => setView(HOME) },
        ].map(({ title, icon: Icon, run }) => (
          <button key={title} type="button" title={title} aria-label={title} onClick={run} className="p-1 rounded bg-slate-900/90 border border-slate-700 text-slate-300 hover:text-white cursor-pointer">
            <Icon className="w-3 h-3" />
          </button>
        ))}
      </div>
    </div>
  );
}

function Toggle({ on, onClick, title, children }: { on: boolean; onClick: () => void; title: string; children: React.ReactNode }) {
  return (
    <button
      type="button"
      title={title}
      onClick={onClick}
      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border cursor-pointer ${on ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200' : 'bg-slate-900 border-slate-800 text-slate-500 hover:text-slate-300'}`}
    >
      {children}
    </button>
  );
}

/** Donor and target embeddings on a shared plane, over the refinement steps. */
export function AlignmentPlot({ metrics, compact }: { metrics: StepMetric[]; compact: boolean }) {
  const frames = useMemo(() => metrics.filter((m) => m.alignment_points?.length), [metrics]);
  // -1 is the donor before any alignment; null follows the newest step
  const [frame, setFrame] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [showTrails, setShowTrails] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showLines, setShowLines] = useState(true);
  const [byCosine, setByCosine] = useState(false);
  const [query, setQuery] = useState('');
  const [hover, setHover] = useState<number | null>(null);
  const [pinned, setPinned] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);
  const intro = useRef<string | null>(null);

  useEffect(() => {
    if (!playing) return;
    const at = frame ?? frames.length - 1;
    const next = replayStops(frames).find((stop) => stop > at);
    // hold on "before" a moment, then give the first alignment time to be followed
    const wait = at < 0 ? 800 : at === 0 ? FIRST_GLIDE_MS + 200 : GLIDE_MS + 120;
    const timer = window.setTimeout(() => {
      if (next === undefined) {
        setPlaying(false);
        setFrame(null);
      } else setFrame(next);
    }, wait);
    return () => window.clearTimeout(timer);
  }, [playing, frame, frames]);

  // the first time a run delivers points, show them travelling from where the donor started
  const run = frames.length ? `${frames[0].step}:${frames[0].alignment_points?.[0]?.label}` : null;
  useEffect(() => {
    if (!run || intro.current === run) return;
    setFrame(-1);
    // remembered only once it has played: an effect that is cleaned up and run again must restart it
    const timer = window.setTimeout(() => { intro.current = run; setFrame(null); }, 450);
    return () => window.clearTimeout(timer);
  }, [run]);

  useEffect(() => {
    if (!expanded) return;
    const key = (e: KeyboardEvent) => e.key === 'Escape' && setExpanded(false);
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [expanded]);

  if (!frames.length) {
    return (
      <div className="h-full flex flex-col items-center justify-center text-center px-3 gap-1">
        <div className="text-[11px] text-slate-400 font-medium">Plato&apos;s Key Live Token Alignment</div>
        <div className="text-[10px] text-slate-500 leading-snug max-w-xs">
          Run a <strong className="text-slate-300">Plato&apos;s Key Calibrator</strong> workflow to watch Donor embeddings slide onto Target embeddings.
        </div>
      </div>
    );
  }

  const index = Math.min(frame ?? frames.length - 1, frames.length - 1);
  const before = index < 0;
  const current = frames[Math.max(0, index)];
  const points = current.alignment_points as AlignmentPoint[];
  const meanCos = points.reduce((sum, p) => sum + p.cos, 0) / points.length;
  const matched = points.filter((p) => gap(p, before) < MATCH).length;
  const history = [meanGap(frames[0].alignment_points as AlignmentPoint[], true), ...frames.map((f) => meanGap(f.alignment_points as AlignmentPoint[], false))];
  const worstGap = Math.max(...history, 1e-6);
  const trails = !showTrails || before
    ? null
    : points.map((p, i) => [
        [p.bx, p.by],
        ...frames.slice(0, index + 1).map((f) => {
          const q = f.alignment_points?.[i] ?? p;
          return [q.dx, q.dy];
        }),
      ]);
  const activeIndex = hover ?? pinned;
  const active = activeIndex !== null ? points[activeIndex] : undefined;
  const replay = () => {
    setFrame(-1);
    setPlaying(true);
  };

  const body = (large: boolean) => (
    <div className="lf-align-body w-full h-full flex flex-col min-h-0 gap-1">
      <div className="flex flex-wrap items-center gap-1 text-[9.5px] font-mono text-slate-400 shrink-0">
        <Toggle on={before} onClick={() => { setPlaying(false); setFrame(-1); }} title="Donor before alignment">Before</Toggle>
        <Toggle on={!before} onClick={() => { setPlaying(false); setFrame(null); }} title="Donor after alignment">Aligned</Toggle>
        <Toggle on={playing} onClick={() => (playing ? setPlaying(false) : replay())} title="Replay the points moving to their targets">
          {playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />} Replay
        </Toggle>
        <Toggle on={showTrails} onClick={() => setShowTrails((v) => !v)} title="Trails of the donor points">trails</Toggle>
        <Toggle on={showLabels} onClick={() => setShowLabels((v) => !v)} title="Labels"><Tag className="w-3 h-3" /></Toggle>
        <Toggle on={showLines} onClick={() => setShowLines((v) => !v)} title="Connectors"><Waypoints className="w-3 h-3" /></Toggle>
        <Toggle on={byCosine} onClick={() => setByCosine((v) => !v)} title="Colour donor points by cosine">cos</Toggle>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="find…"
          className="w-20 px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-200 outline-none focus:border-cyan-500/60"
        />
        <span className="ml-auto inline-flex items-center gap-2">
          <span className="text-cyan-300">● Target</span>
          <span className="text-amber-300">● Donor</span>
          <span className="text-emerald-300 font-semibold">cos {meanCos.toFixed(4)}</span>
          <span className="lf-matched text-emerald-300" title="Donor points sitting on their target in this view">matched {matched}/{points.length}</span>
          <button type="button" title="Download CSV (all steps)" onClick={() => exportCsv(frames)} className="p-0.5 hover:text-white cursor-pointer"><Download className="w-3 h-3" /></button>
          <button
            type="button"
            title="Download image (PNG)"
            onClick={(e) => {
              const svg = e.currentTarget.closest('.lf-align-body')?.querySelector<SVGSVGElement>('svg.lf-alignment');
              if (svg) exportPng(svg, `alignment_${before ? 'before' : `step${current.step}`}.png`);
            }}
            className="p-0.5 hover:text-white cursor-pointer"
          >
            <ImageDown className="w-3 h-3" />
          </button>
          {!large && (
            <button type="button" title="Expand" onClick={() => setExpanded(true)} className="p-0.5 hover:text-white cursor-pointer"><Maximize2 className="w-3 h-3" /></button>
          )}
        </span>
      </div>

      <div className="flex-1 min-h-0 flex gap-2">
        <div className="flex-1 min-w-0 bg-slate-950/80 rounded-lg border border-slate-800/70 overflow-hidden">
          <Scatter
            points={points}
            glide={playing && index === 0 ? FIRST_GLIDE_MS : GLIDE_MS}
            trails={trails}
            width={large ? 1100 : 420}
            height={large ? 640 : compact ? 130 : 260}
            before={before}
            showLabels={showLabels}
            showLines={showLines}
            byCosine={byCosine}
            query={query}
            active={activeIndex}
            onActive={(i, pin) => (pin ? setPinned((p) => (p === i ? null : i)) : setHover(i))}
          />
        </div>
        {large && (
          <div className="w-72 shrink-0 overflow-y-auto rounded-lg border border-slate-800/70 bg-slate-950/60 text-[10px] font-mono">
            <div className="sticky top-0 bg-slate-900 px-2 py-1 text-slate-400">Worst aligned first</div>
            {points
              .map((p, i) => ({ p, i }))
              .sort((a, b) => a.p.cos - b.p.cos)
              .map(({ p, i }) => (
                <button key={i} type="button" onClick={() => setPinned(i)} className={`w-full flex justify-between gap-2 px-2 py-1 text-left cursor-pointer ${activeIndex === i ? 'bg-cyan-500/20 text-white' : 'text-slate-300 hover:bg-slate-800/60'}`}>
                  <span className="truncate">{p.label}</span>
                  <span style={{ color: cosineColour(p.cos) }}>{p.cos.toFixed(3)}</span>
                </button>
              ))}
          </div>
        )}
      </div>

      <div className="flex items-center gap-2 text-[9.5px] font-mono text-slate-400 shrink-0">
        <span title="Mean distance between donor and target points">gap {history[index + 1].toFixed(3)}</span>
        <div className="flex-1 flex flex-col">
          <svg viewBox="0 0 100 14" preserveAspectRatio="none" className="w-full h-3.5">
            <polyline
              points={history.map((v, i) => `${(i / Math.max(1, history.length - 1)) * 100},${13 - (v / worstGap) * 12}`).join(' ')}
              fill="none"
              stroke="#34d399"
              strokeWidth="1.2"
              vectorEffect="non-scaling-stroke"
            />
            <line x1={((index + 1) / Math.max(1, history.length - 1)) * 100} x2={((index + 1) / Math.max(1, history.length - 1)) * 100} y1={0} y2={14} stroke="#e2e8f0" strokeWidth="1" vectorEffect="non-scaling-stroke" />
          </svg>
          <input
            type="range"
            aria-label="Alignment step"
            min={-1}
            max={frames.length - 1}
            value={index}
            onChange={(e) => {
              const value = Number(e.target.value);
              setPlaying(false);
              setFrame(value === frames.length - 1 ? null : value);
            }}
            className="w-full accent-cyan-400"
          />
        </div>
        <span className="lf-step-move">
          {before ? 'before' : `step ${current.step} · moved ${movement(frames, index - 1, index).toFixed(4)}`}
        </span>
      </div>

      <div className="px-2 py-0.5 rounded bg-slate-900/90 border border-slate-800 flex items-center justify-between gap-2 text-[9.5px] font-mono text-slate-400 shrink-0">
        {active ? (
          <span className={large ? 'break-words' : 'truncate'}>
            <strong className="text-white">&ldquo;{active.label}&rdquo;</strong> · cosine <strong className="text-emerald-300">{active.cos.toFixed(4)}</strong>
          </span>
        ) : (
          <span className="truncate">wheel to zoom · drag to pan · double click to reset · click a point to pin</span>
        )}
        <span className="shrink-0">{points.length} points</span>
      </div>
    </div>
  );

  return (
    <>
      {body(false)}
      {/* on the page body: a panel with blur or transforms would otherwise contain this fixed window */}
      {expanded && createPortal(
        <div onClick={() => setExpanded(false)} className="fixed inset-0 z-[60] bg-black/80 backdrop-blur-md flex items-center justify-center p-6">
          <div onClick={(e) => e.stopPropagation()} className="lf-alignment-expanded w-full max-w-7xl h-[85vh] flex flex-col gap-2 rounded-2xl bg-[#0e131f] border border-slate-700 p-3">
            <div className="flex items-center justify-between text-xs text-slate-200">
              <span>Plato&apos;s Key alignment · {before ? 'before' : `step ${current.step}`}</span>
              <button type="button" aria-label="Close" onClick={() => setExpanded(false)} className="p-1 rounded text-slate-400 hover:text-white cursor-pointer"><X className="w-4 h-4" /></button>
            </div>
            <div className="flex-1 min-h-0">{body(true)}</div>
          </div>
        </div>,
        document.body,
      )}
    </>
  );
}
