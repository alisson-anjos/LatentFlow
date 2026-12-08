import { Download, ImageDown, Loader2, Maximize2, Minus, Orbit, Pause, Play, Plus, RotateCcw, Tag, Video, Waypoints, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { createPortal } from 'react-dom';
import { useTween } from '../hooks/useTween';
import { useI18n } from '../i18n';
import type { AlignmentPoint, StepMetric } from '../types/graph';

const MAX_ZOOM = 8;
const MIN_ZOOM = 0.5;
const GLIDE_MS = 700;
/** the replay gives the first alignment, where nearly all the movement is, more time */
const FIRST_GLIDE_MS = 2200;
/** mean movement (plot units, which span -1..1) worth a replay frame of its own */
const VISIBLE_MOVE = 0.004;
/** High-D Top-1 match (or cos >= 0.78 for older runs) vs strict 3D PCA overlap. */
const MATCH_3D = 0.09;
const isTop1Matched = (p: AlignmentPoint, before: boolean) =>
  !before && (typeof p.top1 === 'boolean' ? p.top1 : p.cos >= 0.78);
const is3DMatched = (p: AlignmentPoint, before: boolean) => gap(p, before) < MATCH_3D;

interface Camera3D {
  yaw: number;
  pitch: number;
  zoom: number;
}
const HOME_CAM: Camera3D = { yaw: 0.58, pitch: 0.36, zoom: 1.0 };

/** Graceful 3rd coordinate fallback for legacy 2D runs that lack tz/bz/dz. */
const tzOf = (p: AlignmentPoint) => (typeof p.tz === 'number' ? p.tz : Math.sin(p.tx * 2.1 + p.ty * 1.7) * 0.25);
const bzOf = (p: AlignmentPoint) => (typeof p.bz === 'number' ? p.bz : Math.cos(p.bx * 1.9 - p.by * 2.3) * 0.45);
const dzOf = (p: AlignmentPoint) => (typeof p.dz === 'number' ? p.dz : tzOf(p) + (1 - Math.max(0, Math.min(1, p.cos))) * 0.4);

const donorAt = (p: AlignmentPoint, before: boolean): [number, number, number] =>
  before ? [p.bx, p.by, bzOf(p)] : [p.dx, p.dy, dzOf(p)];

const gap = (p: AlignmentPoint, before: boolean) => {
  const [x, y, z] = donorAt(p, before);
  return Math.hypot(x - p.tx, y - p.ty, z - tzOf(p));
};

const meanGap = (points: AlignmentPoint[], before: boolean) =>
  points.reduce((sum, p) => sum + gap(p, before), 0) / Math.max(1, points.length);

/** Mean 3D distance the donor points travel from frame ``from`` to frame ``to``; -1 is before any alignment. */
function movement(frames: StepMetric[], from: number, to: number): number {
  const first = frames[0].alignment_points as AlignmentPoint[];
  const at = (i: number) =>
    i < 0
      ? first.map((p) => donorAt(p, true))
      : (frames[i].alignment_points as AlignmentPoint[]).map((p) => donorAt(p, false));
  const a = at(from);
  const b = at(to);
  const count = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < count; i += 1) {
    sum += Math.hypot(b[i][0] - a[i][0], b[i][1] - a[i][1], b[i][2] - a[i][2]);
  }
  return sum / Math.max(1, count);
}

/** The frames a replay stops at: each one has visibly moved since the previous stop, and the last is included. */
function replayStops(frames: StepMetric[]): number[] {
  const stops = [-1];
  for (let i = 0; i < frames.length; i += 1) {
    if (i === 0 || i === frames.length - 1 || movement(frames, stops[stops.length - 1], i) >= VISIBLE_MOVE) {
      stops.push(i);
    }
  }
  return stops;
}

/** Red (poor) to green (aligned) for a cosine similarity. */
const cosineColour = (cos: number) => `hsl(${Math.round(Math.max(0, Math.min(1, cos)) * 140)} 82% 58%)`;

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
    (f.alignment_points ?? []).map((p) =>
      [f.step, quote(p.label), p.cos, p.tx, p.ty, tzOf(p), p.bx, p.by, bzOf(p), p.dx, p.dy, dzOf(p)].join(','),
    ),
  );
  const header = 'step,label,cosine,target_x,target_y,target_z,before_x,before_y,before_z,aligned_x,aligned_y,aligned_z';
  const url = URL.createObjectURL(new Blob([[header, ...rows].join('\n')], { type: 'text/csv' }));
  save(url, 'alignment_3d.csv');
  URL.revokeObjectURL(url);
}

function project3D(
  x: number,
  y: number,
  z: number,
  cam: Camera3D,
  cx: number,
  cy: number,
  scale: number,
) {
  const cosY = Math.cos(cam.yaw);
  const sinY = Math.sin(cam.yaw);
  const cosP = Math.cos(cam.pitch);
  const sinP = Math.sin(cam.pitch);

  // Rotate around Y (yaw), then around X (pitch)
  const rx = x * cosY + z * sinY;
  const rz0 = -x * sinY + z * cosY;
  const ry = y * cosP - rz0 * sinP;
  const rz = y * sinP + rz0 * cosP;

  const dist = 3.35;
  const persp = dist / Math.max(0.45, dist - rz);
  return {
    sx: cx + rx * scale * cam.zoom * persp,
    sy: cy - ry * scale * cam.zoom * persp,
    depth: rz,
    persp,
  };
}

const CUBE_VERTS: [number, number, number][] = [
  [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
];
const CUBE_EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

/** Interactive 60fps 3D PCA Canvas: drag to orbit, wheel to zoom, double-click to reset, click to pin. */
function Scatter3D({
  points,
  trails,
  before,
  showLabels,
  showLines,
  byCosine,
  autoOrbit,
  query,
  active,
  onActive,
  glide,
  stepHud,
  cameraRef,
}: {
  glide: number;
  points: AlignmentPoint[];
  trails: number[][][] | null;
  before: boolean;
  showLabels: boolean;
  showLines: boolean;
  byCosine: boolean;
  autoOrbit: boolean;
  query: string;
  active: number | null;
  onActive: (index: number | null, pin?: boolean) => void;
  stepHud?: string;
  cameraRef?: React.MutableRefObject<Camera3D>;
}) {
  const { t } = useI18n();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [cam, setCam] = useState<Camera3D>(HOME_CAM);
  const camRef = useRef<Camera3D>(HOME_CAM);
  camRef.current = cam;
  if (cameraRef) cameraRef.current = cam;
  const [size, setSize] = useState({ w: 420, h: 220 });

  const dragRef = useRef<{ x: number; y: number; yaw: number; pitch: number; moved: boolean } | null>(null);
  const hoveringRef = useRef(false);
  const projectedHitsRef = useRef<{ idx: number; sx: number; sy: number; depth: number }[]>([]);

  const gliding = useTween(points.flatMap((p) => donorAt(p, before)), glide);
  const needle = query.trim().toLowerCase();

  // Observe container size for crisp HiDPI rendering
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 10 && rect.height > 10) {
        setSize({ w: Math.round(rect.width), h: Math.round(rect.height) });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Gentle auto-orbit when enabled and user is not dragging or hovering
  useEffect(() => {
    if (!autoOrbit) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (!dragRef.current && !hoveringRef.current) {
        setCam((c) => ({ ...c, yaw: c.yaw + dt * 0.24 }));
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [autoOrbit]);

  // Non-passive wheel zoom
  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      setCam((c) => ({ ...c, zoom: Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, c.zoom * factor)) }));
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);

  // Draw 3D scene
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = size.w;
    const h = size.h;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Deep space background with subtle radial glow
    const bg = ctx.createRadialGradient(w * 0.5, h * 0.48, 8, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
    bg.addColorStop(0, '#0b1528');
    bg.addColorStop(1, '#020617');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const cx = w * 0.5;
    const cy = h * 0.5;
    const scale = Math.min(w, h) * 0.34;
    const proj = (x: number, y: number, z: number) => project3D(x, y, z, cam, cx, cy, scale);

    // 1. Subtle 3D bounding cube wireframe [-1, 1]^3
    const pVerts = CUBE_VERTS.map(([x, y, z]) => proj(x, y, z));
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.34)';
    ctx.lineWidth = 0.85;
    ctx.beginPath();
    for (const [a, b] of CUBE_EDGES) {
      ctx.moveTo(pVerts[a].sx, pVerts[a].sy);
      ctx.lineTo(pVerts[b].sx, pVerts[b].sy);
    }
    ctx.stroke();

    // 2. Subtle principal axes (PC1, PC2, PC3)
    const origin = proj(0, 0, 0);
    const axes: { v: [number, number, number]; label: string; color: string }[] = [
      { v: [1.08, 0, 0], label: 'PC1', color: 'rgba(56, 189, 248, 0.42)' },
      { v: [0, 1.08, 0], label: 'PC2', color: 'rgba(167, 139, 250, 0.42)' },
      { v: [0, 0, 1.08], label: 'PC3', color: 'rgba(52, 211, 153, 0.42)' },
    ];
    ctx.font = '600 8.5px monospace';
    for (const ax of axes) {
      const end = proj(ax.v[0], ax.v[1], ax.v[2]);
      ctx.strokeStyle = ax.color;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(origin.sx, origin.sy);
      ctx.lineTo(end.sx, end.sy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = ax.color;
      ctx.fillText(ax.label, end.sx + 3, end.sy + 3);
    }

    // 3. Project all points and sort back-to-front (painter's algorithm)
    interface Item {
      idx: number;
      p: AlignmentPoint;
      t: ReturnType<typeof proj>;
      d: ReturnType<typeof proj>;
      sortDepth: number;
      matched: boolean;
      faded: boolean;
      on: boolean;
      colour: string;
    }

    const items: Item[] = [];
    const hits: { idx: number; sx: number; sy: number; depth: number }[] = [];

    for (let i = 0; i < points.length; i += 1) {
      const p = points[i];
      const gx = gliding[i * 3] ?? donorAt(p, before)[0];
      const gy = gliding[i * 3 + 1] ?? donorAt(p, before)[1];
      const gz = gliding[i * 3 + 2] ?? donorAt(p, before)[2];
      const tz = tzOf(p);
      const tP = proj(p.tx, p.ty, tz);
      const dP = proj(gx, gy, gz);
      const matched = isTop1Matched(p, before);
      const faded = needle !== '' && !p.label.toLowerCase().includes(needle);
      const on = active === i;
      const colour = byCosine ? cosineColour(p.cos) : '#f59e0b';
      items.push({
        idx: i,
        p,
        t: tP,
        d: dP,
        sortDepth: (tP.depth + dP.depth) * 0.5,
        matched,
        faded,
        on,
        colour,
      });
      hits.push({ idx: i, sx: dP.sx, sy: dP.sy, depth: dP.depth });
      hits.push({ idx: i, sx: tP.sx, sy: tP.sy, depth: tP.depth });
    }
    projectedHitsRef.current = hits;

    // Back-to-front draw order; active item drawn last on top
    items.sort((a, b) => (a.on !== b.on ? (a.on ? 1 : -1) : a.sortDepth - b.sortDepth));

    const labelEvery = Math.max(1, Math.ceil(points.length / (18 * cam.zoom)));

    for (const item of items) {
      const { idx, p, t: tP, d: dP, matched, faded, on, colour } = item;
      const depthAlpha = Math.max(0.28, Math.min(1, 0.68 + item.sortDepth * 0.28));
      ctx.globalAlpha = faded ? 0.14 : on ? 1 : depthAlpha;

      // 3D Trail
      const trail = trails?.[idx];
      if (trail && trail.length > 1) {
        ctx.strokeStyle = on ? '#ffffff' : colour;
        ctx.lineWidth = on ? 1.5 : 0.85;
        ctx.globalAlpha = faded ? 0.08 : on ? 0.9 : depthAlpha * 0.35;
        ctx.beginPath();
        for (let k = 0; k < trail.length - 1; k += 1) {
          const pt = proj(trail[k][0], trail[k][1], trail[k][2]);
          if (k === 0) ctx.moveTo(pt.sx, pt.sy);
          else ctx.lineTo(pt.sx, pt.sy);
        }
        ctx.lineTo(dP.sx, dP.sy);
        ctx.stroke();
        ctx.globalAlpha = faded ? 0.14 : on ? 1 : depthAlpha;
      }

      // Connector line + directional arrowhead (Donor -> Target)
      if (showLines) {
        const lineColor = on ? '#ffffff' : before ? 'rgba(245, 158, 11, 0.45)' : 'rgba(34, 211, 238, 0.55)';
        ctx.strokeStyle = lineColor;
        ctx.lineWidth = on ? 1.5 : 0.9;
        ctx.setLineDash([2.5, 2.5]);
        ctx.beginPath();
        ctx.moveTo(dP.sx, dP.sy);
        ctx.lineTo(tP.sx, tP.sy);
        ctx.stroke();
        ctx.setLineDash([]);

        // Draw crisp arrowhead pointing Donor -> Target when segment is long enough
        const vx = tP.sx - dP.sx;
        const vy = tP.sy - dP.sy;
        const segLen = Math.hypot(vx, vy);
        if (segLen > 12) {
          const ux = vx / segLen;
          const uy = vy / segLen;
          const tipX = tP.sx - ux * 5.2;
          const tipY = tP.sy - uy * 5.2;
          const headLen = on ? 6.5 : 4.6;
          const headW = on ? 3.2 : 2.3;
          ctx.fillStyle = lineColor;
          ctx.beginPath();
          ctx.moveTo(tipX, tipY);
          ctx.lineTo(tipX - ux * headLen - uy * headW, tipY - uy * headLen + ux * headW);
          ctx.lineTo(tipX - ux * headLen + uy * headW, tipY - uy * headLen - ux * headW);
          ctx.closePath();
          ctx.fill();
        }
      }

      // Match halo around target
      const rT = (on ? 5.6 : 3.6) * Math.max(0.65, Math.min(1.5, tP.persp));
      const rD = (on ? 5.0 : 3.1) * Math.max(0.65, Math.min(1.5, dP.persp));

      if (matched) {
        ctx.strokeStyle = 'rgba(52, 211, 153, 0.85)';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(tP.sx, tP.sy, rT + 3.2, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Draw Target sphere (cyan) & Donor sphere (amber/cosine) in their own depth order
      const drawSphere = (sx: number, sy: number, r: number, fill: string, stroke: string, strokeW: number) => {
        const grad = ctx.createRadialGradient(sx - r * 0.32, sy - r * 0.32, r * 0.1, sx, sy, r);
        grad.addColorStop(0, '#ffffff');
        grad.addColorStop(0.32, fill);
        grad.addColorStop(1, stroke);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = strokeW;
        ctx.stroke();
      };

      if (tP.depth <= dP.depth) {
        drawSphere(tP.sx, tP.sy, rT, '#22d3ee', '#083344', 0.7);
        drawSphere(dP.sx, dP.sy, rD, colour, '#ffffff', on ? 1.4 : 0.55);
      } else {
        drawSphere(dP.sx, dP.sy, rD, colour, '#ffffff', on ? 1.4 : 0.55);
        drawSphere(tP.sx, tP.sy, rT, '#22d3ee', '#083344', 0.7);
      }

      // Label
      if (showLabels && !faded && (on || idx % labelEvery === 0)) {
        ctx.globalAlpha = on ? 1 : Math.min(0.85, depthAlpha);
        ctx.font = on ? '700 10px monospace' : '500 8.5px monospace';
        const txt = p.label.length > 26 && !on ? `${p.label.slice(0, 25)}…` : p.label;
        if (on) {
          const tw = ctx.measureText(txt).width;
          ctx.fillStyle = 'rgba(2, 6, 23, 0.88)';
          ctx.fillRect(tP.sx + 6, tP.sy - 8, tw + 8, 14);
          ctx.strokeStyle = 'rgba(34, 211, 238, 0.6)';
          ctx.lineWidth = 0.8;
          ctx.strokeRect(tP.sx + 6, tP.sy - 8, tw + 8, 14);
        }
        ctx.fillStyle = on ? '#ffffff' : '#94a3b8';
        ctx.fillText(txt, tP.sx + 9, tP.sy + 2.5);
      }
    }

    // 4. Compact 3D legend box (bottom-left)
    ctx.globalAlpha = 1;
    const lx = 8;
    const ly = h - 54;
    const lw = Math.min(w - 16, 228);
    ctx.fillStyle = 'rgba(2, 6, 23, 0.84)';
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.85)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(lx, ly, lw, 46, 5);
    ctx.fill();
    ctx.stroke();

    ctx.font = '10px monospace';
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.arc(lx + 11, ly + 11, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#fbbf24';
    ctx.fillText(t(byCosine ? 'align.donor_cosine' : 'align.donor'), lx + 20, ly + 14.5);

    ctx.fillStyle = '#22d3ee';
    ctx.beginPath();
    ctx.arc(lx + 11, ly + 24, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#67e8f9';
    ctx.fillText(t('align.target'), lx + 20, ly + 27.5);

    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(lx + 11, ly + 37, 3.6, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#6ee7b7';
    ctx.fillText(t('align.matched'), lx + 20, ly + 40.5);

    // 5. Top-left step HUD (baked into canvas so PNG & WebM video exports show live step + cosine!)
    if (stepHud) {
      ctx.font = '600 10px monospace';
      const tw = ctx.measureText(stepHud).width;
      ctx.fillStyle = 'rgba(2, 6, 23, 0.82)';
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(8, 8, tw + 16, 20, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#e2e8f0';
      ctx.fillText(stepHud, 16, 21.5);
    }
  }, [points, gliding, trails, cam, size, before, showLabels, showLines, byCosine, needle, active, t, stepHud]);

  const hitTest = (clientX: number, clientY: number): number | null => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return null;
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    let bestIdx: number | null = null;
    let bestDist = 14;
    let bestDepth = -Infinity;
    for (const h of projectedHitsRef.current) {
      const dist = Math.hypot(h.sx - mx, h.sy - my);
      if (dist <= bestDist && (dist < bestDist - 2 || h.depth > bestDepth)) {
        bestDist = dist;
        bestDepth = h.depth;
        bestIdx = h.idx;
      }
    }
    return bestIdx;
  };

  const down = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    dragRef.current = { x: e.clientX, y: e.clientY, yaw: cam.yaw, pitch: cam.pitch, moved: false };
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };

  const move = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const start = dragRef.current;
    if (start) {
      const dx = e.clientX - start.x;
      const dy = e.clientY - start.y;
      if (Math.hypot(dx, dy) > 3) start.moved = true;
      setCam((c) => ({
        ...c,
        yaw: start.yaw + dx * 0.0085,
        pitch: Math.max(-1.42, Math.min(1.42, start.pitch + dy * 0.0085)),
      }));
      return;
    }
    onActive(hitTest(e.clientX, e.clientY));
  };

  const up = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const start = dragRef.current;
    dragRef.current = null;
    if (start && !start.moved) {
      const hit = hitTest(e.clientX, e.clientY);
      if (hit !== null) onActive(hit, true);
    }
  };

  return (
    <div ref={containerRef} className="relative w-full h-full">
      <canvas
        ref={canvasRef}
        className="lf-alignment w-full h-full block touch-none cursor-grab active:cursor-grabbing"
        data-zoom={cam.zoom.toFixed(2)}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        onPointerEnter={() => { hoveringRef.current = true; }}
        onPointerLeave={() => {
          hoveringRef.current = false;
          dragRef.current = null;
          onActive(null);
        }}
        onDoubleClick={() => setCam(HOME_CAM)}
      />
      <div className="absolute top-1 right-1 flex items-center gap-1 text-[9px] font-mono">
        <span className="px-1.5 py-0.5 rounded bg-cyan-950/80 border border-cyan-500/30 text-cyan-300">3D PCA</span>
        {Math.abs(cam.zoom - 1) > 0.05 && (
          <span className="px-1 rounded bg-slate-900/90 text-slate-300">{cam.zoom.toFixed(1)}×</span>
        )}
        {[
          { title: 'Zoom in', icon: Plus, run: () => setCam((c) => ({ ...c, zoom: Math.min(MAX_ZOOM, c.zoom * 1.25) })) },
          { title: 'Zoom out', icon: Minus, run: () => setCam((c) => ({ ...c, zoom: Math.max(MIN_ZOOM, c.zoom / 1.25) })) },
          { title: 'Reset 3D camera', icon: RotateCcw, run: () => setCam(HOME_CAM) },
        ].map(({ title, icon: Icon, run }) => (
          <button
            key={title}
            type="button"
            title={title}
            aria-label={title}
            onClick={run}
            className="p-1 rounded bg-slate-900/90 border border-slate-700 text-slate-300 hover:text-white cursor-pointer"
          >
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

/** Donor and target embeddings in a shared 3D PCA space, over the refinement steps. */
export function AlignmentPlot({ metrics, compact: _compact, runId }: { metrics: StepMetric[]; compact: boolean; runId?: string | null }) {
  const { t } = useI18n();
  const frames = useMemo(() => metrics.filter((m) => m.alignment_points?.length), [metrics]);
  // -1 is the donor before any alignment; null follows the newest step
  const [frame, setFrame] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [showTrails, setShowTrails] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showLines, setShowLines] = useState(true);
  const [byCosine, setByCosine] = useState(false);
  const [autoOrbit, setAutoOrbit] = useState(true);
  const [exportingVideo, setExportingVideo] = useState(false);
  const cameraRef = useRef<Camera3D>(HOME_CAM);
  const [query, setQuery] = useState('');
  const [hover, setHover] = useState<number | null>(null);
  const [pinned, setPinned] = useState<number | null>(null);
  const [expanded, setExpanded] = useState(false);
  const intro = useRef<string | null>(null);

  const exportHdMp4 = async () => {
    if (exportingVideo || !frames.length) return;
    setExportingVideo(true);
    try {
      const payload = {
        run_id: runId ?? null,
        by_cosine: byCosine,
        show_labels: showLabels,
        show_trails: showTrails,
        show_lines: showLines,
        auto_orbit: autoOrbit,
        query,
        camera_yaw: cameraRef.current.yaw,
        camera_pitch: cameraRef.current.pitch,
        camera_zoom: cameraRef.current.zoom,
        frames: frames.map((f) => ({ step: f.step, alignment_points: f.alignment_points })),
      };
      const resp = await fetch('/api/alignment/export-video', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) throw new Error(await resp.text());
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      save(url, `alignment_3d_${frames.length}steps_60fps.mp4`);
      URL.revokeObjectURL(url);
    } catch (err) {
      console.error('Failed to export HD alignment MP4:', err);
    } finally {
      setExportingVideo(false);
    }
  };

  useEffect(() => {
    if (!playing) return;
    const at = frame ?? frames.length - 1;
    const next = replayStops(frames).find((stop) => stop > at);
    // hold on "before" a moment, then give the first alignment time to be followed
    const wait = at < 0 ? 900 : at === 0 ? FIRST_GLIDE_MS + 250 : GLIDE_MS + 180;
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
        <div className="text-[11px] text-slate-400 font-medium">Plato&apos;s Key Live 3D Token Alignment</div>
        <div className="text-[10px] text-slate-500 leading-snug max-w-xs">
          Run a <strong className="text-slate-300">Plato&apos;s Key Calibrator</strong> workflow to orbit Donor embeddings gliding onto Target embeddings in 3D.
        </div>
      </div>
    );
  }

  const index = Math.min(frame ?? frames.length - 1, frames.length - 1);
  const before = index < 0;
  const current = frames[Math.max(0, index)];
  const points = current.alignment_points as AlignmentPoint[];
  const meanCos = points.reduce((sum, p) => sum + p.cos, 0) / points.length;
  const top1Matched = points.filter((p) => isTop1Matched(p, before)).length;
  const pca3dMatched = points.filter((p) => is3DMatched(p, before)).length;
  const history = [meanGap(frames[0].alignment_points as AlignmentPoint[], true), ...frames.map((f) => meanGap(f.alignment_points as AlignmentPoint[], false))];
  const worstGap = Math.max(...history, 1e-6);
  const trails = !showTrails || before
    ? null
    : points.map((p, i) => [
        donorAt(p, true),
        ...frames.slice(0, index + 1).map((f) => {
          const q = f.alignment_points?.[i] ?? p;
          return donorAt(q, false);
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
        <Toggle on={autoOrbit} onClick={() => setAutoOrbit((v) => !v)} title="Toggle 3D auto-orbit">
          <Orbit className="w-3 h-3" />
        </Toggle>
        <Toggle on={showTrails} onClick={() => setShowTrails((v) => !v)} title="3D trails of the donor points">trails</Toggle>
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
          <span
            className="lf-matched text-emerald-300"
            title={t('align.top1_hint')}
          >
            top1 {top1Matched}/{points.length}
          </span>
          <span
            className="text-sky-300/80"
            title={t('align.pca3d_hint')}
          >
            3D {pca3dMatched}/{points.length}
          </span>
          <button type="button" title="Download CSV (all steps)" onClick={() => exportCsv(frames)} className="p-0.5 hover:text-white cursor-pointer"><Download className="w-3 h-3" /></button>
          <button
            type="button"
            disabled={exportingVideo}
            title={exportingVideo ? 'Rendering HD 60fps MP4…' : 'Export HD 60fps 3D alignment video (MP4 H.264)'}
            onClick={() => void exportHdMp4()}
            className={`inline-flex items-center gap-1 px-1 py-0.5 rounded cursor-pointer ${exportingVideo ? 'bg-cyan-500/20 border border-cyan-400/60 text-cyan-200' : 'hover:text-white'}`}
          >
            {exportingVideo ? <Loader2 className="w-3 h-3 animate-spin" /> : <Video className="w-3 h-3" />}
            {exportingVideo && <span className="text-[8.5px] font-bold">MP4…</span>}
          </button>
          <button
            type="button"
            title="Download image (PNG)"
            onClick={(e) => {
              const canvas = e.currentTarget.closest('.lf-align-body')?.querySelector<HTMLCanvasElement>('canvas.lf-alignment');
              if (canvas) save(canvas.toDataURL('image/png'), `alignment_3d_${before ? 'before' : `step${current.step}`}.png`);
            }}
            className="p-0.5 hover:text-white cursor-pointer"
          >
            <ImageDown className="w-3 h-3" />
          </button>
          {!large && (
            <button type="button" title="Expand 3D view" onClick={() => setExpanded(true)} className="p-0.5 hover:text-white cursor-pointer"><Maximize2 className="w-3 h-3" /></button>
          )}
        </span>
      </div>

      <div className="flex-1 min-h-0 flex gap-2">
        <div className="flex-1 min-w-0 bg-slate-950/80 rounded-lg border border-slate-800/70 overflow-hidden">
          <Scatter3D
            points={points}
            glide={playing && index === 0 ? FIRST_GLIDE_MS : GLIDE_MS}
            trails={trails}
            before={before}
            showLabels={showLabels}
            showLines={showLines}
            byCosine={byCosine}
            autoOrbit={autoOrbit}
            query={query}
            active={activeIndex}
            onActive={(i, pin) => (pin ? setPinned((p) => (p === i ? null : i)) : setHover(i))}
            stepHud={before ? `BEFORE · gap ${history[0].toFixed(3)}` : `STEP ${current.step} · cos ${meanCos.toFixed(4)} · top1 ${top1Matched}/${points.length} · 3D ${pca3dMatched}/${points.length}`}
            cameraRef={cameraRef}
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
        <span title="Mean 3D distance between donor and target points">gap {history[index + 1].toFixed(3)}</span>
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
          <span className="truncate">drag to orbit 3D · wheel to zoom · double click to reset · click a point to pin</span>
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
              <span>Plato&apos;s Key 3D alignment · {before ? 'before' : `step ${current.step}`}</span>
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
