import { useMemo } from 'react';
import { useI18n } from '../i18n';

interface NoiseDistributionPlotProps {
  params: Record<string, unknown>;
  compact?: boolean;
}

function evalCustomFormula(expr: string, t: number): number {
  try {
    const clean = expr
      .replace(/\*\*/g, '^')
      .replace(/[^0-9a-zA-Z_+\-*/().^, \t]/g, '');
    // Replace ^ with ** for JS Function, allow only safe Math helpers + t
    const jsExpr = clean
      .replace(/\^/g, '**')
      .replace(/\b(exp|sin|cos|abs|sqrt|log|pow|min|max)\b/g, 'Math.$1')
      .replace(/\bpi\b/gi, 'Math.PI');
    const fn = new Function('t', `"use strict"; return Number(${jsExpr});`);
    const v = fn(t);
    return Number.isFinite(v) && v > 0 ? v : 0;
  } catch {
    return 0;
  }
}

export function evalDensity(
  t: number,
  dist: string,
  mu: number,
  sigma: number,
  shift: number,
  alpha: number,
  beta: number,
  customFormula: string
): number {
  const tc = Math.min(0.995, Math.max(0.005, t));
  if (dist === 'custom_formula') {
    return evalCustomFormula(customFormula, tc);
  }
  // The shift acts on the noise level 1 - t, as in engine/noise_schedule.py: t = u / (shift - (shift - 1) * u).
  // Its inverse gives the base density: above 1 the curve moves to the noisy end (t = 0).
  const denom = Math.max(1e-5, 1 + (shift - 1) * tc);
  const u = Math.min(0.995, Math.max(0.005, (shift * tc) / denom));
  const jacobian = shift / (denom * denom);

  let base = 1.0;
  if (dist === 'uniform') {
    base = 1.0;
  } else if (dist === 'low_noise_focus') {
    const z = Math.log(u / (1 - u));
    base = Math.exp(-0.5 * Math.pow((z - 1.1) / 0.7, 2)) / (u * (1 - u) * 0.7);
  } else if (dist === 'clean_end_likeness') {
    const z = Math.log(u / (1 - u));
    base = Math.exp(-0.5 * Math.pow((z - 0.85) / 0.75, 2)) / (u * (1 - u) * 0.75);
  } else if (dist === 'high_noise_focus') {
    const z = Math.log(u / (1 - u));
    base = Math.exp(-0.5 * Math.pow((z + 1.1) / 0.7, 2)) / (u * (1 - u) * 0.7);
  } else if (dist === 'beta') {
    base = Math.pow(u, Math.max(0.1, alpha) - 1) * Math.pow(1 - u, Math.max(0.1, beta) - 1);
  } else {
    const z = Math.log(u / (1 - u));
    const s = Math.max(0.08, sigma);
    base = Math.exp(-0.5 * Math.pow((z - mu) / s, 2)) / (u * (1 - u) * s);
  }
  return Math.max(0, base * jacobian);
}

export function parseSigmaValues(raw: unknown): number[] {
  const text = String(raw ?? '1.0, 0.75, 0.50, 0.25');
  const seen = new Set<number>();
  const vals: number[] = [];
  for (const tok of text.split(/[,;\s]+/)) {
    if (!tok) continue;
    const v = Number(tok);
    if (!Number.isFinite(v) || v <= 0 || v > 1) continue;
    const key = Math.round(v * 1_000_000);
    if (!seen.has(key)) {
      seen.add(key);
      vals.push(v);
    }
  }
  return vals.length > 0 ? vals.sort((a, b) => b - a) : [1.0, 0.75, 0.5, 0.25];
}

export function shiftSigma(s: number, shift: number): number {
  if (Math.abs(shift - 1) <= 1e-4) return s;
  return (shift * s) / Math.max(1e-6, 1 + (shift - 1) * s);
}

export function NoiseDistributionPlot({ params, compact = false }: NoiseDistributionPlotProps) {
  const { t } = useI18n();
  const dist = String(params.distribution || 'logit_normal');
  const mu = Number(params.logit_mean ?? 0);
  const sigma = Number(params.logit_std ?? 1);
  const shift = Number(params.flow_shift ?? 1);
  const minT = Math.min(0.95, Math.max(0, Number(params.min_t ?? 0)));
  const maxT = Math.max(minT + 0.02, Math.min(1, Number(params.max_t ?? 1)));
  const alpha = Number(params.beta_alpha ?? 2);
  const beta = Number(params.beta_beta ?? 2);
  const sigmaValuesRaw = params.sigma_values;
  const gridRatio = Math.min(1, Math.max(0, Number(params.sigma_grid_ratio ?? 1)));
  const customFormula = String(
    params.custom_pdf_formula || 'exp(-((t - 0.30)**2) / 0.03) + 0.7 * exp(-((t - 0.80)**2) / 0.025)'
  );

  const w = 260;
  const h = compact ? 58 : 108;
  const isGrid = dist === 'sigma_grid';

  const { linePath, areaPath, meanT, effectiveSigmas } = useMemo(() => {
    const n = 96;
    const pts: { t: number; y: number }[] = [];
    let maxY = 1e-6;
    let sumW = 0;
    let sumTW = 0;
    const bgDist = isGrid ? 'logit_normal' : dist;
    for (let i = 0; i <= n; i++) {
      const tv = i / n;
      const inRange = tv >= minT && tv <= maxT;
      const y = inRange ? evalDensity(tv, bgDist, mu, sigma, shift, alpha, beta, customFormula) : 0;
      pts.push({ t: tv, y });
      if (y > maxY) maxY = y;
      sumW += y;
      sumTW += tv * y;
    }
    const bgScale = isGrid ? Math.max(0.15, 1 - gridRatio) : 1;
    const coords = pts.map((p) => {
      const x = p.t * w;
      const py = h - 6 - (p.y / maxY) * (h - 14) * bgScale;
      return `${x.toFixed(1)},${py.toFixed(1)}`;
    });
    const line = coords.join(' ');
    const area = `0,${h - 6} ${line} ${w},${h - 6}`;
    const contMean = sumW > 0 ? sumTW / sumW : 0.5;
    const sigs = isGrid ? parseSigmaValues(sigmaValuesRaw).map((s) => shiftSigma(s, shift)) : [];
    const gridMean =
      sigs.length > 0
        ? sigs.reduce((acc, s) => acc + Math.min(maxT, Math.max(minT, 1 - s)), 0) / sigs.length
        : contMean;
    const effMean = isGrid ? gridRatio * gridMean + (1 - gridRatio) * contMean : contMean;
    return {
      linePath: line,
      areaPath: area,
      meanT: effMean,
      effectiveSigmas: sigs,
    };
  }, [dist, isGrid, mu, sigma, shift, minT, maxT, alpha, beta, sigmaValuesRaw, gridRatio, customFormula, h]);

  return (
    <div className="rounded-xl bg-slate-950/90 border border-cyan-500/30 p-2 space-y-1">
      {!compact && (
        <div className="flex items-center justify-between text-[10px] font-mono">
          <span className="text-cyan-300 font-semibold">p(t) · {dist.replace(/_/g, ' ')}</span>
          <span className="text-slate-400">
            E[t]={meanT.toFixed(2)} · [{minT.toFixed(2)}, {maxT.toFixed(2)}]
          </span>
        </div>
      )}
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full" style={{ height: compact ? 54 : 104 }}>
        <defs>
          <linearGradient id="noisePdfGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#f97316" stopOpacity="0.42" />
            <stop offset="50%" stopColor="#22d3ee" stopOpacity="0.38" />
            <stop offset="100%" stopColor="#34d399" stopOpacity="0.42" />
          </linearGradient>
        </defs>
        {/* Active range highlight */}
        <rect
          x={minT * w}
          y={0}
          width={(maxT - minT) * w}
          height={h - 6}
          fill="rgba(34, 211, 238, 0.06)"
        />
        {/* Midpoint guide */}
        <line x1={w * 0.5} x2={w * 0.5} y1={0} y2={h - 6} stroke="#1e293b" strokeDasharray="3 3" strokeWidth="1" />
        {/* Mean t vertical line */}
        <line x1={meanT * w} x2={meanT * w} y1={2} y2={h - 6} stroke="#38bdf8" strokeDasharray="2 2" strokeWidth="1.2" />
        {/* Area + Curve (softened background when sigma_grid is blended with continuous) */}
        {(!isGrid || gridRatio < 1) && (
          <>
            <polygon points={areaPath} fill="url(#noisePdfGrad)" fillOpacity={isGrid ? 0.35 : 1} />
            <polyline
              fill="none"
              stroke="#22d3ee"
              strokeOpacity={isGrid ? 0.45 : 1}
              strokeWidth={isGrid ? 1.4 : 2}
              strokeLinejoin="round"
              strokeLinecap="round"
              points={linePath}
            />
          </>
        )}
        {/* Discrete shifted sigma stems */}
        {isGrid &&
          effectiveSigmas.map((s, idx) => {
            const x = Math.min(w - 2, Math.max(2, Math.min(maxT, Math.max(minT, 1 - s)) * w));
            const topY = 10;
            const color = s >= 0.7 ? '#f59e0b' : '#22d3ee';
            return (
              <g key={`${s}-${idx}`}>
                <line x1={x} x2={x} y1={topY} y2={h - 6} stroke={color} strokeWidth="2" strokeLinecap="round" />
                <circle cx={x} cy={topY} r={compact ? 2.5 : 3.4} fill={color} />
              </g>
            );
          })}
      </svg>
      {!compact && isGrid && effectiveSigmas.length > 0 && (
        <div className="text-[9px] font-mono text-amber-200/90 truncate" title={effectiveSigmas.map((s) => s.toFixed(4)).join(', ')}>
          σ ({effectiveSigmas.length}): {effectiveSigmas.map((s) => s.toFixed(2)).join(', ')}
        </div>
      )}
      <div className="flex items-center justify-between text-[8.5px] font-mono text-slate-400">
        <span className="text-orange-300/90">{t('noise.high')}</span>
        <span className="text-emerald-300/90">{t('noise.low')}</span>
      </div>
    </div>
  );
}
