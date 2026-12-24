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
  const customFormula = String(
    params.custom_pdf_formula || 'exp(-((t - 0.30)**2) / 0.03) + 0.7 * exp(-((t - 0.80)**2) / 0.025)'
  );

  const w = 260;
  const h = compact ? 58 : 108;

  const { linePath, areaPath, meanT } = useMemo(() => {
    const n = 96;
    const pts: { t: number; y: number }[] = [];
    let maxY = 1e-6;
    let sumW = 0;
    let sumTW = 0;
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      const inRange = t >= minT && t <= maxT;
      const y = inRange ? evalDensity(t, dist, mu, sigma, shift, alpha, beta, customFormula) : 0;
      pts.push({ t, y });
      if (y > maxY) maxY = y;
      sumW += y;
      sumTW += t * y;
    }
    const coords = pts.map((p) => {
      const x = p.t * w;
      const py = h - 6 - (p.y / maxY) * (h - 14);
      return `${x.toFixed(1)},${py.toFixed(1)}`;
    });
    const line = coords.join(' ');
    const area = `0,${h - 6} ${line} ${w},${h - 6}`;
    return {
      linePath: line,
      areaPath: area,
      meanT: sumW > 0 ? sumTW / sumW : 0.5,
    };
  }, [dist, mu, sigma, shift, minT, maxT, alpha, beta, customFormula, h]);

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
        {/* Area + Curve */}
        <polygon points={areaPath} fill="url(#noisePdfGrad)" />
        <polyline
          fill="none"
          stroke="#22d3ee"
          strokeWidth="2"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={linePath}
        />
      </svg>
      <div className="flex items-center justify-between text-[8.5px] font-mono text-slate-400">
        <span className="text-orange-300/90">{t('noise.high')}</span>
        <span className="text-emerald-300/90">{t('noise.low')}</span>
      </div>
    </div>
  );
}
