import { useId, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { useI18n } from '../i18n';

export interface SampleLossPoint {
  step: number;
  loss: number;
  shared: boolean;
}

const format = (value: number) => value.toPrecision(4);

export function SampleLossChart({ points, selectedStep, loading, runMean, highLoss }: {
  points: SampleLossPoint[];
  selectedStep: number;
  loading: boolean;
  runMean: number | null;
  highLoss: number | null;
}) {
  const { t } = useI18n();
  const id = useId();
  const [pinned, setPinned] = useState(selectedStep);
  const [hovered, setHovered] = useState<number | null>(null);
  const first = points[0];
  const last = points[points.length - 1];
  const matched = points.findIndex((point) => point.step === (hovered ?? pinned));
  const index = matched < 0 ? points.length - 1 : matched;
  const selected = points[index];
  const min = points.reduce((value, point) => Math.min(value, point.loss), Infinity);
  const max = points.reduce((value, point) => Math.max(value, point.loss), -Infinity);
  const axisMin = Math.min(min, runMean ?? min);
  const axisMax = Math.max(max, runMean ?? max);
  const x = (step: number) => first.step === last.step ? 200 : 10 + 380 * (step - first.step) / (last.step - first.step);
  const y = (loss: number) => axisMin === axisMax ? 42 : 75 - 65 * (loss - axisMin) / (axisMax - axisMin);
  const selectAt = (offset: number) => {
    setHovered(null);
    const next = points[Math.max(0, Math.min(points.length - 1, index + offset))];
    if (next) setPinned(next.step);
  };
  const nearest = (event: React.PointerEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const position = (event.clientX - rect.left) * 400 / Math.max(1, rect.width);
    return points.reduce((best, point) => Math.abs(x(point.step) - position) < Math.abs(x(best.step) - position) ? point : best);
  };
  const delta = selected && runMean != null && runMean > 0 ? Math.round((selected.loss / runMean - 1) * 100) : null;

  return (
    <section aria-labelledby={id} className="shrink-0 rounded-xl border border-slate-800 bg-slate-900/70 p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h3 id={id} className="text-xs font-semibold text-slate-200">{t('samples.loss_history')}</h3>
        <span className="text-[11px] text-slate-400">{t('samples.loss_occurrences').replace('{count}', String(points.length))}</span>
      </div>
      {selected && (
        <>
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-400">
            <span>{t('samples.loss_min')} <b className="text-slate-200">{format(min)}</b></span>
            <span>{t('samples.loss_max')} <b className="text-slate-200">{format(max)}</b></span>
            {runMean != null && <span className="flex items-center gap-1"><span className="w-3 border-t border-dashed border-sky-400" />{t('samples.loss_run_mean')} <b className="text-sky-300">{format(runMean)}</b></span>}
          </div>
          <div className="mt-2 grid grid-cols-[auto_minmax(0,1fr)] items-stretch gap-2">
            <div className="flex flex-col justify-between py-1 font-mono text-[10px] text-slate-400">
              <span>{format(axisMax)}</span><span>{format(axisMin)}</span>
            </div>
            <svg aria-label={t('samples.loss_history')} role="img" viewBox="0 0 400 85" preserveAspectRatio="none"
              className="h-[85px] w-full cursor-crosshair"
              onPointerMove={(event) => setHovered(nearest(event).step)}
              onPointerLeave={() => setHovered(null)}
              onPointerDown={(event) => setPinned(nearest(event).step)}>
              <path d="M0 10H400 M0 42.5H400 M0 75H400" stroke="#334155" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
              {runMean != null && (
                <line x1="0" x2="400" y1={y(runMean)} y2={y(runMean)} stroke="#38bdf8" strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
              )}
              <line x1={x(selected.step)} x2={x(selected.step)} y1="0" y2="85" stroke="#64748b" vectorEffect="non-scaling-stroke" />
              <polyline fill="none" stroke="#34d399" strokeWidth="1.5" vectorEffect="non-scaling-stroke"
                points={points.map((point) => `${x(point.step)},${y(point.loss)}`).join(' ')} />
              {points.map((point) => (
                <line key={point.step} x1={x(point.step)} x2={x(point.step)} y1={y(point.loss)} y2={y(point.loss) + 0.1}
                  stroke={point.step === selected.step ? '#a7f3d0' : '#34d399'} strokeWidth={point.step === selected.step ? 7 : 4}
                  strokeLinecap="round" vectorEffect="non-scaling-stroke">
                  <title>#{point.step} · Loss {point.loss.toPrecision(5)}</title>
                </line>
              ))}
            </svg>
          </div>
          <div className="ml-12 flex justify-between font-mono text-[10px] text-slate-400">
            <span>#{first.step}</span><span>#{last.step}</span>
          </div>
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-2">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px]">
              <span className="font-mono">#{selected.step} · Loss <strong className="text-emerald-300">{format(selected.loss)}</strong></span>
              {delta !== null && <span className="text-slate-400">{t('samples.loss_vs_mean', { delta: delta > 0 ? `+${delta}` : String(delta) })}</span>}
              {highLoss != null && selected.loss > highLoss && <span className="text-amber-300">{t('samples.loss_high')}</span>}
            </div>
            <div className="ml-auto flex items-center gap-1">
              <button type="button" aria-label={t('preview.prev')} disabled={index === 0} onClick={() => selectAt(-1)}
                className="rounded border border-slate-700 p-1 hover:bg-slate-800 disabled:opacity-40"><ChevronLeft className="h-4 w-4" /></button>
              <button type="button" aria-label={t('preview.next')} disabled={index === points.length - 1} onClick={() => selectAt(1)}
                className="rounded border border-slate-700 p-1 hover:bg-slate-800 disabled:opacity-40"><ChevronRight className="h-4 w-4" /></button>
            </div>
          </div>
        </>
      )}
      {!selected && <p className="mt-2 text-xs text-slate-400">{t(loading ? 'samples.loss_loading' : 'samples.loss_empty')}</p>}
      {points.some((point) => point.shared) && <p className="mt-1 text-[10px] text-slate-400">{t('samples.loss_batch')}</p>}
    </section>
  );
}
