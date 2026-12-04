import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { RotateCcw, Search, X } from 'lucide-react';
import { useI18n } from '../i18n';
import type { StepMetric, StepSampleMedia, StepSampleRef } from '../types/graph';
import { SampleThumb } from './SampleThumb';

interface IgnoredTargetsModalProps {
  runId: string;
  exclusions: Record<string, number>;
  metrics: StepMetric[];
  onRestore: (path: string, step: number) => Promise<void>;
  onClose: () => void;
}

type RecordedStep = Pick<StepMetric, 'step' | 'step_samples'>;
type RunDetail = { tab_id: string; metrics?: RecordedStep[] };

function gather(rows: RecordedStep[], wanted: Record<string, number>, found: Map<string, StepSampleRef>) {
  for (const row of rows) {
    for (const sample of row.step_samples ?? []) {
      if (Object.prototype.hasOwnProperty.call(wanted, sample.path) && wanted[sample.path] === row.step && !found.has(sample.path)) {
        found.set(sample.path, sample);
      }
    }
  }
}

function fallbackSample(path: string): StepSampleRef {
  const name = path.split(/[\\/]/).pop() || path;
  const extension = name.split('.').pop()?.toLowerCase() || '';
  const kind: StepSampleMedia['kind'] = ['mp4', 'mov', 'mkv', 'webm', 'avi'].includes(extension) ? 'video'
    : ['wav', 'flac', 'mp3', 'ogg', 'm4a'].includes(extension) ? 'audio'
      : ['png', 'jpeg', 'jpg', 'webp', 'bmp', 'gif', 'tif', 'tiff'].includes(extension) ? 'image' : 'other';
  return { path, name, kind };
}

export function IgnoredTargetsModal({ runId, exclusions, metrics, onRestore, onClose }: IgnoredTargetsModalProps) {
  const { t } = useI18n();
  const dialog = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState('');
  const [restoring, setRestoring] = useState<string | null>(null);
  const [saved, setSaved] = useState<{ runId: string; rows: Map<string, StepSampleRef> } | null>(null);

  useEffect(() => {
    dialog.current?.showModal();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const read = async <T,>(url: string): Promise<T | null> => {
      const response = await fetch(url, { signal: controller.signal });
      return response.ok ? response.json() : null;
    };
    void (async () => {
      const found = new Map<string, StepSampleRef>();
      if (!Object.keys(exclusions).length) {
        setSaved({ runId, rows: found });
        return;
      }
      const current = await read<RunDetail>(`/api/runs/${encodeURIComponent(runId)}`);
      gather(current?.metrics || [], exclusions, found);
      if (current && found.size < Object.keys(exclusions).length) {
        const history = await read<{ run_id: string; tab_id: string }[]>('/api/runs/history?limit=200');
        for (const run of history ?? []) {
          if (run.tab_id !== current.tab_id || run.run_id === runId) continue;
          const detail = await read<RunDetail>(`/api/runs/${encodeURIComponent(run.run_id)}`);
          gather(detail?.metrics || [], exclusions, found);
          if (found.size === Object.keys(exclusions).length) break;
        }
      }
      if (!controller.signal.aborted) setSaved({ runId, rows: found });
    })().catch(() => {
      if (!controller.signal.aborted) setSaved({ runId, rows: new Map() });
    });
    return () => controller.abort();
  }, [runId, exclusions]);

  const live = new Map<string, StepSampleRef>();
  gather(metrics, exclusions, live);
  const entries = Object.entries(exclusions).map(([path, step]) => ({
    path, step, sample: live.get(path) || (saved?.runId === runId ? saved.rows.get(path) : undefined),
  }));
  const shown = entries.filter(({ path }) => path.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()));

  return createPortal(
    <dialog ref={dialog} onClose={onClose} aria-label={t('samples.ignored_list')}
      className="m-auto w-[min(94vw,64rem)] max-w-none overflow-hidden rounded-2xl border border-slate-700 bg-[#0e131f] p-0 text-slate-100 shadow-2xl backdrop:bg-black/70"
      onKeyDown={(event) => event.stopPropagation()}
      onClick={(event) => { if (event.target === event.currentTarget) event.currentTarget.close(); }}>
      <div className="flex max-h-[86dvh] flex-col">
        <header className="shrink-0 border-b border-slate-800 px-3 py-3 sm:px-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold">{t('samples.ignored_list')} <span className="ml-1 text-slate-400">{entries.length}</span></h2>
            <button type="button" onClick={() => dialog.current?.close()} aria-label={t('common.close')}
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"><X className="h-4 w-4" /></button>
          </div>
          <p className="text-xs text-slate-400">{t('samples.ignored_modal_help')}</p>
        </header>
        {entries.length > 1 && (
          <label className="m-3 flex shrink-0 items-center gap-2 rounded-lg border border-slate-700 bg-slate-950 px-2.5 text-slate-400 sm:mx-5">
            <Search className="h-4 w-4 shrink-0" />
            <input type="search" value={query} onChange={(event) => setQuery(event.target.value)}
              placeholder={t('samples.search_placeholder')} aria-label={t('samples.search_placeholder')}
              className="w-full min-w-0 bg-transparent py-2 text-xs text-slate-100 outline-none" />
          </label>
        )}
        <div className="min-h-0 overflow-y-auto p-3 sm:p-5">
          {!shown.length && <p className="px-2 py-4 text-xs text-slate-400">{t(entries.length ? 'samples.no_match' : 'samples.ignored_empty')}</p>}
          <div className="grid gap-3 lg:grid-cols-2">
            {shown.map(({ path, step, sample }) => {
              const target = sample || fallbackSample(path);
              return (
                <article key={path} className="min-w-0 rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <h3 title={path} className="truncate text-xs font-semibold">{target.name}</h3>
                      <span className="font-mono text-[10px] text-slate-400">#{step}</span>
                    </div>
                    <button type="button" disabled={restoring === path}
                      onClick={async () => {
                        setRestoring(path);
                        try { await onRestore(path, step); } finally { setRestoring(null); }
                      }}
                      className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-xs text-amber-200 hover:bg-amber-500/20 disabled:opacity-40">
                      <RotateCcw className="h-3 w-3" />{t('telemetry.restore_target')}
                    </button>
                  </div>
                  <div className="grid grid-cols-[repeat(auto-fill,minmax(78px,1fr))] gap-2">
                    {[target, ...(target.references || [])].map((item, index) => (
                      <figure key={`${index}:${item.path}`} className="min-w-0 overflow-hidden rounded-lg border border-slate-800 bg-slate-900">
                        <div className="aspect-square"><SampleThumb sample={item} size={192} /></div>
                        <figcaption className="truncate px-1.5 py-1 text-[10px] text-slate-300" title={item.path}>
                          {index ? item.folder || t('node.preview_input', { number: index }) : t('layout.target')}
                        </figcaption>
                      </figure>
                    ))}
                  </div>
                  {!sample && <p className="mt-2 text-[10px] text-slate-500">{t(saved?.runId === runId ? 'samples.ignored_refs_unavailable' : 'samples.loss_loading')}</p>}
                </article>
              );
            })}
          </div>
        </div>
      </div>
    </dialog>,
    document.body,
  );
}
