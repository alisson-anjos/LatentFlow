import { useEffect, useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import { Search, X } from 'lucide-react';
import { SampleThumb } from './SampleThumb';
import { useI18n } from '../i18n';
import type { StepSampleRef } from '../types/graph';

const PAGE = 60;

/** Every file one training step consumed, as a searchable paged grid. */
export function StepSamplesModal({ step, samples, onOpen, onClose, onReferences }: {
  step: number;
  samples: StepSampleRef[];
  onOpen: (sample: StepSampleRef) => void;
  onClose: () => void;
  onReferences: (sample: StepSampleRef) => void;
}) {
  const { t } = useI18n();
  const [query, setQuery] = useState('');
  const [page, setPage] = useState(0);
  const found = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return needle ? samples.filter((s) => `${s.name} ${s.caption ?? ''}`.toLowerCase().includes(needle)) : samples;
  }, [samples, query]);
  const pages = Math.max(1, Math.ceil(found.length / PAGE));
  const current = Math.min(page, pages - 1);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  return createPortal(
    <div onClick={onClose} className="fixed inset-0 z-[55] bg-black/80 backdrop-blur-md flex items-center justify-center p-6">
      <div onClick={(e) => e.stopPropagation()} className="lf-samples-modal w-full max-w-6xl h-[82vh] flex flex-col gap-2 rounded-2xl bg-[#0e131f] border border-slate-700 p-3 text-xs text-slate-200">
        <div className="flex items-center gap-3">
          <span className="font-semibold">Step {step}: {samples.length} files</span>
          <label className="flex items-center gap-1 flex-1 max-w-sm rounded border border-slate-700 bg-slate-950 px-2">
            <Search className="w-3.5 h-3.5 text-slate-500" />
            <input value={query} onChange={(e) => { setQuery(e.target.value); setPage(0); }} placeholder={t('samples.search_placeholder')} className="w-full bg-transparent py-1 outline-none" />
          </label>
          <div className="ml-auto flex items-center gap-2">
            <button type="button" disabled={current === 0} onClick={() => setPage(current - 1)} className="px-2 py-1 rounded border border-slate-700 disabled:opacity-40 cursor-pointer">‹</button>
            <span className="tabular-nums">{current + 1} / {pages}</span>
            <button type="button" disabled={current >= pages - 1} onClick={() => setPage(current + 1)} className="px-2 py-1 rounded border border-slate-700 disabled:opacity-40 cursor-pointer">›</button>
            <button type="button" aria-label={t('common.close')} onClick={onClose} className="p-1 rounded text-slate-400 hover:text-white cursor-pointer"><X className="w-4 h-4" /></button>
          </div>
        </div>
        <div className="flex-1 min-h-0 overflow-y-auto grid grid-cols-[repeat(auto-fill,minmax(120px,1fr))] content-start gap-2">
          {found.slice(current * PAGE, (current + 1) * PAGE).map((sample) => (
            <div key={sample.path} className="min-w-0 overflow-hidden rounded-lg border border-slate-800">
              <button type="button" onClick={() => onOpen(sample)} title={sample.caption || sample.name}
                className="block w-full text-left hover:bg-indigo-500/15 cursor-pointer">
                <span className="block aspect-square"><SampleThumb sample={sample} size={256} /></span>
                <span className="block px-1.5 py-1 truncate text-[10px] text-slate-300">{sample.name}</span>
              </button>
              {!!sample.references?.length && (
                <button type="button" className="px-1 text-[10px] text-sky-300 underline underline-offset-2"
                  onClick={() => onReferences(sample)}>{t('samples.view_references')}</button>
              )}
            </div>
          ))}
          {!found.length && <span className="text-slate-500">{t('samples.no_match')}</span>}
        </div>
      </div>
    </div>,
    document.body,
  );
}
