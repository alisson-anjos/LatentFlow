import { useCallback, useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { Loader2, Trash2, X } from 'lucide-react';
import { useI18n } from '../i18n';

interface CachedModel { id: string; type: string; bytes: number; files: string[]; file_count: number }
interface Overview { folder: string; free_bytes: number; total_bytes: number; cached_bytes: number; models: CachedModel[] }

const gb = (n: number) => `${(n / 1024 ** 3).toFixed(n < 1024 ** 3 ? 2 : 1)} GB`;

/** Downloaded models: how much space each takes, and removing the ones no longer needed. */
export function ModelCacheModal({ onClose }: { onClose: () => void }) {
  const { t } = useI18n();
  const [data, setData] = useState<Overview | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<string | null>(null);

  const load = useCallback(() => {
    fetch('/api/model-files/cache')
      .then(async (r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); setData((await r.json()) as Overview); })
      .catch((e: Error) => setNote(e.message));
  }, []);
  useEffect(load, [load]);

  const remove = async (model: CachedModel) => {
    setConfirm(null);
    const r = await fetch(`/api/model-files/cache?repo=${encodeURIComponent(model.id)}&repo_type=${model.type}`, { method: 'DELETE' });
    const body = await r.json();
    setNote(r.ok ? `${model.id}: ${gb(body.freed_bytes)} freed` : String(body.detail));
    load();
  };

  return createPortal(
    <div onClick={onClose} className="fixed inset-0 z-[70] bg-black/80 backdrop-blur-md flex items-center justify-center p-6">
      <div onClick={(e) => e.stopPropagation()} className="lf-model-cache w-full max-w-3xl max-h-[85vh] flex flex-col gap-2 rounded-2xl bg-[#0e131f] border border-slate-700 p-4 text-xs text-slate-200">
        <div className="flex items-center justify-between">
          <span className="text-sm font-semibold text-white">{t('cache.title')}</span>
          <button type="button" aria-label={t('common.close')} onClick={onClose} className="p-1 rounded text-slate-400 hover:text-white cursor-pointer"><X className="w-4 h-4" /></button>
        </div>
        {data ? (
          <>
            <div className="text-slate-400">{gb(data.cached_bytes)} in {data.models.length} repositories · {gb(data.free_bytes)} free of {gb(data.total_bytes)} · <span className="font-mono">{data.folder}</span></div>
            <div className="h-2 rounded-full bg-slate-800 overflow-hidden"><div className="h-full bg-indigo-500" style={{ width: `${Math.min(100, 100 * (1 - data.free_bytes / data.total_bytes))}%` }} /></div>
            {note && <div className="text-amber-200">{note}</div>}
            <div className="flex-1 min-h-0 overflow-y-auto space-y-1.5">
              {data.models.map((model) => (
                <div key={`${model.type}:${model.id}`} className="lf-cached rounded-xl border border-slate-800 bg-slate-950 px-3 py-2">
                  <div className="flex items-center gap-2">
                    <span className="font-mono truncate">{model.id}</span>
                    <span className="ml-auto tabular-nums text-cyan-300">{gb(model.bytes)}</span>
                    {confirm === model.id ? (
                      <>
                        <button type="button" onClick={() => void remove(model)} className="px-2 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-white cursor-pointer">{t('fm.delete')}</button>
                        <button type="button" onClick={() => setConfirm(null)} className="px-2 py-0.5 rounded border border-slate-700 cursor-pointer">{t('cache.keep')}</button>
                      </>
                    ) : (
                      <button type="button" aria-label={`${t('fm.delete')} ${model.id}`} onClick={() => setConfirm(model.id)} className="p-1 rounded text-slate-500 hover:text-rose-400 cursor-pointer"><Trash2 className="w-3.5 h-3.5" /></button>
                    )}
                  </div>
                  <details className="text-slate-500"><summary className="cursor-pointer">{model.file_count} {t('fm.files').toLowerCase()}</summary><div className="font-mono break-all">{model.files.join(', ')}</div></details>
                </div>
              ))}
              {!data.models.length && <div className="text-slate-500">{t('cache.empty')}</div>}
            </div>
            <div className="text-slate-500">{t('cache.redownload_note')}</div>
          </>
        ) : (
          <div className="flex items-center gap-1.5 text-slate-400">{note ?? <><Loader2 className="w-3.5 h-3.5 animate-spin" />{t('cache.measuring')}</>}</div>
        )}
      </div>
    </div>,
    document.body,
  );
}
