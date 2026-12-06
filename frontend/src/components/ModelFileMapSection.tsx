import { Download, FolderOpen, Search, Wand2, X } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useI18n } from '../i18n';
import { WorkspaceFilePickerModal } from './WorkspaceFilePickerModal';

/** One model file and the local file used in its place (workspace/local_files.json, see /api/model-locations/files). */
interface Entry {
  repo: string;
  key: string;
  path: string;
  exists: boolean;
}

interface Candidate {
  path: string;
  name: string;
  location: string;
  size_gb: number;
}

interface DownloadJob {
  status: 'running' | 'done' | 'error';
  sent: number;
  total: number;
  error: string | null;
}

interface Slot extends Entry {
  family: string;
  part: string;
  candidates: Candidate[];
  /** already in the Hugging Face cache */
  cached: boolean;
  download: DownloadJob | null;
}

interface Overview {
  file: string;
  error: string | null;
  scanned: boolean;
  locked: boolean;
  slots: Slot[];
  other: Entry[];
}

const URL = '/api/model-locations/files';

function parse(body: unknown): Overview | null {
  const data = body as Partial<Overview> | null;
  if (!data || !Array.isArray(data.slots)) return null;
  return {
    file: String(data.file || ''),
    error: typeof data.error === 'string' ? data.error : null,
    scanned: Boolean(data.scanned),
    locked: Boolean(data.locked),
    slots: data.slots,
    other: Array.isArray(data.other) ? data.other : [],
  };
}

/** The candidates of an earlier search are kept when the answer carries none. */
function merged(prev: Overview | null, next: Overview): Overview {
  if (next.scanned || !prev?.scanned) return next;
  const found = new Map(prev.slots.map((s) => [`${s.repo}\n${s.key}`, s.candidates]));
  return { ...next, scanned: true, slots: next.slots.map((s) => ({ ...s, candidates: found.get(`${s.repo}\n${s.key}`) || [] })) };
}

function detailOf(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  return typeof detail === 'string' ? detail : `HTTP ${status}`;
}

/** Settings, under the model locations: use files already on the server in place of the downloads. */
export function ModelFileMapSection() {
  const { t } = useI18n();
  const [data, setData] = useState<Overview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [picking, setPicking] = useState<Slot | null>(null);

  /** One request whose answer is the list. */
  const request = useCallback(async (url: string, init?: RequestInit): Promise<Record<string, unknown> | null> => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const r = await fetch(url, init);
      const body = await r.json().catch(() => null);
      const next = r.ok ? parse(body) : null;
      if (!next) throw new Error(detailOf(body, r.status));
      setData((prev) => merged(prev, next));
      return body as Record<string, unknown>;
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      return null;
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    void request(URL);
  }, [request]);

  // while a file downloads, the list is read again for its progress
  const downloading = Boolean(data?.slots.some((s) => s.download?.status === 'running'));
  useEffect(() => {
    if (!downloading) return;
    const timer = window.setInterval(async () => {
      try {
        const r = await fetch(URL);
        const next = r.ok ? parse(await r.json().catch(() => null)) : null;
        if (next) setData((prev) => merged(prev, next));
      } catch {
        /* the next tick tries again */
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [downloading]);

  const download = (slot: Slot) =>
    void request(`${URL}/download`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ repo: slot.repo, key: slot.key }),
    });

  const setEntry = (entry: Entry, path: string | null) =>
    void request(URL, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ repo: entry.repo, key: entry.key, path }),
    });

  const autoMap = async () => {
    const body = await request(`${URL}/auto`, { method: 'POST' });
    if (!body) return;
    const added = Array.isArray(body.added) ? body.added.length : 0;
    setNotice(added ? t('modelfiles.auto_done', { count: added }) : t('modelfiles.auto_none'));
  };

  const disabled = busy || Boolean(data?.locked) || Boolean(data?.error);
  const families = [...new Set((data?.slots || []).map((s) => s.family))];

  const badge = (entry: Entry & Partial<Pick<Slot, 'cached' | 'download'>>) =>
    !entry.path
      ? entry.download?.status === 'running'
        ? {
            text: entry.download.total > 0
              ? t('modelfiles.downloading', { percent: Math.floor((100 * entry.download.sent) / entry.download.total) })
              : t('modelfiles.downloading_start'),
            cls: 'bg-cyan-500/15 border-cyan-500/40 text-cyan-200',
          }
        : entry.cached
          ? { text: t('modelfiles.status_cached'), cls: 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300' }
          : { text: t('modelfiles.status_download'), cls: 'bg-slate-800 border-slate-700 text-slate-400' }
      : entry.exists
        ? { text: t('modelfiles.status_mapped'), cls: 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200' }
        : { text: t('modelfiles.status_missing'), cls: 'bg-rose-500/15 border-rose-500/40 text-rose-200' };

  const mapped = (entry: Entry) =>
    entry.path && (
      <div className="flex items-start gap-1.5">
        <span className={`flex-1 min-w-0 text-[10.5px] font-mono break-all ${entry.exists ? 'text-slate-300' : 'text-rose-300'}`}>{entry.path}</span>
        <button
          type="button"
          disabled={disabled}
          onClick={() => setEntry(entry, null)}
          className="p-0.5 rounded text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer shrink-0 disabled:opacity-50"
          title={t('modelfiles.forget')}
          aria-label={t('modelfiles.forget')}
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>
    );

  return (
    <div className="space-y-3 pt-4 border-t border-slate-800/80">
      <section className="space-y-2">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0 flex-1">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">{t('modelfiles.title')}</h3>
            <p className="text-[11px] text-slate-500">{t('modelfiles.desc')}</p>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              disabled={busy}
              onClick={() => void request(`${URL}?scan=true`)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-medium text-slate-200 cursor-pointer disabled:opacity-50"
              title={t('modelfiles.find_desc')}
            >
              <Search className={`w-3 h-3 ${busy ? 'animate-pulse' : ''}`} />
              <span>{t('modelfiles.find')}</span>
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={() => void autoMap()}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-[11px] font-semibold text-white cursor-pointer disabled:opacity-40"
              title={t('modelfiles.auto_desc')}
            >
              <Wand2 className="w-3 h-3" />
              <span>{t('modelfiles.auto')}</span>
            </button>
          </div>
        </div>
        {data?.file && <div className="text-[10.5px] font-mono text-slate-500 break-all">{data.file}</div>}
        {data?.error && <div className="px-3 py-2 rounded-xl bg-rose-500/12 border border-rose-500/35 text-[11px] text-rose-200 break-words">{data.error}</div>}
        {error && <div className="px-3 py-2 rounded-xl bg-rose-500/12 border border-rose-500/35 text-[11px] text-rose-200 break-words">{error}</div>}
        {notice && <div className="px-3 py-2 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-[11px] text-emerald-200">{notice}</div>}
        {data?.scanned && !data.slots.some((s) => s.candidates.length) && (
          <div className="text-[11px] text-slate-500">{t('modelfiles.find_none')}</div>
        )}
      </section>

      {data === null && !error && <div className="py-4 text-center text-xs text-slate-400">{t('modelfiles.loading')}</div>}

      {families.map((family) => (
        <section key={family} className="space-y-1.5">
          <div className="text-[11px] font-semibold text-slate-200">{family}</div>
          {data!.slots
            .filter((s) => s.family === family)
            .map((slot) => {
              const status = badge(slot);
              const others = slot.candidates.filter((c) => c.path !== slot.path);
              return (
                <div key={`${slot.repo}\n${slot.key}`} className="p-2.5 rounded-xl bg-slate-900/75 border border-slate-800 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-semibold text-slate-100">{slot.part}</span>
                    <span className={`px-1.5 py-0.5 rounded border text-[9.5px] font-medium ${status.cls}`}>{status.text}</span>
                    <div className="ml-auto flex items-center gap-1.5">
                      {others.length > 0 && (
                        <select
                          value=""
                          disabled={disabled}
                          aria-label={t('modelfiles.matches', { count: others.length })}
                          onChange={(e) => e.target.value && setEntry(slot, e.target.value)}
                          className="max-w-[220px] px-1.5 py-0.5 rounded-lg bg-slate-950 border border-cyan-500/40 text-[11px] text-cyan-200 focus:outline-none disabled:opacity-60"
                        >
                          <option value="">{t('modelfiles.matches', { count: others.length })}</option>
                          {others.map((c) => (
                            <option key={c.path} value={c.path} title={c.path}>
                              {c.name} · {c.size_gb} GB{c.location ? ` · ${c.location}` : ''}
                            </option>
                          ))}
                        </select>
                      )}
                      {!slot.path && !slot.cached && slot.download?.status !== 'running' && (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => download(slot)}
                          title={t('modelfiles.download_desc')}
                          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-indigo-600/30 hover:bg-indigo-600/45 border border-indigo-400/50 text-[11px] font-semibold text-indigo-200 cursor-pointer disabled:opacity-50"
                        >
                          <Download className="w-3 h-3" />
                          <span>{t('modelfiles.download')}</span>
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={disabled}
                        onClick={() => setPicking(slot)}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] text-slate-200 cursor-pointer disabled:opacity-50"
                      >
                        <FolderOpen className="w-3 h-3" />
                        <span>{t('modelfiles.choose')}</span>
                      </button>
                    </div>
                  </div>
                  <div className="text-[10px] font-mono text-slate-500 break-all">
                    {slot.repo}
                    {slot.key ? ` · ${slot.key}` : ''}
                  </div>
                  {mapped(slot)}
                  {!slot.path && slot.download?.status === 'error' && (
                    <div className="text-[10.5px] text-rose-300 break-words">{slot.download.error}</div>
                  )}
                </div>
              );
            })}
        </section>
      ))}

      {data && data.other.length > 0 && (
        <section className="space-y-1.5">
          <div className="text-[11px] font-semibold text-slate-200">{t('modelfiles.other')}</div>
          {data.other.map((entry) => {
            const status = badge(entry);
            return (
              <div key={`${entry.repo}\n${entry.key}`} className="p-2.5 rounded-xl bg-slate-900/75 border border-slate-800 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[10.5px] font-mono text-slate-300 break-all">
                    {entry.repo}
                    {entry.key ? ` · ${entry.key}` : ''}
                  </span>
                  <span className={`px-1.5 py-0.5 rounded border text-[9.5px] font-medium ${status.cls}`}>{status.text}</span>
                </div>
                {mapped(entry)}
              </div>
            );
          })}
        </section>
      )}

      {picking && (
        <WorkspaceFilePickerModal
          open={true}
          title={`${picking.family} · ${picking.part}`}
          mode="file"
          initialPath={picking.path || picking.candidates[0]?.path || 'models'}
          acceptExts={['.safetensors']}
          onSelect={(path) => {
            setEntry(picking, path);
            setPicking(null);
          }}
          onClose={() => setPicking(null)}
        />
      )}
    </div>
  );
}
