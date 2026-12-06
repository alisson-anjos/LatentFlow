import { AlertTriangle, Check, FolderOpen, Lock, Plus, RefreshCw, Search, Trash2 } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useI18n } from '../i18n';

/** A folder outside the workspace that already holds models; read-only (see /api/model-locations). */
interface ModelLocation {
  id: string;
  name: string;
  path: string;
  kind: string;
  enabled: boolean;
  source: 'env' | 'user';
  locked: boolean;
  exists: boolean;
  error: string | null;
}

interface Preset {
  id: string;
  kind: string;
  name: string;
  path: string;
  ok: boolean;
  reason: string | null;
  added: boolean;
}

type Editable = Pick<ModelLocation, 'name' | 'path' | 'kind' | 'enabled'>;

const DEFAULT_KINDS = ['comfyui', 'a1111', 'swarmui', 'huggingface_cache', 'folder'];

function errorText(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === 'string') return detail;
  if (detail && typeof detail === 'object') {
    const errors = (detail as { errors?: Array<{ path: string; reason: string }> }).errors;
    if (Array.isArray(errors) && errors.length) return errors.map((e) => (e.path ? `${e.path}: ${e.reason}` : e.reason)).join(' · ');
    const message = (detail as { message?: unknown }).message;
    if (typeof message === 'string') return message;
  }
  return `HTTP ${status}`;
}

/** Settings tab: the model locations the file browser, picker and model inspector can read. */
export function ModelLocationsSection() {
  const { t } = useI18n();
  const [locations, setLocations] = useState<ModelLocation[] | null>(null);
  const [locked, setLocked] = useState(false);
  const [kinds, setKinds] = useState<string[]>(DEFAULT_KINDS);
  const [presets, setPresets] = useState<Preset[] | null>(null);
  const [detecting, setDetecting] = useState(false);
  const [newPath, setNewPath] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [revision, setRevision] = useState(0); // remounts the name fields, so a refused rename is undone

  const apply = (body: unknown) => {
    const data = body as { locations?: unknown; locked?: unknown; kinds?: unknown };
    setLocations(Array.isArray(data.locations) ? (data.locations as ModelLocation[]) : []);
    setLocked(Boolean(data.locked));
    if (Array.isArray(data.kinds) && data.kinds.length) setKinds(data.kinds as string[]);
  };

  const load = useCallback(async () => {
    try {
      const r = await fetch('/api/model-locations');
      const body = await r.json().catch(() => null);
      if (!r.ok || !body) throw new Error(errorText(body, r.status));
      apply(body);
      setLoadFailed(false);
    } catch {
      setLocations((prev) => prev ?? []);
      setLoadFailed(true);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const detect = async () => {
    setDetecting(true);
    try {
      const r = await fetch('/api/model-locations/presets');
      const body = await r.json().catch(() => null);
      if (!r.ok) throw new Error(errorText(body, r.status));
      setPresets(Array.isArray(body?.presets) ? (body.presets as Preset[]) : []);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDetecting(false);
    }
  };

  /** Replaces the user's list on the server; operator (env) entries are not part of it. */
  const save = async (next: Editable[]): Promise<boolean> => {
    setBusy(true);
    setError(null);
    try {
      const r = await fetch('/api/model-locations', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ locations: next.map(({ name, path, kind, enabled }) => ({ name, path, kind, enabled })) }),
      });
      const body = await r.json().catch(() => null);
      if (!r.ok) throw new Error(errorText(body, r.status));
      apply(body);
      if (presets) void detect();
      return true;
    } catch (err) {
      setError(t('locations.save_failed', { reason: err instanceof Error ? err.message : String(err) }));
      setRevision((n) => n + 1);
      if (!locked) void load();
      return false;
    } finally {
      setBusy(false);
    }
  };

  const userEntries = (locations || []).filter((loc) => loc.source === 'user');
  const update = (id: string, patch: Partial<Editable>) =>
    void save(userEntries.map((loc) => (loc.id === id ? { ...loc, ...patch } : loc)));
  const remove = (id: string) => void save(userEntries.filter((loc) => loc.id !== id));

  const add = (entry: Editable) => save([...userEntries, entry]);

  const addTyped = async () => {
    const path = newPath.trim();
    if (!path) return;
    setBusy(true);
    setError(null);
    try {
      const r = await fetch('/api/model-locations/check', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path }),
      });
      const body = await r.json().catch(() => null);
      if (!r.ok || !body) throw new Error(errorText(body, r.status));
      if (!body.ok) {
        setError(String(body.reason || t('locations.check_failed')));
        return;
      }
      setBusy(false);
      if (await add({ name: String(body.name || ''), path: String(body.path), kind: String(body.kind || 'folder'), enabled: true })) setNewPath('');
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const kindLabel = (kind: string) => t(`locations.kind.${kind}`);
  const disabled = locked || busy;

  return (
    <div className="space-y-4">
      <section className="space-y-2">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">{t('locations.title')}</h3>
            <p className="text-[11px] text-slate-500">{t('locations.desc')}</p>
          </div>
          <button
            type="button"
            onClick={() => void load()}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer shrink-0"
            title={t('locations.refresh')}
            aria-label={t('locations.refresh')}
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
        <div className="px-3 py-2 rounded-xl bg-cyan-500/10 border border-cyan-500/30 text-[11px] text-cyan-200 flex items-start gap-2">
          <Lock className="w-3.5 h-3.5 text-cyan-300 shrink-0 mt-0.5" />
          <span>{t('locations.read_only_note')}</span>
        </div>
        {locked && (
          <div className="px-3 py-2 rounded-xl bg-amber-500/12 border border-amber-500/35 text-[11px] text-amber-200 flex items-start gap-2">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
            <span>{t('locations.locked_note')}</span>
          </div>
        )}
        {loadFailed && (
          <div className="px-3 py-2 rounded-xl bg-rose-500/12 border border-rose-500/35 text-[11px] text-rose-200">{t('locations.load_failed')}</div>
        )}
        {error && (
          <div className="px-3 py-2 rounded-xl bg-rose-500/12 border border-rose-500/35 text-[11px] text-rose-200 break-words">{error}</div>
        )}
      </section>

      <section className="space-y-1.5">
        {locations === null ? (
          <div className="py-6 text-center text-xs text-slate-400">{t('locations.loading')}</div>
        ) : locations.length === 0 ? (
          <div className="py-6 text-center text-xs text-slate-500">{t('locations.empty')}</div>
        ) : (
          locations.map((loc) => {
            const fixed = loc.source === 'env' || locked;
            const status = loc.error
              ? { text: t('locations.status_invalid'), cls: 'bg-rose-500/15 border-rose-500/40 text-rose-200' }
              : !loc.exists
                ? { text: t('locations.status_missing'), cls: 'bg-amber-500/15 border-amber-500/40 text-amber-200' }
                : { text: t('locations.status_found'), cls: 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200' };
            return (
              <div key={loc.id} className="p-2.5 rounded-xl bg-slate-900/75 border border-slate-800 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <FolderOpen className="w-4 h-4 text-amber-400 shrink-0" />
                  {fixed ? (
                    <span className="text-xs font-semibold text-slate-100 truncate">{loc.name}</span>
                  ) : (
                    <input
                      key={`${loc.id}:${loc.name}:${revision}`}
                      defaultValue={loc.name}
                      disabled={disabled}
                      aria-label={t('locations.name')}
                      onBlur={(e) => {
                        const name = e.currentTarget.value.trim();
                        if (name && name !== loc.name) update(loc.id, { name });
                        else e.currentTarget.value = loc.name;
                      }}
                      onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
                      className="flex-1 min-w-[120px] max-w-xs px-2 py-0.5 rounded-lg bg-slate-950 border border-slate-800 text-xs font-semibold text-slate-100 focus:outline-none focus:border-cyan-500/60 disabled:opacity-60"
                    />
                  )}
                  <span className={`px-1.5 py-0.5 rounded border text-[9.5px] font-medium ${status.cls}`}>{status.text}</span>
                  {loc.source === 'env' && (
                    <span
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-slate-600 bg-slate-800 text-[9.5px] font-medium text-slate-300"
                      title="LATENTFLOW_MODEL_LOCATIONS"
                    >
                      <Lock className="w-2.5 h-2.5" />
                      {t('locations.status_server')}
                    </span>
                  )}
                  <div className="ml-auto flex items-center gap-1.5 shrink-0">
                    <select
                      value={loc.kind}
                      disabled={fixed || disabled}
                      aria-label={t('locations.kind')}
                      onChange={(e) => update(loc.id, { kind: e.target.value })}
                      className="px-1.5 py-0.5 rounded-lg bg-slate-950 border border-slate-800 text-[11px] text-slate-300 focus:outline-none disabled:opacity-60"
                    >
                      {kinds.map((kind) => (
                        <option key={kind} value={kind}>{kindLabel(kind)}</option>
                      ))}
                    </select>
                    <label className={`inline-flex items-center gap-1 text-[11px] text-slate-400 ${fixed ? '' : 'cursor-pointer'}`}>
                      <input
                        type="checkbox"
                        checked={loc.enabled}
                        disabled={fixed || disabled}
                        onChange={(e) => update(loc.id, { enabled: e.target.checked })}
                        className="w-3.5 h-3.5 accent-indigo-500 cursor-pointer disabled:cursor-default"
                      />
                      <span>{t('locations.enabled')}</span>
                    </label>
                    {!fixed && (
                      <button
                        type="button"
                        disabled={disabled}
                        onClick={() => remove(loc.id)}
                        className="p-1 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer disabled:opacity-50"
                        title={t('locations.remove')}
                        aria-label={t('locations.remove')}
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>
                <div className="text-[10.5px] font-mono text-slate-400 break-all">{loc.path}</div>
                {loc.error && <div className="text-[10.5px] text-rose-300">{loc.error}</div>}
              </div>
            );
          })
        )}
      </section>

      <section className="space-y-2 p-3 rounded-xl bg-slate-950/60 border border-slate-800/80">
        <div className="text-[11px] font-semibold text-slate-200">{t('locations.add_title')}</div>
        <form
          className="flex flex-col sm:flex-row gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            void addTyped();
          }}
        >
          <input
            type="text"
            value={newPath}
            disabled={locked}
            onChange={(e) => setNewPath(e.target.value)}
            placeholder={t('locations.path_placeholder')}
            aria-label={t('locations.add_title')}
            spellCheck={false}
            className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs font-mono text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-cyan-500/60 disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={disabled || !newPath.trim()}
            className="inline-flex items-center justify-center gap-1 px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white cursor-pointer disabled:opacity-40"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>{busy ? t('locations.checking') : t('locations.add')}</span>
          </button>
        </form>
        <p className="text-[10.5px] text-slate-500">{t('locations.path_hint')}</p>

        <div className="pt-2 border-t border-slate-800/70 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10.5px] text-slate-500">{t('locations.detect_desc')}</span>
            <button
              type="button"
              disabled={locked || detecting}
              onClick={() => void detect()}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-medium text-slate-200 cursor-pointer disabled:opacity-50"
            >
              <Search className={`w-3 h-3 ${detecting ? 'animate-pulse' : ''}`} />
              <span>{t('locations.detect')}</span>
            </button>
          </div>
          {presets && presets.length === 0 && <div className="text-[11px] text-slate-500">{t('locations.detect_none')}</div>}
          {presets?.map((preset) => (
            <div key={preset.id} className="px-2.5 py-2 rounded-lg bg-slate-900/70 border border-slate-800 flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-xs font-semibold text-slate-100">{preset.name}</div>
                <div className="text-[10.5px] font-mono text-slate-400 break-all">{preset.path}</div>
                {!preset.ok && preset.reason && <div className="text-[10.5px] text-rose-300">{preset.reason}</div>}
              </div>
              {preset.added ? (
                <span className="inline-flex items-center gap-1 text-[11px] text-emerald-300 shrink-0">
                  <Check className="w-3.5 h-3.5" />
                  {t('locations.added')}
                </span>
              ) : (
                <button
                  type="button"
                  disabled={disabled || !preset.ok}
                  onClick={() => void add({ name: preset.name, path: preset.path, kind: preset.kind, enabled: true })}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-indigo-600/30 hover:bg-indigo-600/45 border border-indigo-400/50 text-[11px] font-semibold text-indigo-200 cursor-pointer shrink-0 disabled:opacity-40"
                >
                  <Plus className="w-3 h-3" />
                  <span>{t('locations.add')}</span>
                </button>
              )}
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
