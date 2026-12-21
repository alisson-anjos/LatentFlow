import {
  Bookmark,
  Check,
  Download,
  FolderOpen,
  Loader2,
  Plus,
  Save,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { useI18n } from '../i18n';

export interface SavedWorkflowItem {
  id: string;
  filename: string;
  name: string;
  description: string;
  modality: string;
  node_count: number;
  edge_count: number;
  updated_at: number;
  nodes: unknown[];
  edges: unknown[];
}

export function exportSavedWorkflow(wf: SavedWorkflowItem) {
  const payload = {
    id: wf.id,
    name: wf.name,
    description: wf.description,
    modality: wf.modality,
    nodes: wf.nodes,
    edges: wf.edges,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const safeName = (wf.filename || `${wf.name.replace(/[^a-z0-9_-]+/gi, '_')}.json`).replace(/^\.+/, '');
  a.href = url;
  a.download = safeName.endsWith('.json') ? safeName : `${safeName}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

interface SavedWorkflowsModalProps {
  open: boolean;
  onClose: () => void;
  activeWorkflowName: string;
  activeModality: string;
  getCurrentSerializedGraph: () => { nodes: unknown[]; edges: unknown[] };
  onLoadWorkflow: (wf: SavedWorkflowItem, inNewTab: boolean) => void;
  onSavedRenamed?: (newName: string) => void;
}

function fmtDate(ts: number): string {
  if (!ts) return '';
  try {
    return new Date(ts * 1000).toLocaleString(undefined, {
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return '';
  }
}

export function SavedWorkflowsModal({
  open,
  onClose,
  activeWorkflowName,
  activeModality,
  getCurrentSerializedGraph,
  onLoadWorkflow,
  onSavedRenamed,
}: SavedWorkflowsModalProps) {
  const { t } = useI18n();
  const [items, setItems] = useState<SavedWorkflowItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [name, setName] = useState(activeWorkflowName);
  const [description, setDescription] = useState('');
  const [saving, setSaving] = useState(false);
  const [savedToast, setSavedToast] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const fetchSaved = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/workflows/saved');
      if (res.ok) {
        const data = (await res.json()) as SavedWorkflowItem[];
        setItems(Array.isArray(data) ? data : []);
      }
    } catch {
      // ignore
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (open) {
      setName(activeWorkflowName || t('saved.default_name'));
      setDescription('');
      setErrorMsg(null);
      setConfirmDeleteId(null);
      void fetchSaved();
    }
  }, [open, activeWorkflowName, fetchSaved]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const handleSave = async () => {
    const clean = name.trim();
    if (!clean) {
      setErrorMsg(t('saved.name_required'));
      return;
    }
    setSaving(true);
    setErrorMsg(null);
    try {
      const ser = getCurrentSerializedGraph();
      const res = await fetch('/api/workflows/saved', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: clean,
          description: description.trim(),
          modality: activeModality,
          nodes: ser.nodes,
          edges: ser.edges,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      onSavedRenamed?.(clean);
      setSavedToast(`Saved "${clean}" to ./workspace/workflows/`);
      setTimeout(() => setSavedToast(null), 3000);
      await fetchSaved();
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      const res = await fetch(`/api/workflows/saved/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (res.ok) {
        setConfirmDeleteId(null);
        await fetchSaved();
      }
    } catch {
      // ignore
    }
  };

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (w) =>
        w.name.toLowerCase().includes(q) ||
        w.description.toLowerCase().includes(q) ||
        w.modality.toLowerCase().includes(q)
    );
  }, [items, search]);

  if (!open) return null;

  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-md flex items-center justify-center p-4"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-2xl max-h-[85vh] rounded-2xl bg-[#0d111a] border border-slate-700/90 shadow-2xl flex flex-col overflow-hidden"
      >
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-emerald-500/20 border border-emerald-400/40 flex items-center justify-center">
              <Bookmark className="w-4 h-4 text-emerald-300" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-white">{t('saved.title')}</h2>
              <p className="text-[11px] text-slate-400">
                Save custom-named workflows to <code className="text-slate-300">./workspace/workflows/</code> &amp; reopen anytime
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Save Current Workflow Box */}
        <div className="p-4 border-b border-slate-800 bg-slate-950/60 space-y-2.5 shrink-0">
          <div className="text-[10.5px] font-mono uppercase tracking-wider text-emerald-300 font-semibold">
            {t('menu.save_current_canvas')}
          </div>
          <div className="flex flex-col sm:flex-row gap-2">
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && void handleSave()}
              placeholder={t('saved.name_placeholder')}
              className="flex-1 px-3 py-2 rounded-xl bg-slate-900 border border-slate-700 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-emerald-400"
            />
            <button
              type="button"
              disabled={saving}
              onClick={() => void handleSave()}
              className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white cursor-pointer disabled:opacity-50 shrink-0"
            >
              {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
              <span>{t('saved.save_btn')}</span>
            </button>
          </div>
          <input
            type="text"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder={t('saved.notes_placeholder')}
            className="w-full px-3 py-1.5 rounded-xl bg-slate-900/70 border border-slate-800 text-[11px] text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-slate-600"
          />
          {savedToast && (
            <div className="flex items-center gap-1.5 text-xs text-emerald-300 font-medium">
              <Check className="w-3.5 h-3.5" />
              <span>{savedToast}</span>
            </div>
          )}
          {errorMsg && <div className="text-xs text-rose-300">{errorMsg}</div>}
        </div>

        {/* Saved List */}
        <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
          <div className="px-4 py-2.5 border-b border-slate-800/80 flex items-center justify-between gap-2 shrink-0">
            <span className="text-[11px] font-mono text-slate-400">
              {items.length} saved workflow{items.length === 1 ? '' : 's'}
            </span>
            <div className="relative w-56">
              <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder={t('saved.filter_placeholder')}
                className="w-full pl-8 pr-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
              />
            </div>
          </div>

          <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-2">
            {loading && items.length === 0 ? (
              <div className="py-10 flex items-center justify-center gap-2 text-xs text-slate-400">
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>{t('saved.loading')}</span>
              </div>
            ) : filtered.length === 0 ? (
              <div className="py-10 text-center text-xs text-slate-500">
                {items.length === 0
                  ? t('saved.empty')
                  : t('fm.no_match').replace('{query}', search)}
              </div>
            ) : (
              filtered.map((wf) => (
                <div
                  key={wf.id}
                  className="p-3 rounded-xl bg-slate-900/70 hover:bg-slate-800/80 border border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 transition-colors"
                >
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-white truncate">{wf.name}</span>
                      <span className="px-1.5 py-0.5 rounded bg-indigo-500/15 border border-indigo-400/30 text-[9.5px] font-mono uppercase text-indigo-300 shrink-0">
                        {wf.modality}
                      </span>
                    </div>
                    {wf.description && (
                      <p className="text-[11px] text-slate-400 truncate">{wf.description}</p>
                    )}
                    <div className="text-[10px] font-mono text-slate-500">
                      {wf.node_count} nodes · {wf.edge_count} links · {fmtDate(wf.updated_at)}
                    </div>
                  </div>

                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      onClick={() => {
                        onLoadWorkflow(wf, false);
                        onClose();
                      }}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-[11px] font-semibold text-white cursor-pointer"
                      title={t('saved.open_current_tip')}
                    >
                      <FolderOpen className="w-3 h-3" />
                      <span>{t('saved.open')}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        onLoadWorkflow(wf, true);
                        onClose();
                      }}
                      className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-medium text-slate-200 cursor-pointer"
                      title={t('saved.open_new_tab_tip')}
                    >
                      <Plus className="w-3 h-3" />
                      <span>{t('saved.new_tab')}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => exportSavedWorkflow(wf)}
                      className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-medium text-cyan-200 cursor-pointer"
                      title={t('saved.export_tip')}
                    >
                      <Download className="w-3 h-3" />
                      <span>{t('saved.export')}</span>
                    </button>
                    {confirmDeleteId === wf.id ? (
                      <>
                        <button
                          type="button"
                          onClick={() => void handleDelete(wf.id)}
                          className="px-2 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-[11px] font-semibold text-white cursor-pointer"
                        >
                          {t('fm.delete')}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(null)}
                          className="px-2 py-1.5 rounded-lg bg-slate-800 text-[11px] text-slate-300 cursor-pointer"
                        >
                          {t('fm.no')}
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(wf.id)}
                        className="p-1.5 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                        title={t('tpl.delete_saved')}
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
