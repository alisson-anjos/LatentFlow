import { Check, Loader2, Plug, Plus, Trash2, X } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useI18n } from '../../i18n';
import type { McpServerItem } from './types';

const FIELD =
  'w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 text-[11px] text-slate-200 outline-none focus:border-indigo-400';

interface ProbeResult {
  ok: boolean;
  tool_count: number;
  error?: string;
}

export function McpServersPanel({ onHfMcpChange }: { onHfMcpChange?: (enabled: boolean) => void }) {
  const { t } = useI18n();
  const [servers, setServers] = useState<McpServerItem[]>([]);
  const [adding, setAdding] = useState(false);
  const [name, setName] = useState('');
  const [url, setUrl] = useState('');
  const [authToken, setAuthToken] = useState('');
  const [readOnly, setReadOnly] = useState(true);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState<Record<string, boolean>>({});
  const [probe, setProbe] = useState<Record<string, ProbeResult>>({});
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await fetch('/api/assistant/mcp/servers');
      if (res.ok) {
        const list = (await res.json()) as McpServerItem[];
        setServers(Array.isArray(list) ? list : []);
      }
    } catch {
      // ignore transient startup failures
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleToggle = async (srv: McpServerItem, enabled: boolean) => {
    setError(null);
    try {
      const res = await fetch(`/api/assistant/mcp/servers/${encodeURIComponent(srv.name)}/toggle`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      if (srv.name === 'huggingface') {
        onHfMcpChange?.(enabled);
      }
      await load();
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    }
  };

  const handleTest = async (srvName: string) => {
    setError(null);
    setTesting((prev) => ({ ...prev, [srvName]: true }));
    try {
      const res = await fetch(`/api/assistant/mcp/servers/${encodeURIComponent(srvName)}/test`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setProbe((prev) => ({ ...prev, [srvName]: data as ProbeResult }));
    } catch (err) {
      setProbe((prev) => ({ ...prev, [srvName]: { ok: false, tool_count: 0, error: String(err) } }));
    } finally {
      setTesting((prev) => ({ ...prev, [srvName]: false }));
    }
  };

  const handleDelete = async (srvName: string) => {
    setError(null);
    try {
      const res = await fetch(`/api/assistant/mcp/servers/${encodeURIComponent(srvName)}`, { method: 'DELETE' });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      await load();
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    }
  };

  const handleSave = async () => {
    setSaving(true);
    setError(null);
    try {
      const res = await fetch('/api/assistant/mcp/servers', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: name.trim(),
          url: url.trim(),
          auth_token: authToken.trim(),
          read_only: readOnly,
          enabled: true,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      setName('');
      setUrl('');
      setAuthToken('');
      setReadOnly(true);
      setAdding(false);
      await load();
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    } finally {
      setSaving(false);
    }
  };

  const badgeText = (source: McpServerItem['source']) =>
    source === 'builtin'
      ? t('assistant.mcp_builtin')
      : source === 'ui'
      ? t('assistant.mcp_remote')
      : t('assistant.mcp_file');

  return (
    <div className="lf-mcp-panel rounded-xl border border-slate-800 bg-slate-950/60 p-2 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
          <Plug className="w-3.5 h-3.5 text-indigo-400" />
          <span>{t('assistant.mcp_title')}</span>
        </div>
        <button
          type="button"
          onClick={() => setAdding((v) => !v)}
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-slate-900 hover:bg-slate-800 border border-slate-700 text-[10px] text-indigo-300 cursor-pointer"
        >
          {adding ? <X className="w-3 h-3" /> : <Plus className="w-3 h-3" />}
          <span>{adding ? t('assistant.mcp_cancel') : t('assistant.mcp_add')}</span>
        </button>
      </div>

      <div className="space-y-1.5">
        {servers.map((srv) => {
          const res = probe[srv.name];
          const busy = Boolean(testing[srv.name]);
          return (
            <div key={srv.name} className="rounded-lg border border-slate-800/90 bg-slate-900/60 px-2 py-1.5 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <label className="flex items-center gap-1.5 min-w-0 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={srv.enabled}
                    disabled={srv.source === 'file'}
                    onChange={(e) => void handleToggle(srv, e.target.checked)}
                    className="accent-indigo-500 shrink-0"
                  />
                  <span className="text-[11px] font-medium text-slate-200 truncate">{srv.name}</span>
                  <span className="px-1.5 py-0.5 rounded bg-slate-800 text-[9px] text-slate-400 shrink-0">
                    {badgeText(srv.source)}
                  </span>
                </label>
                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleTest(srv.name)}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] text-slate-200 cursor-pointer disabled:opacity-50"
                  >
                    {busy && <Loader2 className="w-2.5 h-2.5 animate-spin" />}
                    <span>{busy ? t('assistant.mcp_testing') : t('assistant.mcp_test')}</span>
                  </button>
                  {srv.source === 'ui' && (
                    <button
                      type="button"
                      onClick={() => void handleDelete(srv.name)}
                      title={t('assistant.mcp_delete')}
                      aria-label={t('assistant.mcp_delete')}
                      className="p-0.5 rounded text-slate-400 hover:text-rose-300 cursor-pointer"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  )}
                </div>
              </div>
              {srv.url && <div className="text-[10px] text-slate-500 truncate pl-5">{srv.url}</div>}
              {res && (
                <div className={`text-[10px] pl-5 flex items-center gap-1 ${res.ok ? 'text-emerald-300' : 'text-rose-300'}`}>
                  {res.ok && <Check className="w-3 h-3 shrink-0" />}
                  <span className="truncate">
                    {res.ok ? t('assistant.mcp_tools_ok').replace('{count}', String(res.tool_count)) : res.error || 'Error'}
                  </span>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {adding && (
        <div className="rounded-lg border border-indigo-500/30 bg-slate-900/80 p-2 space-y-1.5">
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder={t('assistant.mcp_name')}
            className={FIELD}
          />
          <input
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder={t('assistant.mcp_url')}
            className={FIELD}
          />
          <input
            type="password"
            value={authToken}
            onChange={(e) => setAuthToken(e.target.value)}
            placeholder={t('assistant.mcp_token')}
            className={FIELD}
          />
          <label className="flex items-center gap-1.5 text-[10px] text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={readOnly}
              onChange={(e) => setReadOnly(e.target.checked)}
              className="accent-indigo-500"
            />
            <span>{t('assistant.mcp_read_only')}</span>
          </label>
          <div className="flex justify-end gap-1.5">
            <button
              type="button"
              onClick={() => setAdding(false)}
              className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] text-slate-300 cursor-pointer"
            >
              {t('assistant.mcp_cancel')}
            </button>
            <button
              type="button"
              disabled={saving || !name.trim() || !url.trim()}
              onClick={() => void handleSave()}
              className="px-2 py-0.5 rounded bg-indigo-600 hover:bg-indigo-500 text-[10px] font-medium text-white cursor-pointer disabled:opacity-50"
            >
              {t('assistant.mcp_save')}
            </button>
          </div>
        </div>
      )}

      {error && <div className="text-[10px] text-rose-300">{error}</div>}
    </div>
  );
}
