import { Download, Trash2 } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useI18n } from '../i18n';

interface RunSeries {
  run_id: string;
  workflow_name: string;
  status: string;
  created_at: number;
  steps: number;
  label: string | null;
  metric: string | null;
  last_text: string | null;
  points: [number, number][];
  mean_step_ms: number;
  first?: number;
  last?: number;
  min?: number;
  max?: number;
}

const short = (v: number | undefined) => (v === undefined ? '—' : Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3));

function Sparkline({ points, color }: { points: [number, number][]; color: string }) {
  if (points.length < 2) return null;
  const values = points.map((p) => p[1]);
  const low = Math.min(...values);
  const span = Math.max(...values) - low || 1;
  const line = points.map((p, i) => `${(i / (points.length - 1)) * 200},${28 - ((p[1] - low) / span) * 26}`).join(' ');
  return (
    <svg viewBox="0 0 200 30" preserveAspectRatio="none" className="w-full h-8">
      <polyline points={line} fill="none" stroke={color} strokeWidth="1.4" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

/** What this node measured in earlier runs of the workflow: review, download or delete. */
interface Props {
  tabId: string;
  nodeId: string;
  color: string;
  refresh: unknown;
  /** values of the newest stored run, to draw the node chart when nothing is streaming */
  onDeleted: (runId?: string) => void;
  onLatest?: (values: number[]) => void;
}

export function NodeHistory({ tabId, nodeId, color, refresh, onLatest, onDeleted }: Props) {
  const { t } = useI18n();
  const [runs, setRuns] = useState<RunSeries[]>([]);
  const query = `tab_id=${encodeURIComponent(tabId)}&node_id=${encodeURIComponent(nodeId)}`;

  const version = useRef(0);
  const deleting = useRef(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const display = useCallback((next: RunSeries[]) => {
    setRuns(next);
    onLatest?.((next[0]?.points ?? []).map(point => point[1]));
  }, [onLatest]);

  const load = useCallback(async () => {
    if (deleting.current) return;
    const request = ++version.current;
    try {
      const response = await fetch(`/api/node-history?${query}`, { cache: 'no-store' });
      if (!response.ok) throw new Error();
      const data = await response.json();
      if (!Array.isArray(data.runs)) throw new Error();
      if (request === version.current) {
        display(data.runs);
        setError('');
      }
    } catch {
      if (request === version.current) setError('history.load_failed');
    }
  }, [query, display]);
  useEffect(() => {
    void load();
  }, [load, refresh]);
  useEffect(() => () => { version.current++; }, []);

  const remove = async (runId?: string) => {
    if (deleting.current || !window.confirm(t(runId ? 'history.confirm_one' : 'history.confirm_all'))) return;
    deleting.current = true;
    const request = ++version.current;
    setBusy(true);
    setError('');
    try {
      const params = runId ? `${query}&run_id=${encodeURIComponent(runId)}` : query;
      const response = await fetch(`/api/node-history?${params}`, { method: 'DELETE' });
      if (!response.ok || !Number.isInteger((await response.json()).deleted)) throw new Error();
      onDeleted(runId);
      if (request === version.current) display(runId ? runs.filter(run => run.run_id !== runId) : []);
    } catch {
      if (request === version.current) setError('history.delete_failed');
    } finally {
      deleting.current = false;
      setBusy(false);
    }
  };
  const exportUrl = (run: string, format: string, only: boolean) =>
    `/api/node-history/export?run_id=${encodeURIComponent(run)}&format=${format}${only ? `&node_id=${encodeURIComponent(nodeId)}` : ''}`;

  return (
    <div className="lf-node-history">
      <div className="flex items-center justify-between gap-2 mb-1.5">
        <span className="text-[10px] uppercase tracking-wider font-semibold text-slate-400">{t('history.title')}</span>
        {runs.length > 0 && (
          <button type="button" disabled={busy} onClick={() => void remove()} className="text-[10px] text-rose-300 hover:text-rose-200 cursor-pointer">
            {t('history.clear')}
          </button>
        )}
      </div>
      {error && <div role="alert" className="text-xs text-rose-300">{t(error)}</div>}
      {!error && runs.length === 0 && (
        <div className="px-3 py-3 rounded-xl bg-slate-950/70 border border-slate-800/80 text-[11px] text-slate-500 text-center">{t('history.empty')}</div>
      )}
      <div className="space-y-2">
        {runs.map((run) => (
          <div key={run.run_id} className="lf-history-run rounded-xl bg-slate-950/70 border border-slate-800/80 p-2.5">
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="text-slate-200 truncate" title={`${run.workflow_name} · ${run.run_id}`}>
                {new Date(run.created_at * 1000).toLocaleString()}
              </span>
              <button
                type="button"
                title={t('history.delete')}
                disabled={busy}
                onClick={() => void remove(run.run_id)}
                className="text-slate-500 hover:text-rose-300 cursor-pointer shrink-0"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
            <div className="text-[10px] font-mono text-slate-400 mt-0.5">
              {run.status} · {run.steps} steps · {run.mean_step_ms} ms/step
            </div>
            <Sparkline points={run.points} color={color} />
            <div className="text-[10px] font-mono text-slate-300 flex flex-wrap gap-x-2">
              <span>{run.label}{run.metric ? ` (${run.metric})` : ''}:</span>
              <span>{short(run.first)} → {short(run.last)}</span>
              <span className="text-slate-500">min {short(run.min)} · max {short(run.max)}</span>
            </div>
            <div className="mt-1.5 flex flex-wrap gap-1.5 text-[10px]">
              {[
                { href: exportUrl(run.run_id, 'csv', true), text: 'CSV' },
                { href: exportUrl(run.run_id, 'jsonl', true), text: 'JSONL' },
                { href: exportUrl(run.run_id, 'csv', false), text: t('history.all_nodes') },
              ].map((link) => (
                <a key={link.text} href={link.href} download className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200">
                  <Download className="w-2.5 h-2.5" />
                  {link.text}
                </a>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
