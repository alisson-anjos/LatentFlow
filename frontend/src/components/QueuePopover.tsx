import {
  CheckCircle2,
  Clock,
  Database,
  Download,
  FolderOpen,
  History,
  ListChecks,
  Loader2,
  Plus,
  RefreshCw,
  Square,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useI18n } from '../i18n';

interface CheckpointFileItem {
  filename: string;
  rel_path: string;
  folder: string;
  size_mb: number;
  modified_at: number;
  kind: 'lora' | 'platos_key' | 'optimizer_state';
}

export interface QueueJobItem {
  tabId: string;
  name: string;
  isRunning: boolean;
  step: number;
  maxSteps: number;
  status: 'running' | 'completed' | 'stopped' | 'error' | 'idle';
  backendEngine?: string;
}

export interface PendingQueueItem {
  job_id: string;
  tab_id: string;
  workflow_name: string;
  modality: string;
  status: string;
}

export interface PersistedRunItem {
  run_id: string;
  tab_id: string;
  workflow_name: string;
  modality: string;
  status: 'queued' | 'running' | 'completed' | 'stopped' | 'error';
  target_node_id?: string | null;
  backend_engine?: string | null;
  current_step: number;
  max_steps: number;
  final_loss?: number | null;
  final_psnr?: number | null;
  error_message?: string | null;
  created_at: number;
  started_at?: number | null;
  finished_at?: number | null;
  has_graph: boolean;
}

export interface DbInfo {
  path: string;
  size_kb: number;
  counts: {
    runs: number;
    run_metrics: number;
    workspaces: number;
    app_config: number;
  };
}

interface QueuePopoverProps {
  jobs: QueueJobItem[];
  pendingQueue: PendingQueueItem[];
  runHistory: PersistedRunItem[];
  dbInfo: DbInfo | null;
  onQueueCurrentTab: () => void;
  onCancelPending: (jobId: string) => void;
  onFocusTab: (tabId: string) => void;
  onStopJob: (tabId: string) => void;
  onStopAll?: () => void;
  onClearFinished: () => void;
  onDeleteHistoryRun: (runId: string) => void;
  onRestoreHistoryRun: (runId: string) => void;
}

function formatTimeAgo(ts: number): string {
  const diff = Math.max(0, Math.floor(Date.now() / 1000 - ts));
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return new Date(ts * 1000).toLocaleDateString();
}

export function QueuePopover({
  jobs,
  pendingQueue,
  runHistory,
  dbInfo,
  onQueueCurrentTab,
  onCancelPending,
  onFocusTab,
  onStopJob,
  onStopAll,
  onClearFinished,
  onDeleteHistoryRun,
  onRestoreHistoryRun,
}: QueuePopoverProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [activeSubTab, setActiveSubTab] = useState<'queue' | 'history' | 'checkpoints'>('queue');
  const [checkpoints, setCheckpoints] = useState<CheckpointFileItem[]>([]);
  const [loadingCkpts, setLoadingCkpts] = useState(false);
  const [filesFilter, setFilesFilter] = useState('');

  const refreshCheckpoints = useCallback(async () => {
    setLoadingCkpts(true);
    try {
      const r = await fetch('/api/checkpoints');
      if (r.ok) {
        const data = await r.json();
        if (Array.isArray(data)) setCheckpoints(data);
      }
    } catch {
      // ignore
    } finally {
      setLoadingCkpts(false);
    }
  }, []);

  useEffect(() => {
    if (open && activeSubTab === 'checkpoints') {
      refreshCheckpoints();
    }
  }, [open, activeSubTab, refreshCheckpoints]);

  const runningJobs = jobs.filter((j) => j.isRunning);
  const serverRunningRuns = runHistory.filter(
    (r) => r.status === 'running' && !runningJobs.some((j) => j.tabId === r.tab_id)
  );
  const totalActive = runningJobs.length + serverRunningRuns.length + pendingQueue.length;
  const finishedHistory = runHistory.filter((r) => r.status !== 'running' && r.status !== 'queued');

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => {
          setOpen((v) => {
            const next = !v;
            if (next && totalActive === 0 && finishedHistory.length > 0) {
              setActiveSubTab('history');
            } else if (next && totalActive > 0) {
              setActiveSubTab('queue');
            }
            return next;
          });
        }}
        className={`flex items-center gap-1.5 px-2 sm:px-2.5 py-1.5 rounded-xl border text-xs font-medium transition-all cursor-pointer ${
          totalActive > 0
            ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200'
            : 'bg-slate-900 hover:bg-slate-800 border-slate-700/80 text-slate-300'
        }`}
        title="Execution Queue & SQLite Run History"
      >
        {runningJobs.length + serverRunningRuns.length > 0 ? (
          <Loader2 className="w-3.5 h-3.5 text-emerald-400 animate-spin" />
        ) : (
          <ListChecks className="w-3.5 h-3.5 text-slate-400" />
        )}
        <span className="hidden lg:inline">{t('topbar.queue')}</span>
        <span className="px-1.5 py-0.2 rounded-full bg-slate-950/80 font-mono text-[10px]">
          {totalActive > 0 ? totalActive : runHistory.length}
        </span>
      </button>

      {open && (
        <div className="fixed sm:absolute right-3 sm:right-0 top-14 sm:top-auto sm:mt-2 w-[min(26rem,calc(100vw-1.5rem))] rounded-2xl bg-[#0e131f]/98 border border-slate-700/80 shadow-2xl p-3 space-y-2.5 z-50 backdrop-blur-xl">
          {/* Header + Queue Current Tab (2 clean non-wrapping rows for all languages) */}
          <div className="space-y-2 px-0.5">
            <div className="flex items-center justify-between gap-1.5">
              <div className="flex items-center gap-0.5 bg-slate-950/90 p-0.5 rounded-lg border border-slate-800 flex-1 min-w-0">
                <button
                  type="button"
                  onClick={() => setActiveSubTab('queue')}
                  className={`flex-1 flex items-center justify-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold whitespace-nowrap cursor-pointer transition-colors ${
                    activeSubTab === 'queue'
                      ? 'bg-indigo-600/30 text-indigo-200'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <ListChecks className="w-3 h-3 shrink-0" />
                  <span>{t('queue.tab_queue')} ({totalActive})</span>
                </button>
                <button
                  type="button"
                  onClick={() => setActiveSubTab('history')}
                  className={`flex-1 flex items-center justify-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold whitespace-nowrap cursor-pointer transition-colors ${
                    activeSubTab === 'history'
                      ? 'bg-indigo-600/30 text-indigo-200'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <History className="w-3 h-3 shrink-0" />
                  <span>{t('queue.tab_history')} ({finishedHistory.length})</span>
                </button>
                <button
                  type="button"
                  onClick={() => setActiveSubTab('checkpoints')}
                  className={`flex-1 flex items-center justify-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold whitespace-nowrap cursor-pointer transition-colors ${
                    activeSubTab === 'checkpoints'
                      ? 'bg-emerald-600/30 text-emerald-200'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="Browse and download saved .safetensors checkpoints"
                >
                  <Download className="w-3 h-3 shrink-0" />
                  <span>{t('queue.tab_files')}</span>
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={onQueueCurrentTab}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-indigo-600/25 hover:bg-indigo-600/40 border border-indigo-500/40 text-[10.5px] font-semibold text-indigo-200 whitespace-nowrap cursor-pointer"
                title="Append active tab to run automatically after current job finishes"
              >
                <Plus className="w-3 h-3 shrink-0" />
                <span>{t('queue.queue_tab')}</span>
              </button>
              <div className="flex items-center gap-1.5">
                {activeSubTab === 'queue' && onStopAll && (
                  <button
                    type="button"
                    onClick={onStopAll}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-rose-600/20 hover:bg-rose-600/35 border border-rose-500/45 text-[10.5px] font-semibold text-rose-200 whitespace-nowrap cursor-pointer transition-colors"
                    title="Stop all running jobs, clear the entire queue, and reset any stuck queued/running entries"
                  >
                    <Square className="w-2.5 h-2.5 fill-current shrink-0" />
                    <span>Stop All</span>
                  </button>
                )}
                {finishedHistory.length > 0 && activeSubTab === 'history' && (
                  <button
                    type="button"
                    onClick={onClearFinished}
                    className="text-[10.5px] text-slate-400 hover:text-rose-300 whitespace-nowrap cursor-pointer"
                    title="Clear finished runs from SQLite history"
                  >
                    {t('common.clear')}
                  </button>
                )}
                {activeSubTab === 'checkpoints' && (
                  <button
                    type="button"
                    onClick={refreshCheckpoints}
                    className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[10.5px] text-slate-300 whitespace-nowrap cursor-pointer"
                    title="Refresh checkpoint list"
                  >
                    <RefreshCw className={`w-3 h-3 ${loadingCkpts ? 'animate-spin' : ''}`} />
                    <span>{t('ckpt.refresh')}</span>
                  </button>
                )}
              </div>
            </div>
          </div>

          {activeSubTab === 'queue' ? (
            <div className="space-y-2.5">
              {/* Pending Chained Queue */}
              {pendingQueue.length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-[10px] uppercase tracking-wider font-semibold text-amber-400 px-1">
                    {t('queue.up_next')}
                  </div>
                  {pendingQueue.map((item, idx) => (
                    <div
                      key={item.job_id}
                      className="px-2.5 py-2 rounded-xl bg-amber-500/10 border border-amber-500/30 flex items-center justify-between gap-2"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 font-bold">
                          #{idx + 1}
                        </span>
                        <Clock className="w-3 h-3 text-amber-400 shrink-0" />
                        <span className="text-xs text-slate-100 truncate">{item.workflow_name}</span>
                      </div>
                      <button
                        type="button"
                        onClick={() => onCancelPending(item.job_id)}
                        className="p-1 rounded hover:bg-rose-500/20 text-slate-400 hover:text-rose-300 cursor-pointer"
                        title="Remove from queue"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              {/* Active Running Jobs (Local Tabs + Remote/Server Running Runs) */}
              {runningJobs.length === 0 && serverRunningRuns.length === 0 && pendingQueue.length === 0 ? (
                <div className="py-5 text-center text-[11px] text-slate-500 leading-relaxed space-y-1.5">
                  <div>
                    No active jobs running right now. Click <strong className="text-slate-300">Train</strong> or{' '}
                    <strong className="text-slate-300">Queue Tab</strong> to chain pipelines automatically.
                  </div>
                  {finishedHistory.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setActiveSubTab('history')}
                      className="text-indigo-400 hover:text-indigo-300 underline cursor-pointer"
                    >
                      View {finishedHistory.length} persisted run{finishedHistory.length > 1 ? 's' : ''} in History →
                    </button>
                  )}
                </div>
              ) : (
                <div className="max-h-60 overflow-y-auto space-y-2">
                  {serverRunningRuns.map((run) => {
                    const pct = run.max_steps > 0 ? Math.min(100, Math.round((run.current_step / run.max_steps) * 100)) : 0;
                    return (
                      <div
                        key={run.run_id}
                        onClick={() => {
                          onRestoreHistoryRun(run.run_id);
                          setOpen(false);
                        }}
                        className="p-2.5 rounded-xl bg-slate-950/80 hover:bg-slate-900 border border-emerald-500/45 space-y-2 cursor-pointer transition-colors"
                        title="Click to attach live view (graph, loss curve, samples & console)"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-1.5 min-w-0">
                            <Loader2 className="w-3.5 h-3.5 text-emerald-400 animate-spin shrink-0" />
                            <span className="text-xs font-medium text-slate-100 truncate">
                              {run.workflow_name} ({run.run_id.slice(0, 6)})
                            </span>
                            <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[9px] font-bold uppercase shrink-0">
                              LIVE
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onStopJob(run.tab_id);
                            }}
                            className="shrink-0 flex items-center gap-1 px-2 py-0.5 rounded-lg bg-rose-600/20 hover:bg-rose-600/40 border border-rose-500/40 text-[10px] font-semibold text-rose-300 cursor-pointer"
                          >
                            <Square className="w-2.5 h-2.5 fill-current" />
                            <span>Stop</span>
                          </button>
                        </div>

                        <div className="space-y-1">
                          <div className="flex justify-between text-[10px] font-mono text-slate-400">
                            <span>
                              {run.backend_engine || 'Server Run'}
                              {typeof run.final_loss === 'number' ? ` · loss ${run.final_loss.toFixed(4)}` : ''}
                            </span>
                            <span>
                              {run.current_step}/{run.max_steps || '?'} ({pct}%)
                            </span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                            <div
                              className="h-full transition-all bg-gradient-to-r from-indigo-500 to-emerald-400"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      </div>
                    );
                  })}
                  {runningJobs.map((job) => {
                    const pct = job.maxSteps > 0 ? Math.min(100, Math.round((job.step / job.maxSteps) * 100)) : 0;
                    return (
                      <div
                        key={job.tabId}
                        onClick={() => {
                          onFocusTab(job.tabId);
                          setOpen(false);
                        }}
                        className="p-2.5 rounded-xl bg-slate-950/80 hover:bg-slate-900 border border-emerald-500/35 space-y-2 cursor-pointer transition-colors"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex items-center gap-1.5 min-w-0">
                            <Loader2 className="w-3.5 h-3.5 text-emerald-400 animate-spin shrink-0" />
                            <span className="text-xs font-medium text-slate-100 truncate">{job.name}</span>
                          </div>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onStopJob(job.tabId);
                            }}
                            className="shrink-0 flex items-center gap-1 px-2 py-0.5 rounded-lg bg-rose-600/20 hover:bg-rose-600/40 border border-rose-500/40 text-[10px] font-semibold text-rose-300 cursor-pointer"
                          >
                            <Square className="w-2.5 h-2.5 fill-current" />
                            <span>Stop</span>
                          </button>
                        </div>

                        <div className="space-y-1">
                          <div className="flex justify-between text-[10px] font-mono text-slate-400">
                            <span>Running {job.backendEngine ? `· ${job.backendEngine}` : ''}</span>
                            <span>
                              {job.step}/{job.maxSteps || '?'} ({pct}%)
                            </span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                            <div
                              className="h-full transition-all bg-gradient-to-r from-indigo-500 to-emerald-400"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          ) : activeSubTab === 'history' ? (
            /* Persisted SQLite History Tab */
            <div className="max-h-72 overflow-y-auto space-y-2">
              {finishedHistory.length === 0 ? (
                <div className="py-5 text-center text-[11px] text-slate-500">
                  No completed runs recorded in SQLite yet.
                </div>
              ) : (
                finishedHistory.map((item) => {
                  const pct =
                    item.max_steps > 0 ? Math.min(100, Math.round((item.current_step / item.max_steps) * 100)) : 0;
                  return (
                    <div
                      key={item.run_id}
                      onClick={() => {
                        if (item.has_graph) {
                          onRestoreHistoryRun(item.run_id);
                          setOpen(false);
                        }
                      }}
                      title={item.has_graph ? 'Click to open workflow snapshot & metrics in a new tab' : undefined}
                      className={`p-2.5 rounded-xl bg-slate-950/80 border border-slate-800 space-y-1.5 transition-colors ${
                        item.has_graph ? 'hover:bg-slate-900 hover:border-indigo-500/45 cursor-pointer' : 'hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 min-w-0">
                          {item.status === 'error' ? (
                            <XCircle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                          ) : item.status === 'stopped' ? (
                            <Square className="w-3 h-3 text-amber-400 shrink-0" />
                          ) : (
                            <CheckCircle2 className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                          )}
                          <span className="text-xs font-medium text-slate-100 truncate">
                            {item.workflow_name}
                          </span>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setFilesFilter(item.run_id.slice(0, 8));
                              setActiveSubTab('checkpoints');
                            }}
                            className="p-1 rounded-md hover:bg-emerald-500/20 text-slate-400 hover:text-emerald-300 cursor-pointer"
                            title="View & download checkpoints from this run"
                          >
                            <Download className="w-3.5 h-3.5" />
                          </button>
                          {item.has_graph && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onRestoreHistoryRun(item.run_id);
                                setOpen(false);
                              }}
                              className="p-1 rounded-md hover:bg-indigo-500/20 text-slate-400 hover:text-indigo-300 cursor-pointer"
                              title="Open exact workflow snapshot from this run in a new tab"
                            >
                              <FolderOpen className="w-3.5 h-3.5" />
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onDeleteHistoryRun(item.run_id);
                            }}
                            className="p-1 rounded-md hover:bg-rose-500/20 text-slate-500 hover:text-rose-300 cursor-pointer"
                            title="Delete run from SQLite history"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>

                      <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
                        <span>
                          {item.status} · {item.current_step}/{item.max_steps || '?'} ({pct}%)
                          {item.final_loss != null ? ` · loss ${item.final_loss.toFixed(4)}` : ''}
                        </span>
                        <span className="text-slate-500">{formatTimeAgo(item.created_at)}</span>
                      </div>

                      {item.target_node_id && (
                        <div className="text-[10px] text-indigo-300/80 truncate">
                          Partial run up to: <span className="font-mono">{item.target_node_id}</span>
                        </div>
                      )}
                      {item.error_message && (
                        <div className="text-[10px] text-rose-400/90 truncate" title={item.error_message}>
                          {item.error_message}
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          ) : (
            /* Checkpoints 1-Click Download Tab */
            <div className="space-y-2">
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={filesFilter}
                  onChange={(e) => setFilesFilter(e.target.value)}
                  placeholder={t('settings.filter_files')}
                  className="flex-1 px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 text-[11px] text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-emerald-500/60"
                />
                {filesFilter && (
                  <button
                    type="button"
                    onClick={() => setFilesFilter('')}
                    className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[10px] text-slate-300 cursor-pointer"
                  >
                    Clear
                  </button>
                )}
              </div>
              <div className="space-y-1.5 max-h-72 overflow-y-auto pr-0.5">
              {loadingCkpts && checkpoints.length === 0 ? (
                <div className="text-[11px] text-slate-400 text-center py-6">
                  {t('queue.scanning')}
                </div>
              ) : checkpoints.filter((ck) => {
                  const q = filesFilter.trim().toLowerCase();
                  if (!q) return true;
                  return (
                    ck.filename.toLowerCase().includes(q) ||
                    ck.folder.toLowerCase().includes(q) ||
                    ck.rel_path.toLowerCase().includes(q)
                  );
                }).length === 0 ? (
                <div className="text-[11px] text-slate-500 text-center py-6 px-3">
                  {filesFilter
                    ? `No checkpoints matching "${filesFilter}".`
                    : 'No saved .safetensors checkpoints yet.'}
                </div>
              ) : (
                checkpoints
                  .filter((ck) => {
                    const q = filesFilter.trim().toLowerCase();
                    if (!q) return true;
                    return (
                      ck.filename.toLowerCase().includes(q) ||
                      ck.folder.toLowerCase().includes(q) ||
                      ck.rel_path.toLowerCase().includes(q)
                    );
                  })
                  .map((ck) => {
                    const low = ck.filename.toLowerCase();
                    const ep = low.match(/epoch0*(\d+)/);
                    const st = low.match(/step0*(\d+)/);
                    const stepLabel =
                      ep && st
                        ? `Ep ${ep[1]} · Step ${st[1]}`
                        : st
                          ? `Step ${st[1]}`
                          : ck.kind === 'optimizer_state'
                            ? 'Latest'
                            : ck.kind === 'platos_key'
                              ? 'Key'
                              : 'FINAL';
                    const isFinal = stepLabel === 'FINAL';
                    return (
                  <div
                    key={ck.rel_path}
                    className="p-2.5 rounded-xl bg-slate-900/90 border border-slate-800 flex items-center justify-between gap-2"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[9px] font-mono uppercase shrink-0 ${
                            ck.kind === 'platos_key'
                              ? 'bg-amber-500/20 text-amber-300 border border-amber-400/30'
                              : ck.kind === 'optimizer_state'
                                ? 'bg-slate-700/60 text-slate-300 border border-slate-600'
                                : 'bg-emerald-500/20 text-emerald-300 border border-emerald-400/30'
                          }`}
                        >
                          {ck.kind === 'platos_key' ? 'Key' : ck.kind === 'optimizer_state' ? 'State' : 'LoRA'}
                        </span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[9px] font-mono font-bold shrink-0 border ${
                            isFinal
                              ? 'bg-emerald-500/25 text-emerald-200 border-emerald-400/50'
                              : 'bg-cyan-500/20 text-cyan-200 border-cyan-400/40'
                          }`}
                        >
                          {stepLabel}
                        </span>
                        <span className="text-[11px] font-mono font-semibold text-slate-100 truncate" title={ck.rel_path}>
                          {ck.filename}
                        </span>
                      </div>
                      <div className="text-[10px] font-mono text-slate-500 mt-0.5 flex items-center gap-2 truncate">
                        <span className="truncate">{ck.folder}</span>
                        <span>·</span>
                        <span className="text-slate-300 shrink-0">{ck.size_mb.toFixed(1)} MB</span>
                        <span>·</span>
                        <span className="shrink-0">{formatTimeAgo(ck.modified_at)}</span>
                      </div>
                    </div>
                    <a
                      href={`/api/checkpoints/download?path=${encodeURIComponent(ck.rel_path)}`}
                      download={ck.filename}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-emerald-600/25 hover:bg-emerald-600/45 border border-emerald-500/45 text-[10.5px] font-semibold text-emerald-200 shrink-0 transition-colors"
                      title={`Download ${ck.filename}`}
                    >
                      <Download className="w-3 h-3" />
                      <span>{t('ckpt.download')}</span>
                    </a>
                  </div>
                    );
                  })
              )}
              </div>
            </div>
          )}

          {/* Local SQLite Footer */}
          {dbInfo && (
            <div className="pt-2 border-t border-slate-800/80 flex items-center justify-between text-[10px] text-slate-500 px-1">
              <div className="flex items-center gap-1.5 min-w-0">
                <Database className="w-3 h-3 text-indigo-400 shrink-0" />
                <span className="font-mono truncate" title={dbInfo.path}>
                  SQLite: workspace/latentflow.db
                </span>
              </div>
              <span className="font-mono shrink-0">
                {dbInfo.counts.runs} runs · {dbInfo.size_kb} KB
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
