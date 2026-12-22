import {
  AlertTriangle,
  CheckCircle2,
  ClipboardList,
  Cpu,
  Download,
  FilePlus2,
  FoldVertical,
  FolderOpen,
  LayoutGrid,
  MoreHorizontal,
  Loader2,
  Play,
  Plug,
  Save,
  Settings,
  Sparkles,
  Square,
  UnfoldVertical,
  Upload,
  XCircle,
  type LucideIcon,
} from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useI18n } from '../i18n';
import type { LiveSystemStats } from '../types/graph';
import {
  QueuePopover,
  type DbInfo,
  type PendingQueueItem,
  type PersistedRunItem,
  type QueueJobItem,
} from './QueuePopover';
import { SystemMonitorBar } from './SystemMonitorBar';

export type ValidateButtonState = {
  status: 'idle' | 'validating' | 'valid' | 'warn' | 'error';
  count?: number;
};

type MenuItem = { icon: LucideIcon; label: string; run: () => void; off?: boolean };

interface TopBarProps {
  activeWorkflowName: string;
  onOpenTemplates: () => void;
  onOpenIntegrations: () => void;
  onOpenSettings: () => void;
  onOpenSummary: () => void;
  onOpenArchitect?: () => void;
  architectSummary?: string;
  onOpenFileManager: () => void;
  onOpenSavedWorkflows: () => void;
  systemStats: LiveSystemStats | null;
  queueJobs: QueueJobItem[];
  pendingQueue: PendingQueueItem[];
  runHistory: PersistedRunItem[];
  dbInfo: DbInfo | null;
  onQueueCurrentTab: () => void;
  onCancelPending: (jobId: string) => void;
  onFocusTab: (tabId: string) => void;
  onStopJob: (tabId: string) => void;
  onStopAll?: () => void;
  onClearFinishedJobs: () => void;
  onDeleteHistoryRun: (runId: string) => void;
  onRestoreHistoryRun: (runId: string) => void;
  isRunning: boolean;
  allCollapsed: boolean;
  onToggleCollapseAll: () => void;
  onAddNote: () => void;
  onNewCanvas: () => void;
  onImportJson: (raw: string) => void;
  onExportJson: () => void;
  onValidate: () => void;
  validateState?: ValidateButtonState;
  onStart: () => void;
  onStop: () => void;
  onSaveCheckpoint?: () => void;
  /** Phone layout: the assistant button sits in the bar instead of floating over the content. */
  assistantSlot?: ReactNode;
}

export function TopBar({
  activeWorkflowName,
  onOpenTemplates,
  onOpenIntegrations,
  onOpenSettings,
  onOpenSummary,
  onOpenArchitect,
  architectSummary,
  onOpenFileManager,
  onOpenSavedWorkflows,
  systemStats,
  queueJobs,
  pendingQueue,
  runHistory,
  dbInfo,
  onQueueCurrentTab,
  onCancelPending,
  onFocusTab,
  onStopJob,
  onStopAll,
  onClearFinishedJobs,
  onDeleteHistoryRun,
  onRestoreHistoryRun,
  isRunning,
  allCollapsed,
  onToggleCollapseAll,
  onAddNote,
  onNewCanvas,
  onImportJson,
  onExportJson,
  onValidate,
  validateState = { status: 'idle' },
  onStart,
  onStop,
  onSaveCheckpoint,
  assistantSlot,
}: TopBarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const { t } = useI18n();
  const [version, setVersion] = useState('');
  const [moreOpen, setMoreOpen] = useState(false);
  useEffect(() => {
    const request = new AbortController();
    fetch('/api/health', { signal: request.signal })
      .then((response) => response.ok ? response.json() : null)
      .then((health) => {
        if (typeof health?.version === 'string') setVersion(health.version.trim());
      })
      .catch(() => {});
    return () => request.abort();
  }, []);

  return (
    <header className="relative min-h-14 shrink-0 px-2.5 py-1.5 sm:px-4 bg-[#0d111a]/95 border-b border-slate-800/80 flex flex-nowrap md:flex-wrap xl:flex-nowrap items-center justify-between gap-x-2 gap-y-1 z-40 min-w-0">
      {/* Brand + Studio File Menu */}
      <div className="hidden md:flex items-center gap-2 sm:gap-3 min-w-0 shrink-0">
        <img
          src="/favicon.svg"
          alt="LatentFlow"
          draggable={false}
          className="hidden sm:block w-8 h-8 rounded-xl shadow-lg shadow-indigo-500/25 shrink-0 select-none"
        />
        <div className="hidden min-[1440px]:block">
          <div className="flex items-center gap-2">
            <span className="text-sm font-bold tracking-tight text-white">LatentFlow</span>
            {version && (
              <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 font-medium">
                {version.startsWith('v') ? version : `v${version}`}
              </span>
            )}
          </div>
          <div className="text-[10px] text-slate-400">{t('app.subtitle')}</div>
        </div>

        {/* Quick File Actions */}
        <div className="flex items-center gap-0.5 sm:gap-1 pl-1.5 sm:pl-2 border-l border-slate-800">
          <button
            onClick={onNewCanvas}
            disabled={isRunning}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer disabled:opacity-40"
            title={t('topbar.tip_new_canvas')}
          >
            <FilePlus2 className="w-4 h-4" />
          </button>
          <button
            onClick={() => fileInputRef.current?.click()}
            disabled={isRunning}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer disabled:opacity-40"
            title={t('topbar.tip_import_json')}
          >
            <Upload className="w-4 h-4" />
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (!file) return;
              file.text().then((txt) => onImportJson(txt));
              e.target.value = '';
            }}
          />
          <button
            onClick={onOpenSavedWorkflows}
            className="p-1.5 rounded-lg text-emerald-400 hover:text-emerald-300 hover:bg-slate-800 transition-colors cursor-pointer"
            title={t('topbar.tip_save_workflows')}
          >
            <Save className="w-4 h-4" />
          </button>
          <button
            onClick={onExportJson}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
            title={t('topbar.tip_export_json')}
          >
            <Download className="w-4 h-4" />
          </button>
          <button
            onClick={onToggleCollapseAll}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
            title={allCollapsed ? t('topbar.tip_expand_all') : t('topbar.tip_collapse_all')}
          >
            {allCollapsed ? <UnfoldVertical className="w-4 h-4" /> : <FoldVertical className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Center: Templates Hub, Workflow Recipe & Integrations */}
      <div className="hidden md:flex items-center gap-1.5 sm:gap-2 min-w-0 xl:flex-1 xl:@container xl:justify-center">
        <button
          onClick={onOpenTemplates}
          disabled={isRunning}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-indigo-500/40 text-xs font-medium text-indigo-200 transition-all cursor-pointer disabled:opacity-50 min-w-0 whitespace-nowrap"
          title={activeWorkflowName ? `${t('topbar.tip_templates')} · ${activeWorkflowName}` : t('topbar.tip_templates')}
        >
          <LayoutGrid className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
          <span className="hidden md:max-xl:inline-block @min-[410px]:inline-block min-w-0 truncate">{t('topbar.templates')}</span>
          <span className="hidden @min-[590px]:inline text-[11px] text-slate-400 border-l border-slate-700 pl-2 max-w-[160px] truncate">
            {activeWorkflowName}
          </span>
        </button>

        <button
          onClick={onOpenSummary}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-cyan-500/35 text-xs font-medium text-cyan-200 transition-all cursor-pointer min-w-0"
          title={t('topbar.tip_recipe')}
        >
          <ClipboardList className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
          <span className="hidden @min-[545px]:inline-block truncate min-w-0">{t('topbar.recipe')}</span>
        </button>

        {onOpenArchitect && (
          <button
            onClick={onOpenArchitect}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-pink-950/60 hover:bg-pink-900/70 border border-pink-500/45 text-xs font-semibold text-pink-100 transition-all cursor-pointer min-w-0 shrink-0"
            title={architectSummary ? `${t('arch.modal_title')} — ${architectSummary}` : t('arch.modal_title')}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse shrink-0" />
            <Cpu className="w-3.5 h-3.5 text-pink-400 shrink-0" />
            <span className="hidden @min-[320px]:inline-block truncate min-w-0">
              {architectSummary || 'Architect'}
            </span>
          </button>
        )}

        <button
          onClick={onOpenFileManager}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-amber-500/35 text-xs font-medium text-amber-200 transition-all cursor-pointer min-w-0"
          title={t('topbar.tip_files')}
        >
          <FolderOpen className="w-3.5 h-3.5 text-amber-400 shrink-0" />
          <span className="hidden @min-[545px]:inline-block truncate min-w-0">{t('topbar.files')}</span>
        </button>

        <button
          onClick={onOpenIntegrations}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-xs font-medium text-slate-200 transition-all cursor-pointer min-w-0"
          title={t('topbar.tip_integrations')}
        >
          <Plug className="w-3.5 h-3.5 text-pink-400 shrink-0" />
          <span className="hidden @min-[545px]:inline-block truncate min-w-0">{t('topbar.integrations')}</span>
        </button>
      </div>

      {/* Right: Queue + Live GPU/RAM Monitor + Settings + Validate + Train */}
      <div className="flex min-w-0 max-w-full flex-nowrap md:flex-wrap xl:flex-nowrap xl:shrink-0 items-center gap-1.5 sm:gap-2 max-md:w-full max-md:justify-between max-md:gap-1">
        <QueuePopover
          jobs={queueJobs}
          pendingQueue={pendingQueue}
          runHistory={runHistory}
          dbInfo={dbInfo}
          onQueueCurrentTab={onQueueCurrentTab}
          onCancelPending={onCancelPending}
          onFocusTab={onFocusTab}
          onStopJob={onStopJob}
          onStopAll={onStopAll}
          onClearFinished={onClearFinishedJobs}
          onDeleteHistoryRun={onDeleteHistoryRun}
          onRestoreHistoryRun={onRestoreHistoryRun}
        />
        <div className="max-w-full shrink-0">
          <SystemMonitorBar stats={systemStats} />
        </div>

        <button
          onClick={onOpenSettings}
          className="hidden md:flex items-center gap-1 p-1.5 sm:px-2 sm:py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-xs font-medium text-slate-300 hover:text-white transition-colors cursor-pointer"
          title={t('topbar.tip_settings')}
          aria-label={t('topbar.settings')}
        >
          <Settings className="w-3.5 h-3.5 text-slate-300" />
        </button>

        <button
          onClick={onValidate}
          disabled={validateState.status === 'validating'}
          className={`hidden md:flex items-center gap-1.5 px-2 sm:px-2.5 py-1.5 rounded-xl border text-xs font-medium transition-all cursor-pointer active:scale-95 disabled:opacity-70 ${
            validateState.status === 'validating'
              ? 'bg-sky-500/20 border-sky-400/60 text-sky-200'
              : validateState.status === 'valid'
                ? 'bg-emerald-500/20 hover:bg-emerald-500/30 border-emerald-400/60 text-emerald-200 shadow-sm shadow-emerald-500/20'
                : validateState.status === 'warn'
                  ? 'bg-amber-500/20 hover:bg-amber-500/30 border-amber-400/60 text-amber-200 shadow-sm shadow-amber-500/20'
                  : validateState.status === 'error'
                    ? 'bg-rose-500/20 hover:bg-rose-500/30 border-rose-400/60 text-rose-200 shadow-sm shadow-rose-500/20'
                    : 'bg-slate-900 hover:bg-slate-800 border-slate-700/80 text-slate-200'
          }`}
          title={
            validateState.status === 'valid'
              ? t('topbar.tip_validated')
              : validateState.status === 'warn'
                ? t('topbar.tip_warn', { count: validateState.count ?? 0 })
                : validateState.status === 'error'
                  ? t('topbar.tip_invalid', { count: validateState.count ?? 0 })
                  : t('topbar.tip_validate')
          }
        >
          {validateState.status === 'validating' ? (
            <>
              <Loader2 className="w-3.5 h-3.5 text-sky-300 animate-spin" />
              <span className="hidden md:inline">{t('topbar.checking')}</span>
            </>
          ) : validateState.status === 'valid' ? (
            <>
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
              <span className="hidden md:inline">{t('topbar.valid')}</span>
            </>
          ) : validateState.status === 'warn' ? (
            <>
              <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
              <span className="hidden md:inline">{t('topbar.warn_count', { count: validateState.count ?? 0 })}</span>
            </>
          ) : validateState.status === 'error' ? (
            <>
              <XCircle className="w-3.5 h-3.5 text-rose-400" />
              <span className="hidden md:inline">
                {validateState.count ? t('topbar.issue_count', { count: validateState.count }) : t('topbar.invalid')}
              </span>
            </>
          ) : (
            <>
              <CheckCircle2 className="w-3.5 h-3.5 text-sky-400" />
              <span className="hidden md:inline">{t('topbar.validate')}</span>
            </>
          )}
        </button>

        {!isRunning ? (
          <button
            onClick={onStart}
            className="flex items-center gap-1.5 px-2.5 sm:px-3.5 py-1.5 rounded-xl bg-gradient-to-r from-indigo-500 to-cyan-500 hover:from-indigo-400 hover:to-cyan-400 text-xs font-semibold text-white shadow-lg shadow-indigo-500/25 transition-all cursor-pointer"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>{t('topbar.train')}</span>
          </button>
        ) : (
          <div className="flex items-center gap-1.5">
            {onSaveCheckpoint && (
              <button
                onClick={onSaveCheckpoint}
                className="flex items-center gap-1.5 px-2 sm:px-2.5 py-1.5 rounded-xl bg-emerald-600/25 hover:bg-emerald-600/45 border border-emerald-500/45 text-xs font-semibold text-emerald-200 transition-all cursor-pointer"
                title={t('topbar.tip_save_ckpt')}
              >
                <Download className="w-3.5 h-3.5" />
                <span className="hidden md:inline">{t('topbar.save_ckpt')}</span>
              </button>
            )}
            <button
              onClick={onStop}
              className="flex items-center gap-1.5 px-2.5 sm:px-3.5 py-1.5 rounded-xl bg-rose-600 hover:bg-rose-500 text-xs font-semibold text-white shadow-lg shadow-rose-500/25 transition-all cursor-pointer"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              <span>{t('topbar.stop')}</span>
            </button>
          </div>
        )}
        {assistantSlot}
        <div className="relative md:hidden">
          <button
            type="button"
            onClick={() => setMoreOpen((v) => !v)}
            aria-label={t('topbar.more')}
            aria-expanded={moreOpen}
            className="flex items-center p-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700/80 text-slate-300"
          >
            <MoreHorizontal className="w-4 h-4" />
          </button>
          {moreOpen && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setMoreOpen(false)} />
              <div role="menu" className="fixed right-2 top-12 z-50 w-56 max-h-[calc(100dvh-4rem)] overflow-y-auto rounded-xl border border-slate-700 bg-[#0e131f] p-1.5 text-xs shadow-2xl">
                {([
                  { icon: CheckCircle2, label: t('topbar.validate'), run: onValidate },
                  { icon: LayoutGrid, label: t('topbar.templates'), run: onOpenTemplates, off: isRunning },
                  { icon: ClipboardList, label: t('topbar.recipe'), run: onOpenSummary },
                  { icon: FolderOpen, label: t('topbar.files'), run: onOpenFileManager },
                  { icon: Save, label: t('topbar.saved_workflows'), run: onOpenSavedWorkflows },
                  { icon: FilePlus2, label: t('topbar.new_canvas'), run: onNewCanvas, off: isRunning },
                  { icon: Upload, label: t('topbar.import_json'), run: () => fileInputRef.current?.click(), off: isRunning },
                  { icon: Download, label: t('topbar.export_json'), run: onExportJson },
                  { icon: allCollapsed ? UnfoldVertical : FoldVertical, label: t(allCollapsed ? 'topbar.expand_all' : 'topbar.collapse_all'), run: onToggleCollapseAll },
                  { icon: Plug, label: t('topbar.integrations'), run: onOpenIntegrations },
                  { icon: Settings, label: t('topbar.settings'), run: onOpenSettings },
                ] as MenuItem[]).map(({ icon: Icon, label, run, off }) => (
                  <button
                    key={label}
                    type="button"
                    role="menuitem"
                    disabled={off}
                    onClick={() => { setMoreOpen(false); run(); }}
                    className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-slate-200 hover:bg-slate-800 disabled:opacity-40"
                  >
                    <Icon className="w-4 h-4 shrink-0 text-slate-400" />
                    <span className="truncate">{label}</span>
                  </button>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
