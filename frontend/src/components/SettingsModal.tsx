import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Coffee,
  Copy,
  Cpu,
  ExternalLink,
  FolderOpen,
  HardDrive,
  Heart,
  Palette,
  RefreshCw,
  RotateCcw,
  Search,
  Settings,
  Sliders,
  Sparkles,
  Trash2,
  Wallet,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ACCENT_META,
  THEME_META,
  type AnimationMode,
  type CanvasBgVariant,
  type DefaultNodeState,
  type NewTabStart,
  type EdgeStyleMode,
  type NodeVisualMode,
  type StudioAccent,
  type StudioSettings,
  type StudioTheme,
} from '../hooks/useStudioSettings';
import { LOCALE_OPTIONS, useI18n } from '../i18n';
import { AssistantSettingsSection } from './assistant/AssistantSettingsSection';
import { ModelFileMapSection } from './ModelFileMapSection';
import { ExtraPackagesSection } from './ExtraPackages';
import { ModelLocationsSection } from './ModelLocationsSection';

interface StorageFileItem {
  filename: string;
  rel_path: string;
  folder: string;
  category: string;
  model_group?: string;
  shared_with?: string[];
  size_bytes: number;
  size_mb: number;
  modified_at: number;
}

interface StorageOverview {
  disk: {
    total_gb: number;
    used_gb: number;
    free_gb: number;
    workspace_gb: number;
  };
  categories_mb: Record<string, number>;
  model_groups?: Array<{ name: string; size_mb: number }>;
  files: StorageFileItem[];
  total_files: number;
}

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  settings: StudioSettings;
  onUpdate: (patch: Partial<StudioSettings>) => void;
  onReset: () => void;
  onStorageChanged?: () => void;
}

type SettingsTab = 'appearance' | 'workflow' | 'assistant' | 'storage' | 'locations' | 'about';

function formatSize(mb: number): string {
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  if (mb >= 10) return `${mb.toFixed(1)} MB`;
  return `${mb.toFixed(2)} MB`;
}

export function SettingsModal({
  open,
  onClose,
  settings,
  onUpdate,
  onReset,
  onStorageChanged,
}: SettingsModalProps) {
  const { locale, setLocale, t } = useI18n();
  const [tab, setTab] = useState<SettingsTab>('appearance');
  const [storage, setStorage] = useState<StorageOverview | null>(null);
  const [loadingStorage, setLoadingStorage] = useState(false);
  const [catFilter, setCatFilter] = useState<string>('all');
  const [modelFilter, setModelFilter] = useState<string>('all');
  const [groupByModel, setGroupByModel] = useState<boolean>(true);
  const [storageQuery, setStorageQuery] = useState('');
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [confirmDeleteGroup, setConfirmDeleteGroup] = useState<string | null>(null);
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});
  const [deletingPath, setDeletingPath] = useState<string | null>(null);
  const [deletingGroup, setDeletingGroup] = useState<string | null>(null);
  const [clearingCache, setClearingCache] = useState(false);
  const [storageNotice, setStorageNotice] = useState<string | null>(null);
  const [copiedWallet, setCopiedWallet] = useState<string | null>(null);

  const CRYPTO_WALLETS = [
    { id: 'btc', label: 'Bitcoin (BTC)', color: 'text-amber-300', address: 'bc1ppt8fvqmrz608dthgualt77d8hv3w92sd9383j5l8f4lm8yvmy2mqcnwnvx' },
    { id: 'eth', label: 'Ethereum (ETH)', color: 'text-sky-300', address: '0x98f829ba4a36c2ceabd4e9a5ea797b2ff4ff37be' },
    { id: 'sol', label: 'Solana (SOL)', color: 'text-emerald-300', address: '8FDUk9syzVoyzPgJNHHwtsLv3iyUvRNvAoGTxR8cFWGN' },
  ];

  const handleCopyWallet = async (id: string, addr: string) => {
    try {
      await navigator.clipboard.writeText(addr);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = addr;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    setCopiedWallet(id);
    setTimeout(() => setCopiedWallet(null), 1800);
  };

  const fetchStorage = useCallback(async () => {
    setLoadingStorage(true);
    try {
      const res = await fetch('/api/storage');
      if (res.ok) {
        const data = (await res.json()) as StorageOverview;
        setStorage(data);
      }
    } catch {
      // ignore offline
    } finally {
      setLoadingStorage(false);
    }
  }, []);

  useEffect(() => {
    if (open && tab === 'storage') {
      fetchStorage();
    }
  }, [open, tab, fetchStorage]);

  const filteredFiles = useMemo(() => {
    if (!storage) return [];
    const q = storageQuery.trim().toLowerCase();
    return storage.files.filter((f) => {
      if (catFilter !== 'all' && f.category !== catFilter) return false;
      const mg = f.model_group || 'Other';
      if (modelFilter !== 'all' && mg !== modelFilter) return false;
      if (
        q &&
        !f.filename.toLowerCase().includes(q) &&
        !f.rel_path.toLowerCase().includes(q) &&
        !mg.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [storage, catFilter, modelFilter, storageQuery]);

  const groupedByModel = useMemo(() => {
    const map = new Map<string, { name: string; totalMb: number; files: StorageFileItem[] }>();
    for (const f of filteredFiles) {
      const name = f.model_group || 'Other';
      const entry = map.get(name) || { name, totalMb: 0, files: [] };
      entry.totalMb += f.size_mb;
      entry.files.push(f);
      map.set(name, entry);
    }
    return Array.from(map.values()).sort((a, b) => b.totalMb - a.totalMb);
  }, [filteredFiles]);

  if (!open) return null;

  const handleDeleteGroup = async (groupName: string, files: StorageFileItem[]) => {
    setDeletingGroup(groupName);
    try {
      const res = await fetch('/api/storage/delete-batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ paths: files.map((f) => f.rel_path) }),
      });
      if (res.ok) {
        const data = await res.json();
        setStorageNotice(
          `Deleted ${data.deleted_files || files.length} files in "${groupName}" (freed ${formatSize(data.freed_mb || 0)})`,
        );
        setConfirmDeleteGroup(null);
        await fetchStorage();
        onStorageChanged?.();
        setTimeout(() => setStorageNotice(null), 4000);
      }
    } finally {
      setDeletingGroup(null);
    }
  };

  const handleDeleteFile = async (relPath: string) => {
    setDeletingPath(relPath);
    try {
      const res = await fetch(`/api/storage/file?path=${encodeURIComponent(relPath)}`, { method: 'DELETE' });
      if (res.ok) {
        const data = await res.json();
        setStorageNotice(`Deleted ${relPath.split('/').pop()} (freed ${formatSize(data.freed_mb || 0)})`);
        setConfirmDelete(null);
        await fetchStorage();
        onStorageChanged?.();
        setTimeout(() => setStorageNotice(null), 3500);
      }
    } finally {
      setDeletingPath(null);
    }
  };

  const handleClearCache = async () => {
    setClearingCache(true);
    try {
      const res = await fetch('/api/storage/clear-cache', { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        setStorageNotice(`Cleared ${data.deleted_files || 0} cache files (${formatSize(data.freed_mb || 0)} freed)`);
        await fetchStorage();
        setTimeout(() => setStorageNotice(null), 3500);
      }
    } finally {
      setClearingCache(false);
    }
  };

  const navItems: { id: SettingsTab; label: string; icon: typeof Palette }[] = [
    { id: 'appearance', label: t('settings.tab.appearance'), icon: Palette },
    { id: 'workflow', label: t('settings.tab.workflow'), icon: Sliders },
    { id: 'assistant', label: t('assistant.title'), icon: Sparkles },
    { id: 'storage', label: t('settings.tab.storage'), icon: HardDrive },
    { id: 'locations', label: t('settings.tab.locations'), icon: FolderOpen },
    { id: 'about', label: t('settings.tab.about'), icon: Heart },
  ];

  const diskUsedPct =
    storage && storage.disk.total_gb > 0
      ? Math.min(100, Math.round((storage.disk.used_gb / storage.disk.total_gb) * 100))
      : 0;

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/75 backdrop-blur-sm flex items-center justify-center p-2 sm:p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={t('menu.studio_settings')}
    >
      <div
        className="w-full max-w-4xl max-h-[90vh] rounded-2xl bg-[#0d111a] border border-slate-700/80 shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 sm:px-5 py-3.5 border-b border-slate-800 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-xl bg-indigo-500/20 border border-indigo-400/30 flex items-center justify-center shrink-0">
              <Settings className="w-4 h-4 text-indigo-300" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-slate-100 truncate">{t('settings.title')}</h2>
              <p className="text-[11px] text-slate-400 truncate">
                {t('settings.subtitle')}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={onReset}
              className="hidden sm:inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 border border-slate-700 text-[11px] text-slate-300 cursor-pointer"
              title={t('menu.reset_ui_preferences_to_defaults')}
            >
              <RotateCcw className="w-3 h-3" />
              <span>{t('settings.reset')}</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
              aria-label={t('menu.close_settings')}
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Body: Responsive Sidebar -> Horizontal Tabs on small viewports */}
        <div className="flex flex-col md:flex-row flex-1 min-h-0 overflow-hidden">
          <nav className="md:w-48 shrink-0 border-b md:border-b-0 md:border-r border-slate-800/80 p-2 flex md:flex-col gap-1 overflow-x-auto bg-slate-950/40">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setTab(item.id)}
                  className={`flex items-center gap-2 px-3 py-2 rounded-xl text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                    active
                      ? 'bg-indigo-600/25 text-indigo-200 border border-indigo-500/40'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Main Tab Content */}
          <div className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-5 min-w-0">
            {tab === 'appearance' && (
              <>
                <section className="space-y-2.5">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">{t('settings.theme')}</h3>
                    <p className="text-[11px] text-slate-500">{t('settings.theme_desc')}</p>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    {(Object.keys(THEME_META) as StudioTheme[]).map((key) => {
                      const meta = THEME_META[key];
                      const active = settings.theme === key;
                      return (
                        <button
                          key={key}
                          type="button"
                          onClick={() => onUpdate({ theme: key })}
                          className={`p-3 rounded-xl border text-left flex items-center gap-3 transition-colors cursor-pointer ${
                            active
                              ? 'bg-indigo-500/15 border-indigo-400/60'
                              : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
                          }`}
                        >
                          <span
                            className="w-8 h-8 rounded-lg border border-slate-600/70 shrink-0 shadow-inner"
                            style={{ backgroundColor: meta.bg }}
                          />
                          <div className="min-w-0 flex-1">
                            <div className="text-xs font-semibold text-slate-100 flex items-center justify-between gap-2">
                              <span className="truncate">{meta.label}</span>
                              {active && <Check className="w-3.5 h-3.5 text-indigo-400 shrink-0" />}
                            </div>
                            <div className="text-[10.5px] text-slate-400 truncate">{meta.desc}</div>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </section>

                <section className="space-y-2.5">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">{t('settings.accent')}</h3>
                    <p className="text-[11px] text-slate-500">{t('settings.accent_desc')}</p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {(Object.keys(ACCENT_META) as StudioAccent[]).map((key) => {
                      const meta = ACCENT_META[key];
                      const active = settings.accent === key;
                      return (
                        <button
                          key={key}
                          type="button"
                          onClick={() => onUpdate({ accent: key })}
                          className={`flex items-center gap-2 px-3 py-1.5 rounded-xl border text-xs font-medium cursor-pointer transition-colors ${
                            active
                              ? 'bg-slate-800 border-slate-500 text-white'
                              : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          <span className="w-3.5 h-3.5 rounded-full shrink-0" style={{ backgroundColor: meta.hex }} />
                          <span>{meta.label}</span>
                        </button>
                      );
                    })}
                  </div>
                </section>

                <section className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div className="space-y-2">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">{t('settings.grid')}</h3>
                    <div className="grid grid-cols-2 gap-1.5">
                      {(['dots', 'grid', 'cross', 'none'] as CanvasBgVariant[]).map((bg) => (
                        <button
                          key={bg}
                          type="button"
                          onClick={() => onUpdate({ canvasBg: bg })}
                          className={`px-2.5 py-1.5 rounded-lg border text-xs capitalize cursor-pointer ${
                            settings.canvasBg === bg
                              ? 'bg-indigo-600/25 border-indigo-400/60 text-indigo-100'
                              : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {bg}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-2">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">{t('settings.language')}</h3>
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
                      {LOCALE_OPTIONS.map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => setLocale(opt.id)}
                          className={`px-2.5 py-1.5 rounded-lg border text-xs cursor-pointer transition-colors ${
                            locale === opt.id
                              ? 'bg-indigo-600/25 border-indigo-400/60 text-indigo-100 font-semibold'
                              : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200'
                          }`}
                          title={opt.label}
                        >
                          {opt.native}
                        </button>
                      ))}
                    </div>
                  </div>
                </section>
              </>
            )}

            {tab === 'assistant' && <AssistantSettingsSection />}

            {tab === 'locations' && (
              <>
                <ModelLocationsSection />
                <ModelFileMapSection />
                <ExtraPackagesSection />
              </>
            )}

            {tab === 'workflow' && (
              <>
                <section className="space-y-2.5">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                      {t('settings.node_state')}
                    </h3>
                    <p className="text-[11px] text-slate-500">
                      {t('settings.node_state_desc')}
                    </p>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    {(
                      [
                        { id: 'expanded', title: t('settings.node_state.expanded'), desc: t('settings.node_state.expanded_desc') },
                        { id: 'collapsed', title: t('settings.node_state.collapsed'), desc: t('settings.node_state.collapsed_desc') },
                        { id: 'auto', title: t('settings.node_state.auto'), desc: t('settings.node_state.auto_desc') },
                      ] as { id: DefaultNodeState; title: string; desc: string }[]
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => onUpdate({ defaultNodeState: opt.id })}
                        className={`p-3 rounded-xl border text-left cursor-pointer transition-colors ${
                          settings.defaultNodeState === opt.id
                            ? 'bg-indigo-500/15 border-indigo-400/60'
                            : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
                        }`}
                      >
                        <div className="text-xs font-semibold text-slate-100">{opt.title}</div>
                        <div className="text-[10.5px] text-slate-400 mt-0.5">{opt.desc}</div>
                      </button>
                    ))}
                  </div>
                </section>

                <section className="space-y-2.5">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">{t('settings.inspector')}</h3>
                  <div className="grid grid-cols-2 gap-2">
                    {(['side', 'modal'] as const).map(mode => (
                      <button key={mode} type="button" aria-pressed={settings.inspectorMode === mode}
                        onClick={() => onUpdate({ inspectorMode: mode })}
                        className="p-3 rounded-xl text-left text-xs font-semibold text-slate-100 border border-slate-800 bg-slate-900/70 hover:border-slate-700 aria-pressed:bg-indigo-500/15 aria-pressed:border-indigo-400/60">
                        {t(`settings.inspector.${mode}`)}
                      </button>
                    ))}
                  </div>
                </section>

                <section className="space-y-2.5">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">{t('settings.new_tab')}</h3>
                    <p className="text-[11px] text-slate-500">{t('settings.new_tab_desc')}</p>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {(
                      [
                        { id: 'starter', title: t('settings.new_tab.starter'), desc: t('settings.new_tab.starter_desc') },
                        { id: 'empty', title: t('settings.new_tab.empty'), desc: t('settings.new_tab.empty_desc') },
                      ] as { id: NewTabStart; title: string; desc: string }[]
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => onUpdate({ newTabStart: opt.id })}
                        className={`p-3 rounded-xl border text-left cursor-pointer transition-colors ${
                          settings.newTabStart === opt.id
                            ? 'bg-indigo-500/15 border-indigo-400/60'
                            : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
                        }`}
                      >
                        <div className="text-xs font-semibold text-slate-100">{opt.title}</div>
                        <div className="text-[10.5px] text-slate-400 mt-0.5">{opt.desc}</div>
                      </button>
                    ))}
                  </div>
                </section>

                <section className="space-y-2.5">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                      {t('settings.animations')}
                    </h3>
                    <p className="text-[11px] text-slate-500">
                      {t('settings.animations_desc')}
                    </p>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    {(
                      [
                        { id: 'full', title: t('settings.anim.full'), desc: t('settings.anim.full_desc') },
                        { id: 'subtle', title: t('settings.anim.subtle'), desc: t('settings.anim.subtle_desc') },
                        { id: 'off', title: t('settings.anim.off'), desc: t('settings.anim.off_desc') },
                      ] as { id: AnimationMode; title: string; desc: string }[]
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => onUpdate({ animationMode: opt.id })}
                        className={`p-3 rounded-xl border text-left cursor-pointer transition-colors ${
                          settings.animationMode === opt.id
                            ? 'bg-emerald-500/15 border-emerald-400/60'
                            : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
                        }`}
                      >
                        <div className="text-xs font-semibold text-slate-100">{opt.title}</div>
                        <div className="text-[10.5px] text-slate-400 mt-0.5">{opt.desc}</div>
                      </button>
                    ))}
                  </div>
                </section>

                <section className="space-y-2.5">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">{t('settings.edge_style')}</h3>
                  <div className="grid grid-cols-3 gap-2">
                    {(
                      [
                        { id: 'bezier', label: t('settings.edge.bezier') },
                        { id: 'smoothstep', label: t('settings.edge.smoothstep') },
                        { id: 'straight', label: t('settings.edge.straight') },
                      ] as { id: EdgeStyleMode; label: string }[]
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => onUpdate({ edgeStyle: opt.id })}
                        className={`px-3 py-2 rounded-xl border text-xs font-medium cursor-pointer ${
                          settings.edgeStyle === opt.id
                            ? 'bg-indigo-600/25 border-indigo-400/60 text-indigo-100'
                            : 'bg-slate-900/60 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </section>

                <section className="space-y-2.5">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                      {t('settings.visuals')}
                    </h3>
                    <p className="text-[11px] text-slate-500">
                      {t('settings.visuals_desc')}
                    </p>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    {(
                      [
                        { id: 'artwork', title: t('settings.visuals.artwork'), desc: t('settings.visuals.artwork_desc') },
                        { id: 'reactive_3d', title: t('settings.visuals.reactive_3d'), desc: t('settings.visuals.reactive_3d_desc') },
                        { id: 'off', title: t('settings.visuals.off'), desc: t('settings.visuals.off_desc') },
                      ] as { id: NodeVisualMode; title: string; desc: string }[]
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() =>
                          onUpdate({
                            nodeVisualMode: opt.id,
                            showNodeArtwork: opt.id !== 'off',
                          })
                        }
                        className={`p-3 rounded-xl border text-left cursor-pointer transition-colors ${
                          settings.nodeVisualMode === opt.id
                            ? 'bg-cyan-500/15 border-cyan-400/60'
                            : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
                        }`}
                      >
                        <div className="text-xs font-semibold text-slate-100">{opt.title}</div>
                        <div className="text-[10.5px] text-slate-400 mt-0.5">{opt.desc}</div>
                      </button>
                    ))}
                  </div>
                </section>

                <section className="space-y-2">
                  <label className="flex items-center justify-between p-3 rounded-xl bg-slate-900/70 border border-slate-800 cursor-pointer">
                    <div>
                      <div className="text-xs font-semibold text-slate-100">{t('settings.show_minimap')}</div>
                      <div className="text-[10.5px] text-slate-400">{t('settings.show_minimap_desc')}</div>
                    </div>
                    <input
                      type="checkbox"
                      checked={settings.showMinimap}
                      onChange={(e) => onUpdate({ showMinimap: e.target.checked })}
                      className="w-4 h-4 accent-indigo-500 cursor-pointer"
                    />
                  </label>
                </section>
              </>
            )}

            {tab === 'storage' && (
              <div className="space-y-4">
                {/* Disk Usage Card */}
                <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <HardDrive className="w-4 h-4 text-cyan-400" />
                      <span className="text-xs font-bold text-slate-100">{t('settings.storage_title')}</span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={handleClearCache}
                        disabled={clearingCache}
                        className="px-2.5 py-1 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/35 text-[11px] font-medium text-amber-200 cursor-pointer disabled:opacity-50"
                      >
                        {clearingCache ? t('settings.clearing') : t('settings.clear_cache')}
                      </button>
                      <button
                        type="button"
                        onClick={fetchStorage}
                        className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
                        title={t('menu.refresh_disk_usage')}
                      >
                        <RefreshCw className={`w-3.5 h-3.5 ${loadingStorage ? 'animate-spin' : ''}`} />
                      </button>
                    </div>
                  </div>

                  {storage && (
                    <>
                      <div className="h-2 rounded-full bg-slate-950 overflow-hidden border border-slate-800">
                        <div
                          className={`h-full transition-all ${
                            diskUsedPct > 88 ? 'bg-rose-500' : diskUsedPct > 70 ? 'bg-amber-500' : 'bg-cyan-500'
                          }`}
                          style={{ width: `${diskUsedPct}%` }}
                        />
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
                        <span>
                          {t('settings.workspace')} <strong className="text-slate-100">{storage.disk.workspace_gb.toFixed(2)} GB</strong>
                        </span>
                        <span>
                          {t('settings.free')} <strong className="text-emerald-300">{storage.disk.free_gb.toFixed(1)} GB</strong> /{' '}
                          {storage.disk.total_gb.toFixed(1)} GB ({diskUsedPct}%)
                        </span>
                      </div>
                    </>
                  )}
                </div>

                {storageNotice && (
                  <div className="px-3 py-2 rounded-xl bg-emerald-500/15 border border-emerald-500/40 text-xs text-emerald-200">
                    {storageNotice}
                  </div>
                )}

                {/* Clean 2-Row Toolbar: Search + View Mode, then Category + Model Filter */}
                <div className="space-y-2.5 p-3 rounded-xl bg-slate-950/60 border border-slate-800/80">
                  {/* Row 1: Search Input + By Model / Flat Switch */}
                  <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
                    <div className="relative flex-1">
                      <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                      <input
                        type="text"
                        value={storageQuery}
                        onChange={(e) => setStorageQuery(e.target.value)}
                        placeholder={t('settings.filter_files')}
                        className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500/60"
                      />
                    </div>
                    <div className="flex items-center p-0.5 rounded-lg bg-slate-900 border border-slate-800 text-[11px] shrink-0 self-end sm:self-auto">
                      <button
                        type="button"
                        onClick={() => setGroupByModel(true)}
                        className={`px-2.5 py-1 rounded-md font-semibold cursor-pointer whitespace-nowrap ${
                          groupByModel ? 'bg-indigo-600/30 text-indigo-200' : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {t('settings.by_model')}
                      </button>
                      <button
                        type="button"
                        onClick={() => setGroupByModel(false)}
                        className={`px-2.5 py-1 rounded-md font-semibold cursor-pointer whitespace-nowrap ${
                          !groupByModel ? 'bg-indigo-600/30 text-indigo-200' : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {t('settings.flat')}
                      </button>
                    </div>
                  </div>

                  {/* Row 2: Category Filters */}
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 mr-1">
                      {t('settings.type')}
                    </span>
                    {[
                      { id: 'all', label: 'All' },
                      { id: 'models', label: 'Models' },
                      { id: 'runs', label: 'Runs / LoRAs' },
                      { id: 'cache', label: 'Cache' },
                      { id: 'platos_keys', label: "Plato's Keys" },
                    ].map((c) => (
                      <button
                        key={c.id}
                        type="button"
                        onClick={() => setCatFilter(c.id)}
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-medium cursor-pointer border whitespace-nowrap ${
                          catFilter === c.id
                            ? 'bg-cyan-500/20 border-cyan-400/50 text-cyan-200'
                            : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {c.label}
                        {storage && c.id !== 'all' && (storage.categories_mb[c.id] || 0) > 0
                          ? ` (${formatSize(storage.categories_mb[c.id])})`
                          : ''}
                      </button>
                    ))}
                  </div>

                  {/* Row 3: Model Family Pills */}
                  {storage?.model_groups && storage.model_groups.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 pt-1.5 border-t border-slate-800/70">
                      <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 mr-1">
                        {t('settings.model')}
                      </span>
                      <button
                        type="button"
                        onClick={() => setModelFilter('all')}
                        className={`px-2 py-0.5 rounded-md text-[10.5px] font-medium cursor-pointer border whitespace-nowrap ${
                          modelFilter === 'all'
                            ? 'bg-indigo-500/25 border-indigo-400/55 text-indigo-100'
                            : 'bg-slate-900/80 border-slate-800 text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {t('settings.all_models')}
                      </button>
                      {storage.model_groups.map((mg) => (
                        <button
                          key={mg.name}
                          type="button"
                          onClick={() => setModelFilter(modelFilter === mg.name ? 'all' : mg.name)}
                          className={`px-2 py-0.5 rounded-md text-[10.5px] font-medium cursor-pointer border whitespace-nowrap ${
                            modelFilter === mg.name
                              ? 'bg-indigo-500/25 border-indigo-400/55 text-indigo-100'
                              : 'bg-slate-900/80 border-slate-800 text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {mg.name} <span className="font-mono opacity-80">({formatSize(mg.size_mb)})</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                {/* Files list (Grouped by Model OR Flat) */}
                <div className="space-y-2 max-h-72 overflow-y-auto pr-0.5">
                  {loadingStorage && !storage ? (
                    <div className="py-8 text-center text-xs text-slate-400">{t('settings.scanning')}</div>
                  ) : filteredFiles.length === 0 ? (
                    <div className="py-8 text-center text-xs text-slate-500">
                      {t('settings.no_files')}
                    </div>
                  ) : groupByModel ? (
                    groupedByModel.map((grp) => {
                      const isConfirmingGrp = confirmDeleteGroup === grp.name;
                      const isGrpCollapsed = Boolean(collapsedGroups[grp.name]);
                      const sharedFiles = grp.files.filter((f) => (f.shared_with?.length || 0) > 0);
                      const exclusiveFiles = grp.files.filter((f) => (f.shared_with?.length || 0) === 0);
                      const sharedTargets = Array.from(
                        new Set(sharedFiles.flatMap((f) => f.shared_with || [])),
                      );
                      const exclusiveMb = exclusiveFiles.reduce((acc, f) => acc + f.size_mb, 0);

                      return (
                        <div
                          key={grp.name}
                          className="rounded-xl bg-slate-900/75 border border-slate-800 overflow-hidden"
                        >
                          <div className="px-3 py-2 bg-slate-950/70 border-b border-slate-800/80 flex flex-wrap items-center justify-between gap-2">
                            <button
                              type="button"
                              onClick={() =>
                                setCollapsedGroups((prev) => ({ ...prev, [grp.name]: !prev[grp.name] }))
                              }
                              className="flex items-center gap-2 min-w-0 cursor-pointer text-left hover:opacity-90"
                              title={isGrpCollapsed ? t('menu.expand_model_files') : 'Collapse model files'}
                            >
                              {isGrpCollapsed ? (
                                <ChevronRight className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                              ) : (
                                <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                              )}
                              <span className="text-xs font-bold text-indigo-200 truncate">{grp.name}</span>
                              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 whitespace-nowrap">
                                {grp.files.length} {grp.files.length === 1 ? 'file' : 'files'} · {formatSize(grp.totalMb)}
                              </span>
                              {sharedFiles.length > 0 && (
                                <span
                                  className="inline-flex items-center gap-1 text-[9.5px] font-medium px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-500/35 text-amber-300 whitespace-nowrap"
                                  title={`Shared dependencies used by: ${sharedTargets.join(', ')}`}
                                >
                                  <AlertTriangle className="w-2.5 h-2.5" />
                                  <span>{sharedFiles.length} shared</span>
                                </span>
                              )}
                            </button>
                            <div className="flex flex-wrap items-center gap-1 shrink-0">
                              {isConfirmingGrp ? (
                                <>
                                  {sharedFiles.length > 0 && exclusiveFiles.length > 0 && (
                                    <button
                                      type="button"
                                      disabled={deletingGroup === grp.name}
                                      onClick={() => handleDeleteGroup(`${grp.name} (exclusive)`, exclusiveFiles)}
                                      className="px-2 py-1 rounded-lg bg-amber-600 hover:bg-amber-500 text-[10px] font-semibold text-white cursor-pointer"
                                      title={t('menu.delete_only_files_exclusive_to_this_model_and_keep_shared_te_vae_files')}
                                    >
                                      Keep Shared ({formatSize(exclusiveMb)})
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    disabled={deletingGroup === grp.name}
                                    onClick={() => handleDeleteGroup(grp.name, grp.files)}
                                    className="px-2 py-1 rounded-lg bg-rose-600 hover:bg-rose-500 text-[10px] font-semibold text-white cursor-pointer"
                                  >
                                    {deletingGroup === grp.name
                                      ? 'Deleting...'
                                      : sharedFiles.length > 0
                                        ? `Delete All incl. Shared (${formatSize(grp.totalMb)})`
                                        : `Confirm Delete (${formatSize(grp.totalMb)})`}
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => setConfirmDeleteGroup(null)}
                                    className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[10px] text-slate-300 cursor-pointer"
                                  >
                                    {t('menu.cancel')}
                                  </button>
                                </>
                              ) : (
                                <button
                                  type="button"
                                  onClick={() => setConfirmDeleteGroup(grp.name)}
                                  className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-rose-500/15 hover:bg-rose-500/30 border border-rose-500/35 text-[10.5px] font-semibold text-rose-200 cursor-pointer"
                                  title={`Delete all ${grp.files.length} files for ${grp.name}`}
                                >
                                  <Trash2 className="w-3 h-3" />
                                  <span>{t('settings.delete_group')}</span>
                                </button>
                              )}
                            </div>
                          </div>

                          {isConfirmingGrp && sharedFiles.length > 0 && (
                            <div className="px-3 py-2 bg-amber-500/12 border-b border-amber-500/30 flex items-start gap-2 text-[11px] text-amber-200">
                              <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                              <div>
                                <strong>Dependency Warning:</strong> {sharedFiles.length} file
                                {sharedFiles.length > 1 ? 's' : ''} in this group (e.g. Text Encoder / VAE) may also be
                                required by <strong className="text-amber-100">{sharedTargets.join(', ')}</strong>.
                              </div>
                            </div>
                          )}

                          {!isGrpCollapsed && (
                          <div className="divide-y divide-slate-800/60">
                            {grp.files.map((file) => {
                              const isConfirming = confirmDelete === file.rel_path;
                              const fileShared = file.shared_with || [];
                              return (
                                <div
                                  key={file.rel_path}
                                  className="px-3 py-2 flex items-center justify-between gap-2"
                                >
                                  <div className="min-w-0 flex-1">
                                    <div className="flex items-center gap-1.5 min-w-0">
                                      <span className="px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-[9px] font-mono uppercase text-slate-300 shrink-0">
                                        {file.category}
                                      </span>
                                      <span className="text-[11px] font-mono font-medium text-slate-100 truncate" title={file.rel_path}>
                                        {file.filename}
                                      </span>
                                      {fileShared.length > 0 && (
                                        <span
                                          className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-500/35 text-[9px] text-amber-300 shrink-0"
                                          title={`Shared with: ${fileShared.join(', ')}`}
                                        >
                                          <AlertTriangle className="w-2.5 h-2.5" />
                                          <span>Shared: {fileShared.slice(0, 2).join(', ')}</span>
                                        </span>
                                      )}
                                    </div>
                                    <div className="text-[10px] font-mono text-slate-500 truncate mt-0.5" title={file.rel_path}>
                                      {file.rel_path}
                                    </div>
                                    {isConfirming && fileShared.length > 0 && (
                                      <div className="text-[10px] text-amber-300 mt-1 flex items-center gap-1">
                                        <AlertTriangle className="w-3 h-3 shrink-0" />
                                        <span>Warning: also used by {fileShared.join(', ')}</span>
                                      </div>
                                    )}
                                  </div>
                                  <div className="shrink-0 flex items-center gap-2">
                                    <span className="text-[11px] font-mono font-semibold text-slate-300 tabular-nums">
                                      {formatSize(file.size_mb)}
                                    </span>
                                    {isConfirming ? (
                                      <>
                                        <button
                                          type="button"
                                          disabled={deletingPath === file.rel_path}
                                          onClick={() => handleDeleteFile(file.rel_path)}
                                          className="px-2 py-1 rounded-lg bg-rose-600 hover:bg-rose-500 text-[10px] font-semibold text-white cursor-pointer"
                                        >
                                          {deletingPath === file.rel_path ? '...' : 'Confirm'}
                                        </button>
                                        <button
                                          type="button"
                                          onClick={() => setConfirmDelete(null)}
                                          className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[10px] text-slate-300 cursor-pointer"
                                        >
                                          {t('menu.cancel')}
                                        </button>
                                      </>
                                    ) : (
                                      <button
                                        type="button"
                                        onClick={() => setConfirmDelete(file.rel_path)}
                                        className="p-1.5 rounded-lg bg-slate-800/70 hover:bg-rose-500/20 border border-slate-700/80 hover:border-rose-500/40 text-slate-400 hover:text-rose-300 cursor-pointer"
                                        title={`Delete ${file.filename}`}
                                      >
                                        <Trash2 className="w-3 h-3" />
                                      </button>
                                    )}
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                          )}
                        </div>
                      );
                    })
                  ) : (
                    filteredFiles.map((file) => {
                      const isConfirming = confirmDelete === file.rel_path;
                      return (
                        <div
                          key={file.rel_path}
                          className="p-2.5 rounded-xl bg-slate-900/75 border border-slate-800 flex items-center justify-between gap-2"
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-1.5 min-w-0">
                              <span className="px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-[9px] font-mono uppercase text-slate-300 shrink-0">
                                {file.category}
                              </span>
                              <span className="text-xs font-mono font-medium text-slate-100 truncate" title={file.rel_path}>
                                {file.filename}
                              </span>
                            </div>
                            <div className="text-[10.5px] font-mono text-slate-500 truncate mt-0.5" title={file.rel_path}>
                              {file.rel_path}
                            </div>
                          </div>

                          <div className="shrink-0 flex items-center gap-2">
                            <span className="text-[11px] font-mono font-semibold text-slate-300 tabular-nums">
                              {formatSize(file.size_mb)}
                            </span>
                            {isConfirming ? (
                              <>
                                <button
                                  type="button"
                                  disabled={deletingPath === file.rel_path}
                                  onClick={() => handleDeleteFile(file.rel_path)}
                                  className="px-2 py-1 rounded-lg bg-rose-600 hover:bg-rose-500 text-[10.5px] font-semibold text-white cursor-pointer"
                                >
                                  {deletingPath === file.rel_path ? '...' : 'Confirm'}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setConfirmDelete(null)}
                                  className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[10.5px] text-slate-300 cursor-pointer"
                                >
                                  {t('menu.cancel')}
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                onClick={() => setConfirmDelete(file.rel_path)}
                                className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-rose-500/20 border border-slate-700 hover:border-rose-500/40 text-slate-400 hover:text-rose-300 cursor-pointer"
                                title={`Delete ${file.filename} from disk`}
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              </div>
            )}

            {tab === 'about' && (
              <div className="space-y-4">
                <div className="p-4 rounded-xl bg-gradient-to-br from-indigo-500/15 via-slate-900 to-cyan-500/10 border border-indigo-500/30 space-y-1.5">
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-indigo-300" />
                    <h3 className="text-sm font-bold text-white">LatentFlow Training Studio</h3>
                    <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-indigo-500/20 text-indigo-200 border border-indigo-400/30 font-mono">
                      v0.3 · PyTorch first
                    </span>
                  </div>
                  <p className="text-xs text-slate-300 leading-relaxed">
                    Node-based modular training engine for DiT Image, Video, Edit, and Plato&apos;s Key alignment —
                    zero Diffusers dependency, direct ComfyUI <span className="font-mono">.safetensors</span> export.
                  </p>
                </div>

                <div className="p-4 rounded-xl bg-slate-900/75 border border-slate-800 space-y-3">
                  <div className="text-xs font-bold uppercase tracking-wider text-slate-300">
                    {t('settings.support_title')}
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
                    <a
                      href="https://get.runpod.io/z4bz8o1va7a7"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="p-3 rounded-xl bg-slate-950/70 hover:bg-violet-500/10 border border-slate-800 hover:border-violet-400/50 flex items-center justify-between gap-2.5 transition-colors"
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <Cpu className="w-4 h-4 text-violet-400 shrink-0" />
                        <div className="min-w-0">
                          <div className="font-semibold text-slate-100">RunPod Cloud GPUs</div>
                          <div className="text-[10.5px] text-slate-400 truncate">Launch A40 / L40 / 5090 via referral</div>
                        </div>
                      </div>
                      <ExternalLink className="w-3.5 h-3.5 text-violet-300 shrink-0" />
                    </a>

                    <a
                      href="https://buymeacoffee.com/nrdx"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="p-3 rounded-xl bg-slate-950/70 hover:bg-amber-500/10 border border-slate-800 hover:border-amber-400/50 flex items-center justify-between gap-2.5 transition-colors"
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <Coffee className="w-4 h-4 text-amber-400 shrink-0" />
                        <div className="min-w-0">
                          <div className="font-semibold text-slate-100">Buy Me a Coffee</div>
                          <div className="text-[10.5px] text-slate-400 truncate">buymeacoffee.com/nrdx</div>
                        </div>
                      </div>
                      <ExternalLink className="w-3.5 h-3.5 text-amber-300 shrink-0" />
                    </a>

                    <a
                      href="https://huggingface.co/Alissonerdx"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="sm:col-span-2 p-3 rounded-xl bg-slate-950/70 hover:bg-yellow-500/10 border border-slate-800 hover:border-yellow-400/50 flex items-center justify-between gap-2.5 transition-colors"
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <Sparkles className="w-4 h-4 text-yellow-300 shrink-0" />
                        <div className="min-w-0">
                          <div className="font-semibold text-slate-100">HuggingFace — Alissonerdx</div>
                          <div className="text-[10.5px] text-slate-400 truncate">huggingface.co/Alissonerdx · Models, LoRAs &amp; Datasets</div>
                        </div>
                      </div>
                      <ExternalLink className="w-3.5 h-3.5 text-yellow-300 shrink-0" />
                    </a>
                  </div>

                  {/* Crypto Wallets Copy Cards (BTC / ETH / SOL) */}
                  <div className="space-y-2">
                    {CRYPTO_WALLETS.map((w) => (
                      <div
                        key={w.id}
                        className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-2"
                      >
                        <div className="flex items-center gap-2.5 min-w-0">
                          <Wallet className={`w-4 h-4 shrink-0 ${w.color}`} />
                          <div className="min-w-0">
                            <div className="text-xs font-semibold text-slate-100">{w.label}</div>
                            <div className={`text-[10.5px] font-mono truncate opacity-90 ${w.color}`} title={w.address}>
                              {w.address}
                            </div>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleCopyWallet(w.id, w.address)}
                          className="inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-semibold text-slate-200 cursor-pointer shrink-0"
                        >
                          {copiedWallet === w.id ? <Check className="w-3.5 h-3.5 text-emerald-300" /> : <Copy className="w-3.5 h-3.5" />}
                          <span>{copiedWallet === w.id ? t('menu.copied') : `Copy ${w.id.toUpperCase()}`}</span>
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
