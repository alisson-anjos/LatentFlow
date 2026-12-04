/**
 * Studio host for custom-module UI (`custom_modules/<folder>/web/index.js` + declarative specs).
 *
 * Trust model: a module's web/index.js runs with full page privileges (as its Python runs with full
 * backend privileges); installing a module means running its code. This host isolates failures,
 * prevents id hijacking between modules, gates panel URLs, versions and freezes the API, and offers
 * safe mode. See ./types.ts for the full statement and the public API types.
 *
 * Stable test anchors: every slot root renders `data-lf-plugin-slot="topbar|modal|settings|inspector"`;
 * every mounted extension renders `data-lf-plugin-id` and `data-lf-plugin-module`.
 */
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Cpu,
  Database,
  ExternalLink,
  Layers,
  MinusCircle,
  Plug,
  Puzzle,
  RefreshCw,
  ShieldAlert,
  Sliders,
  Sparkles,
  X,
  XCircle,
} from 'lucide-react';
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from 'react';
import { createPortal } from 'react-dom';
import { useI18n } from '../i18n';
import { DomMount, PluginErrorBoundary, PluginFrame, type PluginErrorReporter } from './PluginBoundary';
import {
  PLUGIN_API_VERSION,
  type CustomModuleRecord,
  type HyperscriptChild,
  type LatentFlowPluginAPI,
  type PluginInspectorContext,
  type PluginInspectorPanel,
  type PluginModalSpec,
  type PluginRuntimeError,
  type PluginSettingsSection,
  type PluginThemeInfo,
  type PluginTopBarAction,
  type PluginWebModule,
  type UIExtensionWire,
} from './types';
import {
  LOG_PREFIX,
  accentWithAlpha,
  createDomElement,
  errorMessage,
  fetchJson,
  isApiCompatible,
  normalizeInspectorPanel,
  normalizeModalSpec,
  normalizeSettingsSection,
  normalizeTopBarAction,
  readThemeInfo,
  safeModeFromStorage,
  safeModeFromUrl,
  sanitizePanelUrl,
  sanitizeWebEntry,
  setSafeModeAndReload,
  upsertOwned,
  type ListenerWrapper,
} from './utils';

export { PLUGIN_API_VERSION } from './types';
export type {
  CustomModuleRecord,
  HyperscriptChild,
  LatentFlowPluginAPI,
  PluginCleanup,
  PluginInspectorContext,
  PluginInspectorPanel,
  PluginModalSpec,
  PluginRuntimeError,
  PluginSettingsSection,
  PluginThemeInfo,
  PluginThemeTokens,
  PluginTopBarAction,
  PluginWebModule,
  UIExtensionWire,
} from './types';
export { PluginErrorBoundary, PluginFailedNotice } from './PluginBoundary';

/** How long a module's setup() may run before the host moves on to the next module. */
const SETUP_TIMEOUT_MS = 10_000;
const MAX_ERRORS_PER_MODULE = 10;

/** Per-module state of its web/index.js. */
export type PluginWebState = 'active' | 'safe_mode' | 'api_mismatch' | 'invalid_entry' | 'failed';

function PluginIcon({ name, className, style }: { name?: string; className?: string; style?: CSSProperties }) {
  const key = (typeof name === 'string' ? name : 'plug').toLowerCase();
  if (key === 'database' || key === 'storage' || key === 'folder') return <Database className={className} style={style} />;
  if (key === 'cpu' || key === 'chip' || key === 'brain' || key === 'gpu') return <Cpu className={className} style={style} />;
  if (key === 'sparkles' || key === 'ai') return <Sparkles className={className} style={style} />;
  if (key === 'sliders' || key === 'settings') return <Sliders className={className} style={style} />;
  if (key === 'layers') return <Layers className={className} style={style} />;
  if (key === 'puzzle') return <Puzzle className={className} style={style} />;
  return <Plug className={className} style={style} />;
}

interface PluginHostContextValue {
  modules: CustomModuleRecord[];
  assetTypes: ReadonlySet<string>;
  topBarActions: PluginTopBarAction[];
  settingsSections: PluginSettingsSection[];
  inspectorPanels: PluginInspectorPanel[];
  activeModal: PluginModalSpec | null;
  loading: boolean;
  /** The host's own API object (moduleFolder ''); modules each receive their own scoped object. */
  api: LatentFlowPluginAPI;
  reloadModules: () => Promise<void>;
  triggerAction: (action: PluginTopBarAction) => void;
  /** Scoped, frozen API object for a module folder (`''` returns the host object). */
  apiFor: (moduleFolder: string | undefined) => LatentFlowPluginAPI;
  reportError: PluginErrorReporter;
  runtimeErrors: Readonly<Record<string, PluginRuntimeError[]>>;
  webStates: Readonly<Record<string, PluginWebState>>;
  /** Plugin API version reported by the backend (`null` when the backend did not send one). */
  backendApiVersion: string | null;
  apiCompatible: boolean;
  safeMode: { active: boolean; fromUrl: boolean };
}

const EMPTY_SET: ReadonlySet<string> = new Set();

const PluginHostContext = createContext<PluginHostContextValue | null>(null);

interface Registries {
  topbar: Map<string, PluginTopBarAction>;
  settings: Map<string, PluginSettingsSection>;
  inspector: Map<string, PluginInspectorPanel>;
}

interface LoadedModule {
  api: LatentFlowPluginAPI;
  teardown?: () => unknown;
}

function newRegistries(): Registries {
  return { topbar: new Map(), settings: new Map(), inspector: new Map() };
}

function isThenable(value: unknown): value is Promise<unknown> {
  return Boolean(value) && typeof (value as { then?: unknown }).then === 'function';
}

function withQuery(url: string, key: string, value: string): string {
  return `${url}${url.includes('?') ? '&' : '?'}${encodeURIComponent(key)}=${encodeURIComponent(value)}`;
}

export function PluginHostProvider({ enabled, children }: { enabled: boolean; children: ReactNode }) {
  const [modules, setModules] = useState<CustomModuleRecord[]>([]);
  const [assetTypes, setAssetTypes] = useState<ReadonlySet<string>>(EMPTY_SET);
  const [registryRev, setRegistryRev] = useState(0);
  const [activeModal, setActiveModal] = useState<PluginModalSpec | null>(null);
  const [loading, setLoading] = useState(false);
  const [runtimeErrors, setRuntimeErrors] = useState<Record<string, PluginRuntimeError[]>>({});
  const [webStates, setWebStates] = useState<Record<string, PluginWebState>>({});
  const [backendApiVersion, setBackendApiVersion] = useState<string | null>(null);
  const [safeMode] = useState(() => {
    const fromUrl = safeModeFromUrl();
    return { active: fromUrl || safeModeFromStorage(), fromUrl };
  });

  const registries = useRef<Registries>(newRegistries());
  const loaded = useRef<Map<string, LoadedModule>>(new Map());
  const apis = useRef<Map<string, LatentFlowPluginAPI>>(new Map());
  const themeListeners = useRef<Map<string, Set<(theme: PluginThemeInfo) => void>>>(new Map());
  /** Bumped on every reload; API objects of an older generation can no longer register. */
  const generation = useRef(0);
  /** Modules whose setup() timed out in this generation: their late registrations are ignored. */
  const revoked = useRef<Set<string>>(new Set());
  const loadCount = useRef(0);
  const inflight = useRef<Promise<void> | null>(null);

  const bump = useCallback(() => setRegistryRev((r) => r + 1), []);

  const reportError = useCallback<PluginErrorReporter>((moduleFolder, where, err) => {
    const message = errorMessage(err);
    console.error(`${LOG_PREFIX} ${moduleFolder || 'host'}: ${where} failed:`, err);
    const key = moduleFolder || '';
    setRuntimeErrors((prev) => ({
      ...prev,
      [key]: [...(prev[key] ?? []), { where, message, at: Date.now() }].slice(-MAX_ERRORS_PER_MODULE),
    }));
  }, []);

  /** Calls a module callback; a throw or a rejected promise is reported, never propagated. */
  const safeCall = useCallback(
    <A extends unknown[]>(owner: string, where: string, fn: (...args: A) => unknown, ...args: A): unknown => {
      try {
        const result = fn(...args);
        if (isThenable(result)) result.then(undefined, (err) => reportError(owner, where, err));
        return result;
      } catch (err) {
        reportError(owner, where, err);
        return undefined;
      }
    },
    [reportError],
  );

  // --- registration (shared by declarative specs and module APIs) --------------------------------

  const addTopBarAction = useCallback(
    (owner: string, raw: unknown) => {
      const item = normalizeTopBarAction(raw, owner, registries.current.topbar);
      if (item && upsertOwned(registries.current.topbar, item, 'top bar action')) bump();
    },
    [bump],
  );

  const addSettingsSection = useCallback(
    (owner: string, raw: unknown) => {
      const item = normalizeSettingsSection(raw, owner, registries.current.settings);
      if (item && upsertOwned(registries.current.settings, item, 'settings section')) bump();
    },
    [bump],
  );

  const addInspectorPanel = useCallback(
    (owner: string, raw: unknown) => {
      const item = normalizeInspectorPanel(raw, owner);
      if (item && upsertOwned(registries.current.inspector, item, 'inspector panel')) bump();
    },
    [bump],
  );

  const openModalFor = useCallback((owner: string, raw: unknown) => {
    const spec = normalizeModalSpec(raw, owner);
    if (spec) setActiveModal(spec);
  }, []);

  /** A module may close only its own modal; the host may close any. */
  const closeModalFor = useCallback((owner: string) => {
    setActiveModal((prev) => (prev && (owner === '' || (prev.moduleFolder ?? '') === owner) ? null : prev));
  }, []);

  // --- per-module frozen API ----------------------------------------------------------------------

  const makeApi = useCallback(
    (owner: string): LatentFlowPluginAPI => {
      const gen = generation.current;
      const live = (what: string) => {
        if (owner === '') return true;
        if (gen !== generation.current) {
          console.warn(`${LOG_PREFIX} ${owner}: ${what} ignored, the module was reloaded (stale API object).`);
          return false;
        }
        if (revoked.current.has(owner)) {
          console.warn(`${LOG_PREFIX} ${owner}: ${what} ignored, setup() timed out and the module was marked failed.`);
          return false;
        }
        return true;
      };
      const guarded = (where: string, fn: (raw: unknown) => void) => (raw: unknown) => {
        if (!live(where)) return;
        try {
          fn(raw);
        } catch (err) {
          reportError(owner, where, err);
        }
      };
      const wrapListener: ListenerWrapper = (handler) =>
        function wrapped(this: unknown, ev: Event) {
          safeCall(owner, 'event handler', (e: Event) => handler.call(this, e), ev);
        };
      const api = {
        registerTopBarAction: guarded('registerTopBarAction', (raw) => addTopBarAction(owner, raw)),
        registerSettingsSection: guarded('registerSettingsSection', (raw) => addSettingsSection(owner, raw)),
        registerInspectorPanel: guarded('registerInspectorPanel', (raw) => addInspectorPanel(owner, raw)),
        openModal: guarded('openModal', (raw) => openModalFor(owner, raw)),
        closeModal: () => closeModalFor(owner),
        fetchJson,
        h: (tag: string, props?: Record<string, unknown> | null, ...kids: HyperscriptChild[]) =>
          createDomElement(owner ? wrapListener : null, tag, props, ...kids),
        version: PLUGIN_API_VERSION,
        moduleFolder: owner,
        onThemeChange: (cb: (theme: PluginThemeInfo) => void) => {
          if (typeof cb !== 'function') {
            console.warn(`${LOG_PREFIX} ${owner || 'host'}: onThemeChange expects a function.`);
            return () => {};
          }
          let set = themeListeners.current.get(owner);
          if (!set) {
            set = new Set();
            themeListeners.current.set(owner, set);
          }
          set.add(cb);
          return () => {
            themeListeners.current.get(owner)?.delete(cb);
          };
        },
      };
      Object.defineProperty(api, 'theme', { get: readThemeInfo, enumerable: true });
      return Object.freeze(api) as unknown as LatentFlowPluginAPI;
    },
    [addTopBarAction, addSettingsSection, addInspectorPanel, openModalFor, closeModalFor, reportError, safeCall],
  );

  const hostApi = useMemo(() => makeApi(''), [makeApi]);

  const apiFor = useCallback(
    (moduleFolder: string | undefined): LatentFlowPluginAPI => {
      const owner = moduleFolder || '';
      if (!owner) return hostApi;
      let api = apis.current.get(owner);
      if (!api) {
        api = makeApi(owner);
        apis.current.set(owner, api);
      }
      return api;
    },
    [hostApi, makeApi],
  );

  // --- theme change notifications -------------------------------------------------------------

  useEffect(() => {
    if (!enabled || typeof MutationObserver === 'undefined') return;
    let last = '';
    const observer = new MutationObserver(() => {
      const info = readThemeInfo();
      const sig = `${info.id}|${info.tokens.accent}`;
      if (sig === last) return;
      last = sig;
      for (const [owner, set] of themeListeners.current) {
        for (const cb of Array.from(set)) safeCall(owner, 'onThemeChange', cb, info);
      }
    });
    last = (() => {
      const info = readThemeInfo();
      return `${info.id}|${info.tokens.accent}`;
    })();
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'data-accent'] });
    return () => observer.disconnect();
  }, [enabled, safeCall]);

  // --- load / reload ----------------------------------------------------------------------------

  const teardownAll = useCallback(() => {
    for (const [folder, entry] of loaded.current) {
      if (entry.teardown) safeCall(folder, 'teardown', entry.teardown);
    }
    loaded.current.clear();
    apis.current.clear();
    revoked.current.clear();
    themeListeners.current.clear();
    registries.current = newRegistries();
    generation.current += 1;
    setActiveModal(null);
    setRuntimeErrors({});
    setWebStates({});
    bump();
  }, [bump, safeCall]);

  const registerDeclarative = useCallback(
    (ext: UIExtensionWire) => {
      if (!ext || typeof ext !== 'object') return;
      const owner = typeof ext.module_folder === 'string' ? ext.module_folder : '';
      const slot = ext.slot || 'topbar';
      // script_url is ignored on purpose: web/index.js is the single script entry of a module.
      if (slot === 'topbar') {
        addTopBarAction(owner, {
          id: ext.id,
          label: ext.title,
          subtitle: ext.subtitle,
          icon: ext.icon,
          accent: ext.accent,
          maxWidth: ext.max_width,
          panelUrl: ext.panel_url,
        });
      } else if (slot === 'settings') {
        addSettingsSection(owner, { id: ext.id, title: ext.title, description: ext.subtitle, panelUrl: ext.panel_url });
      } else if (slot === 'inspector') {
        addInspectorPanel(owner, { id: ext.id, title: ext.title, nodeTypes: ext.node_types, panelUrl: ext.panel_url });
      } else {
        console.warn(`${LOG_PREFIX} ${owner || 'host'}: unknown UI slot '${String(slot)}' for '${String(ext.id)}'.`);
      }
    },
    [addTopBarAction, addSettingsSection, addInspectorPanel],
  );

  const loadWebModule = useCallback(
    async (mod: CustomModuleRecord, entry: string): Promise<PluginWebState> => {
      const folder = mod.folder;
      const api = apiFor(folder);
      let imported: PluginWebModule;
      try {
        const url = loadCount.current > 1 ? withQuery(entry, 'lf_reload', String(loadCount.current)) : entry;
        imported = (await import(/* @vite-ignore */ url)) as PluginWebModule;
      } catch (err) {
        reportError(folder, 'import web/index.js', err);
        return 'failed';
      }
      const entryFn = typeof imported.setup === 'function' ? imported.setup : imported.default;
      let result: unknown;
      if (typeof entryFn === 'function') {
        const gen = generation.current;
        let timer: ReturnType<typeof setTimeout> | undefined;
        try {
          const ret = entryFn(api);
          if (isThenable(ret)) {
            const timedOut = new Promise<never>((_, reject) => {
              timer = setTimeout(() => {
                // Revoke before rejecting: anything setup() registers after this point is ignored,
                // and a teardown it eventually returns runs at once instead of being lost.
                if (gen === generation.current) revoked.current.add(folder);
                ret.then(
                  (late) => {
                    if (typeof late === 'function') safeCall(folder, 'teardown (late setup)', late as () => unknown);
                  },
                  () => {},
                );
                reject(new Error(`setup() did not finish within ${SETUP_TIMEOUT_MS} ms`));
              }, SETUP_TIMEOUT_MS);
            });
            result = await Promise.race([ret, timedOut]);
          } else {
            result = ret;
          }
        } catch (err) {
          reportError(folder, 'setup', err);
          loaded.current.set(folder, { api });
          return 'failed';
        } finally {
          if (timer !== undefined) clearTimeout(timer);
        }
      }
      const exportedTeardown = imported.teardown;
      const teardown =
        typeof result === 'function'
          ? (result as () => unknown)
          : typeof exportedTeardown === 'function'
            ? () => exportedTeardown(api)
            : undefined;
      loaded.current.set(folder, { api, teardown });
      return 'active';
    },
    [apiFor, reportError, safeCall],
  );

  const reloadModules = useCallback((): Promise<void> => {
    if (!enabled) return Promise.resolve();
    if (inflight.current) return inflight.current;
    const run = (async () => {
      setLoading(true);
      try {
        const res = await fetch('/api/custom-modules');
        if (!res.ok) return;
        const body = (await res.json()) as {
          api_version?: unknown;
          modules?: unknown;
          ui_extensions?: unknown;
          asset_types?: unknown;
        };
        const mods = (Array.isArray(body?.modules) ? body.modules : []).filter(
          (m): m is CustomModuleRecord => Boolean(m) && typeof m === 'object' && typeof (m as CustomModuleRecord).folder === 'string',
        );
        const backendVersion =
          typeof body?.api_version === 'string' || typeof body?.api_version === 'number' ? String(body.api_version) : null;
        const compatible = isApiCompatible(backendVersion);

        // Only replace the running state once the new list arrived (a failed fetch keeps plugins working).
        teardownAll();
        loadCount.current += 1;
        setModules(mods);
        setBackendApiVersion(backendVersion);
        setAssetTypes(
          new Set(Array.isArray(body?.asset_types) ? body.asset_types.filter((x): x is string => typeof x === 'string') : []),
        );

        const blocked = new Set(mods.filter((m) => m.status === 'disabled' || m.status === 'incompatible').map((m) => m.folder));

        // Declarative specs first: data only, never code. web/index.js may upgrade its own ids.
        const uiList = Array.isArray(body?.ui_extensions) ? (body.ui_extensions as UIExtensionWire[]) : [];
        for (const ext of uiList) {
          if (ext && typeof ext === 'object' && blocked.has(String(ext.module_folder ?? ''))) continue;
          registerDeclarative(ext);
        }

        const states: Record<string, PluginWebState> = {};
        for (const mod of mods) {
          if (mod.status !== 'loaded' || !mod.web_entry) continue;
          if (safeMode.active) {
            states[mod.folder] = 'safe_mode';
            continue;
          }
          if (!compatible) {
            states[mod.folder] = 'api_mismatch';
            continue;
          }
          const entry = sanitizeWebEntry(mod.web_entry, mod.folder);
          if (!entry) {
            console.warn(`${LOG_PREFIX} ${mod.folder}: refusing web entry outside its module web folder:`, mod.web_entry);
            states[mod.folder] = 'invalid_entry';
            continue;
          }
          states[mod.folder] = await loadWebModule(mod, entry);
        }
        setWebStates(states);
      } catch (err) {
        console.warn(`${LOG_PREFIX} failed loading custom modules:`, err);
      } finally {
        setLoading(false);
        inflight.current = null;
      }
    })();
    inflight.current = run;
    return run;
  }, [enabled, teardownAll, registerDeclarative, loadWebModule, safeMode.active]);

  useEffect(() => {
    if (enabled) void reloadModules();
  }, [enabled, reloadModules]);

  const triggerAction = useCallback(
    (action: PluginTopBarAction) => {
      const owner = action.moduleFolder || '';
      if (typeof action.onClick === 'function') {
        safeCall(owner, `onClick '${action.id}'`, action.onClick, apiFor(owner));
        return;
      }
      if (action.renderModal || action.panelUrl) {
        setActiveModal({
          id: action.id,
          title: action.label,
          subtitle: action.subtitle,
          icon: action.icon,
          accent: action.accent,
          maxWidth: action.maxWidth,
          panelUrl: action.panelUrl,
          moduleFolder: owner,
          render: action.renderModal,
        });
      }
    },
    [apiFor, safeCall],
  );

  // registryRev is the change signal for the ref-held registries.
  const topBarActions = useMemo(() => Array.from(registries.current.topbar.values()), [registryRev]); // eslint-disable-line react-hooks/exhaustive-deps
  const settingsSections = useMemo(() => Array.from(registries.current.settings.values()), [registryRev]); // eslint-disable-line react-hooks/exhaustive-deps
  const inspectorPanels = useMemo(() => Array.from(registries.current.inspector.values()), [registryRev]); // eslint-disable-line react-hooks/exhaustive-deps

  const value = useMemo<PluginHostContextValue>(
    () => ({
      modules,
      assetTypes,
      topBarActions,
      settingsSections,
      inspectorPanels,
      activeModal,
      loading,
      api: hostApi,
      reloadModules,
      triggerAction,
      apiFor,
      reportError,
      runtimeErrors,
      webStates,
      backendApiVersion,
      apiCompatible: isApiCompatible(backendApiVersion),
      safeMode,
    }),
    [
      modules,
      assetTypes,
      topBarActions,
      settingsSections,
      inspectorPanels,
      activeModal,
      loading,
      hostApi,
      reloadModules,
      triggerAction,
      apiFor,
      reportError,
      runtimeErrors,
      webStates,
      backendApiVersion,
      safeMode,
    ],
  );

  return <PluginHostContext.Provider value={value}>{children}</PluginHostContext.Provider>;
}

export function usePluginHost() {
  return useContext(PluginHostContext);
}

export function useHasCustomNodeAsset(nodeType: string): boolean {
  const ctx = useContext(PluginHostContext);
  return Boolean(ctx?.assetTypes.has(nodeType));
}

// ---------------------------------------------------------------------------------------------
// Top bar slot
// ---------------------------------------------------------------------------------------------

/** TopBar lifecycle slot: renders up to 3 distinct module buttons, or collapses into a Plugins dropdown when >3. */
export function PluginTopBarSlot() {
  const ctx = useContext(PluginHostContext);
  if (!ctx) return null;
  return (
    <div data-lf-plugin-slot="topbar" style={{ display: 'contents' }}>
      <PluginErrorBoundary where="top bar slot" report={ctx.reportError} resetKey={ctx.topBarActions}>
        <TopBarSlotInner />
      </PluginErrorBoundary>
    </div>
  );
}

function TopBarSlotInner() {
  const ctx = useContext(PluginHostContext);
  const { t } = useI18n();
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, [menuOpen]);

  if (!ctx || ctx.topBarActions.length === 0) return null;

  if (ctx.topBarActions.length <= 3) {
    return (
      <>
        {ctx.topBarActions.map((action) => (
          <button
            key={action.id}
            type="button"
            data-lf-plugin-id={action.id}
            data-lf-plugin-module={action.moduleFolder || ''}
            onClick={() => ctx.triggerAction(action)}
            title={action.subtitle || action.label}
            style={{ borderColor: accentWithAlpha(action.accent, '55') }}
            className="lf-plugin-host-topbar-btn flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl border text-xs font-medium transition-all cursor-pointer min-w-0 shrink-0"
          >
            <PluginIcon name={action.icon} className="w-3.5 h-3.5 shrink-0" style={{ color: accentWithAlpha(action.accent, '') }} />
            <span className="hidden lg:inline-block truncate min-w-0">{action.label}</span>
          </button>
        ))}
      </>
    );
  }

  return (
    <div ref={menuRef} className="relative shrink-0">
      <button
        type="button"
        onClick={() => setMenuOpen((v) => !v)}
        className="lf-plugin-host-topbar-btn flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl border text-xs font-medium transition-all cursor-pointer"
      >
        <Puzzle className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--lf-plugin-accent)' }} />
        <span className="hidden lg:inline">{t('topbar.plugins')}</span>
        <span className="lf-plugin-host-badge">{ctx.topBarActions.length}</span>
        <ChevronDown className="w-3 h-3 lf-plugin-muted" />
      </button>
      {menuOpen && (
        <div className="lf-plugin-host-menu absolute right-0 mt-1.5 w-64 p-1.5 z-50 space-y-1">
          {ctx.topBarActions.map((action) => (
            <button
              key={action.id}
              type="button"
              data-lf-plugin-id={action.id}
              data-lf-plugin-module={action.moduleFolder || ''}
              onClick={() => {
                setMenuOpen(false);
                ctx.triggerAction(action);
              }}
              className="lf-plugin-host-menu-item w-full flex items-center gap-2.5 px-2.5 py-2 text-left cursor-pointer"
            >
              <PluginIcon name={action.icon} className="w-4 h-4 shrink-0" style={{ color: accentWithAlpha(action.accent, '') }} />
              <div className="min-w-0 flex-1">
                <div className="text-xs font-semibold truncate">{action.label}</div>
                {action.subtitle && <div className="lf-plugin-muted text-[10px] truncate">{action.subtitle}</div>}
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------
// Modal slot
// ---------------------------------------------------------------------------------------------

/** Global modal portal for custom module dialogs (supports both DOM renderers and iframe panelUrls). */
export function PluginModalHost() {
  const ctx = useContext(PluginHostContext);
  const { t } = useI18n();
  const modal = ctx?.activeModal ?? null;
  const api = ctx ? ctx.apiFor(modal?.moduleFolder) : null;
  const close = useCallback(() => ctx?.api.closeModal(), [ctx]);

  useEffect(() => {
    if (!modal) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [modal, close]);

  const render = modal?.render;
  const mount = useCallback(
    (node: HTMLElement) => (render && api ? render(node, api) : undefined),
    [render, api],
  );

  if (!modal || !ctx) return null;
  const owner = modal.moduleFolder || '';

  return createPortal(
    <div
      onClick={close}
      data-lf-plugin-slot="modal"
      className="fixed inset-0 z-[75] bg-black/75 backdrop-blur-sm flex items-center justify-center p-4 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-label={modal.title}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        data-lf-plugin-id={modal.id}
        data-lf-plugin-module={owner}
        style={{ maxWidth: modal.maxWidth || '1040px' }}
        className="lf-plugin-host-modal w-full max-h-[88vh] shadow-2xl flex flex-col overflow-hidden text-xs"
      >
        <div className="lf-plugin-host-modal-header px-5 py-3.5 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div
              style={{
                backgroundColor: accentWithAlpha(modal.accent, '22'),
                borderColor: accentWithAlpha(modal.accent, '55'),
                color: accentWithAlpha(modal.accent, ''),
              }}
              className="w-8 h-8 rounded-xl border flex items-center justify-center shrink-0"
            >
              <PluginIcon name={modal.icon} className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold truncate">{modal.title}</h2>
              {modal.subtitle && <p className="lf-plugin-muted text-[11px] truncate">{modal.subtitle}</p>}
            </div>
          </div>
          <button
            type="button"
            aria-label={t('common.close')}
            onClick={close}
            className="lf-plugin-host-icon-btn p-1.5 rounded-lg cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto">
          <PluginErrorBoundary moduleFolder={owner} where={`modal '${modal.id}'`} report={ctx.reportError} resetKey={modal}>
            {modal.render ? (
              <DomMount mount={mount} owner={owner} where={`modal '${modal.id}' render`} report={ctx.reportError} className="p-5" />
            ) : modal.panelUrl ? (
              <PluginFrame
                url={modal.panelUrl}
                title={modal.title}
                className="w-full h-[74vh] border-0"
                style={{ background: 'var(--lf-plugin-surface)' }}
              />
            ) : null}
          </PluginErrorBoundary>
        </div>
      </div>
    </div>,
    document.body,
  );
}

// ---------------------------------------------------------------------------------------------
// Settings -> Plugins
// ---------------------------------------------------------------------------------------------

function useStatusLabel() {
  const { t } = useI18n();
  return (status: string) => {
    const key = `plugins.status.${status}`;
    const label = t(key);
    return label === key ? status : label;
  };
}

function StatusBadge({ status }: { status: string }) {
  const label = useStatusLabel();
  const tone =
    status === 'loaded' ? 'ok' : status === 'missing_dependency' || status === 'incompatible' ? 'warn' : status === 'disabled' ? 'off' : 'danger';
  const Icon = tone === 'ok' ? CheckCircle2 : tone === 'warn' ? AlertTriangle : tone === 'off' ? MinusCircle : XCircle;
  return (
    <span className={`lf-plugin-host-status lf-plugin-host-status-${tone}`} data-lf-plugin-status={status}>
      <Icon className="w-3 h-3" />
      <span>{label(status)}</span>
    </span>
  );
}

function SafeModeBanner() {
  const ctx = useContext(PluginHostContext);
  const { t } = useI18n();
  if (!ctx) return null;
  const { active, fromUrl } = ctx.safeMode;
  return (
    <div
      className={`lf-plugin-host-notice ${active ? 'lf-plugin-host-notice-warn' : ''} flex-wrap justify-between`}
      data-lf-plugin-safe-mode={active ? 'on' : 'off'}
    >
      <div className="flex items-start gap-2 min-w-0 flex-1">
        <ShieldAlert className="w-3.5 h-3.5 shrink-0 mt-0.5" />
        <div className="min-w-0">
          <div className="font-semibold">{t('plugins.safe_mode_title')}</div>
          <div>{active ? t('plugins.safe_mode_on') : t('plugins.safe_mode_off_hint')}</div>
          {active && fromUrl && <div className="lf-plugin-muted">{t('plugins.safe_mode_url')}</div>}
        </div>
      </div>
      <button type="button" className="lf-plugin-btn shrink-0" onClick={() => setSafeModeAndReload(!active)}>
        {active ? t('plugins.safe_mode_disable') : t('plugins.safe_mode_enable')}
      </button>
    </div>
  );
}

const WEB_STATE_KEY: Record<PluginWebState, string> = {
  active: 'plugins.ui_active',
  safe_mode: 'plugins.ui_safe_mode',
  api_mismatch: 'plugins.ui_api_mismatch',
  invalid_entry: 'plugins.ui_invalid_entry',
  failed: 'plugins.ui_failed',
};

function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((d): d is string => typeof d === 'string') : [];
}

/** pyproject + requirements.txt lines from `declared_dependencies`; legacy `dependencies` as fallback. */
function declaredDependencies(mod: CustomModuleRecord): string[] {
  const declared = mod.declared_dependencies;
  const lists =
    declared && typeof declared === 'object'
      ? [...stringList(declared.pyproject), ...stringList(declared.requirements_txt)]
      : [];
  return Array.from(new Set(lists.length ? lists : stringList(mod.dependencies)));
}

function ModuleCard({ mod }: { mod: CustomModuleRecord }) {
  const ctx = useContext(PluginHostContext);
  const { t } = useI18n();
  if (!ctx) return null;
  const actions = ctx.topBarActions.filter((a) => a.moduleFolder === mod.folder);
  const warnings = Array.isArray(mod.warnings) ? mod.warnings.filter((w) => typeof w === 'string') : [];
  const deps = declaredDependencies(mod);
  const errors = ctx.runtimeErrors[mod.folder] ?? [];
  const webState = ctx.webStates[mod.folder];
  const status = typeof mod.status === 'string' ? mod.status : 'error';

  return (
    <div className="lf-plugin-card space-y-2" data-lf-plugin-module={mod.folder}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-bold">{String(mod.name ?? mod.folder)}</span>
            <span className="lf-plugin-code">v{String(mod.version ?? '')}</span>
            <span className="lf-plugin-muted text-[10px] font-mono">custom_modules/{mod.folder}</span>
          </div>
          {mod.description && <p className="lf-plugin-muted text-[11px] mt-1 leading-relaxed">{String(mod.description)}</p>}
        </div>

        <div className="flex items-center gap-2 shrink-0 flex-wrap">
          <StatusBadge status={status} />
          {actions.map((act) => (
            <button
              key={act.id}
              type="button"
              data-lf-plugin-id={act.id}
              data-lf-plugin-module={mod.folder}
              onClick={() => ctx.triggerAction(act)}
              className="lf-plugin-btn"
            >
              <ExternalLink className="w-3 h-3" />
              <span>{act.label}</span>
            </button>
          ))}
        </div>
      </div>

      {mod.error && <div className="lf-plugin-host-notice lf-plugin-host-notice-danger lf-plugin-host-mono break-all">{String(mod.error)}</div>}

      {warnings.length > 0 && (
        <div className="lf-plugin-host-notice lf-plugin-host-notice-warn">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <div className="min-w-0">
            <div className="font-semibold">{t('plugins.warnings')}</div>
            <ul className="list-disc pl-4">
              {warnings.map((w, i) => (
                <li key={i} className="break-words">
                  {w}
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {errors.length > 0 && (
        <div className="lf-plugin-host-notice lf-plugin-host-notice-danger" data-lf-plugin-runtime-errors={errors.length}>
          <XCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <div className="min-w-0">
            <div className="font-semibold">{t('plugins.runtime_errors')}</div>
            <ul className="lf-plugin-host-mono">
              {errors.map((e, i) => (
                <li key={`${e.at}-${i}`} className="break-all">
                  {e.where}: {e.message}
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}

      <div className="lf-plugin-muted flex items-center gap-x-3 gap-y-1 flex-wrap text-[10px]">
        <span>{t('plugins.assets', { count: Number(mod.assets_loaded) || 0 })}</span>
        <span>&middot;</span>
        <span>{t('plugins.locales', { count: Number(mod.locales_loaded) || 0 })}</span>
        <span>&middot;</span>
        <span>{t('plugins.templates', { count: Number(mod.templates_loaded) || 0 })}</span>
        {deps.length > 0 && (
          <>
            <span>&middot;</span>
            <span>{t('plugins.dependencies', { list: deps.join(', ') })}</span>
          </>
        )}
        {mod.web_entry && webState && (
          <>
            <span>&middot;</span>
            <span className="font-mono" style={{ color: webState === 'active' ? 'var(--lf-plugin-accent)' : 'var(--lf-plugin-danger)' }}>
              {t(WEB_STATE_KEY[webState])}
            </span>
          </>
        )}
      </div>
    </div>
  );
}

/** Studio Settings -> Plugins tab: lists all discovered custom_modules and renders custom settings sections. */
export function PluginSettingsPanel() {
  const ctx = useContext(PluginHostContext);
  const { t } = useI18n();
  if (!ctx) return null;
  const hostErrors = ctx.runtimeErrors[''] ?? [];

  return (
    <div className="space-y-4" data-lf-plugin-slot="settings">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h3 className="text-xs font-bold uppercase tracking-wider">{t('plugins.installed_title')}</h3>
          <p className="lf-plugin-muted text-[11px] mt-0.5">{t('plugins.installed_subtitle')}</p>
          <p className="lf-plugin-muted text-[10px] mt-0.5 font-mono" data-lf-plugin-api-version={PLUGIN_API_VERSION}>
            {ctx.backendApiVersion
              ? t('plugins.api_version_backend', { frontend: PLUGIN_API_VERSION, backend: ctx.backendApiVersion })
              : t('plugins.api_version', { frontend: PLUGIN_API_VERSION })}
          </p>
        </div>
        <button
          type="button"
          onClick={() => void ctx.reloadModules()}
          disabled={ctx.loading}
          title={t('plugins.reload_hint')}
          className="lf-plugin-btn shrink-0"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${ctx.loading ? 'animate-spin' : ''}`} />
          <span>{t('plugins.reload')}</span>
        </button>
      </div>

      <p className="lf-plugin-muted text-[11px]">{t('plugins.trust_note')}</p>

      <SafeModeBanner />

      {!ctx.apiCompatible && (
        <div className="lf-plugin-host-notice lf-plugin-host-notice-danger" data-lf-plugin-api-mismatch="">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <div>{t('plugins.api_mismatch', { frontend: PLUGIN_API_VERSION, backend: ctx.backendApiVersion ?? '?' })}</div>
        </div>
      )}

      {ctx.modules.length === 0 ? (
        <div className="lf-plugin-card lf-plugin-muted text-xs">{t('plugins.empty')}</div>
      ) : (
        <div className="space-y-2.5">
          {ctx.modules.map((mod) => (
            <PluginErrorBoundary key={mod.folder} moduleFolder={mod.folder} where="module card" report={ctx.reportError}>
              <ModuleCard mod={mod} />
            </PluginErrorBoundary>
          ))}
        </div>
      )}

      {hostErrors.length > 0 && (
        <div className="lf-plugin-host-notice lf-plugin-host-notice-danger">
          <XCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
          <ul className="lf-plugin-host-mono min-w-0">
            {hostErrors.map((e, i) => (
              <li key={`${e.at}-${i}`} className="break-all">
                {e.where}: {e.message}
              </li>
            ))}
          </ul>
        </div>
      )}

      {ctx.settingsSections.map((sec) => (
        <PluginErrorBoundary key={sec.id} moduleFolder={sec.moduleFolder} where={`settings section '${sec.id}'`} report={ctx.reportError} resetKey={sec}>
          <SettingsSectionMount section={sec} />
        </PluginErrorBoundary>
      ))}
    </div>
  );
}

function SettingsSectionMount({ section }: { section: PluginSettingsSection }) {
  const ctx = useContext(PluginHostContext);
  const owner = section.moduleFolder || '';
  const api = ctx ? ctx.apiFor(owner) : null;
  const render = section.render;
  const mount = useCallback((node: HTMLElement) => (render && api ? render(node, api) : undefined), [render, api]);
  if (!ctx) return null;
  return (
    <div className="lf-plugin-card space-y-2.5" data-lf-plugin-id={section.id} data-lf-plugin-module={owner}>
      <div>
        <div className="text-xs font-bold">{section.title}</div>
        {section.description && <div className="lf-plugin-muted text-[11px]">{section.description}</div>}
      </div>
      {render ? (
        <DomMount mount={mount} owner={owner} where={`settings section '${section.id}' render`} report={ctx.reportError} />
      ) : section.panelUrl ? (
        <PluginFrame
          url={section.panelUrl}
          title={section.title}
          className="w-full h-80 border-0 rounded-lg"
          style={{ background: 'var(--lf-plugin-bg)' }}
        />
      ) : null}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------
// Inspector slot
// ---------------------------------------------------------------------------------------------

/** NodeInspector lifecycle slot: allows custom modules to attach contextual actions/widgets to specific node types. */
export function PluginInspectorSlot({ nodeType, nodeId, params, onParamChange }: PluginInspectorContext) {
  const ctx = useContext(PluginHostContext);
  const matching = useMemo(
    () => (ctx?.inspectorPanels ?? []).filter((p) => p.nodeTypes.includes('*') || p.nodeTypes.includes(nodeType)),
    [ctx?.inspectorPanels, nodeType],
  );

  if (!ctx) return null;
  if (matching.length === 0) return <div data-lf-plugin-slot="inspector" hidden />;

  return (
    <div className="space-y-2.5 pt-2 border-t" style={{ borderColor: 'var(--lf-plugin-border)' }} data-lf-plugin-slot="inspector">
      {matching.map((panel) => (
        <PluginErrorBoundary
          key={panel.id}
          moduleFolder={panel.moduleFolder}
          where={`inspector panel '${panel.id}'`}
          report={ctx.reportError}
          resetKey={`${nodeId}|${nodeType}`}
        >
          <InspectorPanelMount panel={panel} inspectorCtx={{ nodeType, nodeId, params, onParamChange }} />
        </PluginErrorBoundary>
      ))}
    </div>
  );
}

/** Declarative inspector panels receive the node as query parameters (`node_type`, `node_id`). */
function inspectorFrameUrl(panelUrl: string, nodeType: string, nodeId: string): string | undefined {
  const safe = sanitizePanelUrl(panelUrl);
  if (!safe) return undefined;
  try {
    const url = new URL(safe, window.location.origin);
    url.searchParams.set('node_type', nodeType);
    url.searchParams.set('node_id', nodeId);
    return url.origin === window.location.origin ? `${url.pathname}${url.search}${url.hash}` : url.href;
  } catch {
    return undefined;
  }
}

function InspectorPanelMount({ panel, inspectorCtx }: { panel: PluginInspectorPanel; inspectorCtx: PluginInspectorContext }) {
  const ctx = useContext(PluginHostContext);
  const owner = panel.moduleFolder || '';
  const api = ctx ? ctx.apiFor(owner) : null;
  const ctxRef = useRef(inspectorCtx);
  ctxRef.current = inspectorCtx;
  const { nodeId, nodeType } = inspectorCtx;
  const render = panel.render;

  const mount = useCallback(
    (node: HTMLElement) => (render && api ? render(node, ctxRef.current, api) : undefined),
    // nodeId / nodeType re-mount the panel when the selection changes (params are read via ctxRef).
    [render, api, nodeId, nodeType], // eslint-disable-line react-hooks/exhaustive-deps
  );

  if (!ctx) return null;
  const frameUrl = !render && panel.panelUrl ? inspectorFrameUrl(panel.panelUrl, nodeType, nodeId) : undefined;

  return (
    <div className="space-y-1.5" data-lf-plugin-id={panel.id} data-lf-plugin-module={owner}>
      {panel.title && <div className="lf-plugin-label">{panel.title}</div>}
      {render ? (
        <DomMount mount={mount} owner={owner} where={`inspector panel '${panel.id}' render`} report={ctx.reportError} />
      ) : frameUrl ? (
        <PluginFrame
          url={frameUrl}
          title={panel.title || panel.id}
          className="w-full h-64 border-0 rounded-lg"
          style={{ background: 'var(--lf-plugin-bg)' }}
        />
      ) : null}
    </div>
  );
}
