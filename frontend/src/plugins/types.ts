/**
 * Public types of the LatentFlow custom-module (plugin) UI API.
 *
 * TRUST MODEL (read before relying on any of this):
 * a module's `web/index.js` is imported into the Studio page and runs with full page privileges,
 * exactly like its Python runs with full backend privileges. Installing a module means running its
 * code. Nothing here is a security sandbox for module JavaScript. What the host does guarantee:
 *   - data-only modules (assets, templates, locales, declarative panels) never gain code execution
 *     in the page: declarative panels render only in sandboxed iframes;
 *   - one module cannot overwrite another module's registrations by reusing an id;
 *   - a throwing module never unmounts or blanks the Studio (every callback is isolated);
 *   - operators have a kill switch (safe mode: `?safe_mode=1` or Settings -> Plugins);
 *   - the API handed to modules is versioned (`PLUGIN_API_VERSION`) and frozen, and changes to it
 *     are additive within a major version.
 */

/** Frontend plugin API version. Bump the minor for additive changes, the major for breaking ones. */
export const PLUGIN_API_VERSION = '1.0';

export interface UIExtensionWire {
  id: string;
  title: string;
  subtitle?: string;
  icon?: string;
  accent?: string;
  slot?: 'topbar' | 'settings' | 'inspector' | string;
  panel_url?: string;
  /**
   * Ignored by the frontend on purpose. `web/index.js` (the record's `web_entry`) is the single
   * script entry point of a module; declarative specs are data only and never load scripts.
   */
  script_url?: string;
  node_types?: string[];
  max_width?: string;
  module_folder?: string;
}

export interface CustomModuleRecord {
  folder: string;
  name: string;
  version: string;
  description: string;
  path: string;
  has_requirements: boolean;
  has_pyproject: boolean;
  status: 'loaded' | 'missing_dependency' | 'error' | 'disabled' | 'incompatible' | string;
  error: string | null;
  templates_loaded: number;
  locales_loaded: number;
  assets_loaded: number;
  asset_types?: string[];
  web_entry?: string;
  ui_extensions?: UIExtensionWire[];
  /** Non-fatal problems reported by the backend (optional, API >= 1.0). */
  warnings?: string[];
  /** Dependencies the module declares, read as text for operator audit (optional, API >= 1.0). */
  declared_dependencies?: { pyproject?: string[]; requirements_txt?: string[] };
  /** Legacy fallback; the backend sends `declared_dependencies`. */
  dependencies?: string[];
}

export interface PluginInspectorContext {
  nodeType: string;
  nodeId: string;
  params: Record<string, unknown>;
  onParamChange: (nodeId: string, key: string, value: unknown) => void;
}

/** What a render callback (or `setup`) may return: nothing, or a function that undoes its work. */
export type PluginCleanup = void | (() => void);

export interface PluginModalSpec {
  id: string;
  title: string;
  subtitle?: string;
  icon?: string;
  accent?: string;
  maxWidth?: string;
  panelUrl?: string;
  /** Set by the host to the module that opened the modal; a value passed by a module is ignored. */
  moduleFolder?: string;
  render?: (container: HTMLElement, api: LatentFlowPluginAPI) => PluginCleanup;
}

export interface PluginTopBarAction {
  id: string;
  label: string;
  subtitle?: string;
  icon?: string;
  accent?: string;
  /** Set by the host to the registering module; a value passed by a module is ignored. */
  moduleFolder?: string;
  maxWidth?: string;
  panelUrl?: string;
  renderModal?: (container: HTMLElement, api: LatentFlowPluginAPI) => PluginCleanup;
  onClick?: (api: LatentFlowPluginAPI) => void;
}

export interface PluginSettingsSection {
  id: string;
  title: string;
  description?: string;
  /** Set by the host to the registering module; a value passed by a module is ignored. */
  moduleFolder?: string;
  panelUrl?: string;
  render?: (container: HTMLElement, api: LatentFlowPluginAPI) => PluginCleanup;
}

export interface PluginInspectorPanel {
  id: string;
  title?: string;
  /** Node types the panel attaches to; `'*'` matches every node. Defaults to `[]` (matches none). */
  nodeTypes: string[];
  /** Set by the host to the registering module; a value passed by a module is ignored. */
  moduleFolder?: string;
  /** Declarative panels (pyproject / UIExtensionSpec slot="inspector") use a sandboxed iframe. */
  panelUrl?: string;
  render?: (container: HTMLElement, ctx: PluginInspectorContext, api: LatentFlowPluginAPI) => PluginCleanup;
}

export type HyperscriptChild = Node | string | number | boolean | null | undefined | HyperscriptChild[];

export type PluginThemeId = 'obsidian' | 'midnight' | 'oled' | 'light' | string;

/** Resolved values of the stable `--lf-plugin-*` CSS variables for the current theme. */
export interface PluginThemeTokens {
  bg: string;
  surface: string;
  border: string;
  text: string;
  muted: string;
  accent: string;
  danger: string;
  radius: string;
}

export interface PluginThemeInfo {
  id: PluginThemeId;
  tokens: PluginThemeTokens;
}

export interface LatentFlowPluginAPI {
  registerTopBarAction: (action: PluginTopBarAction) => void;
  registerSettingsSection: (section: PluginSettingsSection) => void;
  registerInspectorPanel: (panel: PluginInspectorPanel) => void;
  openModal: (spec: PluginModalSpec) => void;
  closeModal: () => void;
  fetchJson: <T = unknown>(url: string, init?: RequestInit) => Promise<T>;
  h: (tag: string, props?: Record<string, unknown> | null, ...children: HyperscriptChild[]) => HTMLElement;
  /** API version (`PLUGIN_API_VERSION`). Added in 1.0. */
  readonly version: string;
  /** Folder of the module this API object belongs to (`''` for the host's own object). Added in 1.0. */
  readonly moduleFolder: string;
  /** Current theme id and resolved `--lf-plugin-*` tokens (read on every access). Added in 1.0. */
  readonly theme: PluginThemeInfo;
  /** Called when the Studio theme or accent changes. Returns an unsubscribe function. Added in 1.0. */
  onThemeChange: (cb: (theme: PluginThemeInfo) => void) => () => void;
}

/** Shape of a module's `web/index.js` exports that the host understands. */
export interface PluginWebModule {
  setup?: (api: LatentFlowPluginAPI) => unknown;
  default?: (api: LatentFlowPluginAPI) => unknown;
  /** Optional: called before the module is set up again (Reload) so it can undo side effects. */
  teardown?: (api: LatentFlowPluginAPI) => unknown;
}

/** One runtime error the host caught from a module callback. */
export interface PluginRuntimeError {
  where: string;
  message: string;
  at: number;
}
