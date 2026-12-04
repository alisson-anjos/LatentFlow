/**
 * Pure helpers of the plugin host: DOM builder, input validation for plain-JS callers,
 * URL gating, owner-checked registries, fetchJson, safe mode and theme token lookup.
 * Nothing here touches React; PluginHost.tsx wires it up.
 */
import {
  PLUGIN_API_VERSION,
  type HyperscriptChild,
  type PluginInspectorPanel,
  type PluginModalSpec,
  type PluginSettingsSection,
  type PluginThemeInfo,
  type PluginTopBarAction,
} from './types';

export const LOG_PREFIX = '[custom_modules]';

/** Only module web files served by the backend may be framed or imported from the Studio origin. */
export const MODULE_WEB_PREFIX = '/api/custom-modules/web/';

// ---------------------------------------------------------------------------------------------
// DOM builder (`api.h`)
// ---------------------------------------------------------------------------------------------

export type ListenerWrapper = (fn: (this: unknown, ev: Event) => unknown) => EventListener;

export function createDomElement(
  wrapListener: ListenerWrapper | null,
  tag: string,
  props?: Record<string, unknown> | null,
  ...children: HyperscriptChild[]
): HTMLElement {
  const el = document.createElement(tag);
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === 'className' || k === 'class') {
        el.className = String(v);
      } else if (k === 'style' && typeof v === 'object') {
        Object.assign(el.style, v);
      } else if (k === 'dataset' && typeof v === 'object') {
        Object.assign(el.dataset, v as Record<string, string>);
      } else if (k.startsWith('on') && typeof v === 'function') {
        const fn = v as (this: unknown, ev: Event) => unknown;
        el.addEventListener(k.slice(2).toLowerCase(), wrapListener ? wrapListener(fn) : (fn as EventListener));
      } else if (k in el && typeof v === 'boolean') {
        (el as unknown as Record<string, unknown>)[k] = v;
      } else if (k === 'value' && (tag === 'input' || tag === 'textarea' || tag === 'select')) {
        (el as HTMLInputElement).value = String(v);
      } else {
        el.setAttribute(k, v === true ? '' : String(v));
      }
    }
  }
  const append = (child: HyperscriptChild) => {
    if (child === null || child === undefined || typeof child === 'boolean') return;
    if (Array.isArray(child)) {
      child.forEach(append);
    } else if (child instanceof Node) {
      el.appendChild(child);
    } else {
      el.appendChild(document.createTextNode(String(child)));
    }
  };
  children.forEach(append);
  return el;
}

// ---------------------------------------------------------------------------------------------
// Value validation (modules are plain JS: never trust shapes)
// ---------------------------------------------------------------------------------------------

export function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message || err.name;
  try {
    return typeof err === 'string' ? err : JSON.stringify(err);
  } catch {
    return String(err);
  }
}

const HEX_RE = /^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i;

/** Returns a 6-digit `#rrggbb` color, or `null` when `value` is not a 3/6-digit hex color. */
export function normalizeHex(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const v = value.trim();
  if (!HEX_RE.test(v)) return null;
  if (v.length === 4) return `#${v[1]}${v[1]}${v[2]}${v[2]}${v[3]}${v[3]}`.toLowerCase();
  return v.toLowerCase();
}

export const DEFAULT_ACCENT = '#38bdf8';

/** `#rrggbb` + 2-digit alpha suffix; always valid because the base is normalized first. */
export function accentWithAlpha(accent: unknown, alphaHex: string): string {
  return `${normalizeHex(accent) ?? DEFAULT_ACCENT}${alphaHex}`;
}

// Keep in sync with _CSS_LEN_RE in backend/latentflow/core/custom_modules.py.
const CSS_LENGTH_RE = /^\d{1,5}(?:\.\d{1,3})?(?:px|rem|em|vw|vh|%)$/;

function cssLength(value: unknown): string | undefined {
  return typeof value === 'string' && CSS_LENGTH_RE.test(value.trim()) ? value.trim() : undefined;
}

function str(value: unknown): string | undefined {
  if (typeof value === 'string') return value;
  if (typeof value === 'number') return String(value);
  return undefined;
}

function fn<F>(value: unknown): F | undefined {
  return typeof value === 'function' ? (value as F) : undefined;
}

/** Drops keys whose value is `undefined` so an owner-checked merge never erases earlier fields. */
function compact<T extends object>(obj: T): T {
  const out = {} as Record<string, unknown>;
  for (const [k, v] of Object.entries(obj)) if (v !== undefined) out[k] = v;
  return out as unknown as T;
}

/**
 * Gate for every URL rendered in an iframe.
 * Allowed: same-origin `/api/custom-modules/web/...` (after URL normalization, so `..` cannot escape),
 * or an absolute http(s) URL exactly as the backend passed it through (the backend gates those).
 * Never: `javascript:`, `data:`, `blob:`, protocol-relative URLs, or other same-origin paths.
 */
export function sanitizePanelUrl(raw: unknown): string | undefined {
  if (typeof raw !== 'string') return undefined;
  const value = raw.trim();
  if (!value) return undefined;
  let url: URL;
  try {
    url = new URL(value, window.location.origin);
  } catch {
    return undefined;
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return undefined;
  if (url.origin === window.location.origin) {
    return url.pathname.startsWith(MODULE_WEB_PREFIX) ? `${url.pathname}${url.search}${url.hash}` : undefined;
  }
  return /^https?:\/\//i.test(value) ? url.href : undefined;
}

/** A module's script entry must be its own same-origin `/api/custom-modules/web/<folder>/` file. */
export function sanitizeWebEntry(raw: unknown, folder: string): string | undefined {
  if (typeof raw !== 'string' || !raw.trim() || !folder) return undefined;
  let url: URL;
  try {
    url = new URL(raw.trim(), window.location.origin);
  } catch {
    return undefined;
  }
  if (url.origin !== window.location.origin) return undefined;
  const prefix = `${MODULE_WEB_PREFIX}${encodeURIComponent(folder)}/`;
  const plainPrefix = `${MODULE_WEB_PREFIX}${folder}/`;
  if (!url.pathname.startsWith(prefix) && !url.pathname.startsWith(plainPrefix)) return undefined;
  return `${url.pathname}${url.search}`;
}

function warnDrop(kind: string, owner: string, reason: string, value: unknown): null {
  console.warn(`${LOG_PREFIX} ${owner || 'host'}: ignored ${kind} registration (${reason}).`, value);
  return null;
}

function idOf(raw: Record<string, unknown>): string | null {
  return typeof raw.id === 'string' && raw.id.trim() ? raw.id.trim() : null;
}

/**
 * The value an entry keeps when an upgrade omits its label / title: the owner's existing entry
 * (e.g. the declarative title from Python), else the id. A partial upgrade never resets it.
 */
function previousOwned<T extends { moduleFolder?: string }>(
  existing: Map<string, T> | undefined,
  id: string,
  owner: string,
): T | undefined {
  const prev = existing?.get(id);
  return prev && (prev.moduleFolder ?? '') === owner ? prev : undefined;
}

export function normalizeTopBarAction(
  raw: unknown,
  owner: string,
  existing?: Map<string, PluginTopBarAction>,
): PluginTopBarAction | null {
  if (!raw || typeof raw !== 'object') return warnDrop('top bar action', owner, 'not an object', raw);
  const r = raw as Record<string, unknown>;
  const id = idOf(r);
  if (!id) return warnDrop('top bar action', owner, 'missing string id', raw);
  return compact<PluginTopBarAction>({
    id,
    label: str(r.label) ?? str(r.title) ?? previousOwned(existing, id, owner)?.label ?? id,
    subtitle: str(r.subtitle),
    icon: str(r.icon),
    accent: normalizeHex(r.accent) ?? undefined,
    moduleFolder: owner,
    maxWidth: cssLength(r.maxWidth),
    panelUrl: sanitizePanelUrl(r.panelUrl),
    renderModal: fn<PluginTopBarAction['renderModal']>(r.renderModal),
    onClick: fn<PluginTopBarAction['onClick']>(r.onClick),
  });
}

export function normalizeSettingsSection(
  raw: unknown,
  owner: string,
  existing?: Map<string, PluginSettingsSection>,
): PluginSettingsSection | null {
  if (!raw || typeof raw !== 'object') return warnDrop('settings section', owner, 'not an object', raw);
  const r = raw as Record<string, unknown>;
  const id = idOf(r);
  if (!id) return warnDrop('settings section', owner, 'missing string id', raw);
  return compact<PluginSettingsSection>({
    id,
    title: str(r.title) ?? previousOwned(existing, id, owner)?.title ?? id,
    description: str(r.description),
    moduleFolder: owner,
    panelUrl: sanitizePanelUrl(r.panelUrl),
    render: fn<PluginSettingsSection['render']>(r.render),
  });
}

export function normalizeInspectorPanel(raw: unknown, owner: string): PluginInspectorPanel | null {
  if (!raw || typeof raw !== 'object') return warnDrop('inspector panel', owner, 'not an object', raw);
  const r = raw as Record<string, unknown>;
  const id = idOf(r);
  if (!id) return warnDrop('inspector panel', owner, 'missing string id', raw);
  const nodeTypes = Array.isArray(r.nodeTypes) ? r.nodeTypes.filter((x): x is string => typeof x === 'string') : [];
  const render = fn<PluginInspectorPanel['render']>(r.render);
  const panelUrl = sanitizePanelUrl(r.panelUrl);
  if (!render && !panelUrl) return warnDrop('inspector panel', owner, 'needs a render function or panelUrl', raw);
  return compact<PluginInspectorPanel>({
    id,
    title: str(r.title),
    nodeTypes,
    moduleFolder: owner,
    panelUrl,
    render,
  });
}

export function normalizeModalSpec(raw: unknown, owner: string): PluginModalSpec | null {
  if (!raw || typeof raw !== 'object') return warnDrop('modal', owner, 'not an object', raw);
  const r = raw as Record<string, unknown>;
  const id = idOf(r);
  if (!id) return warnDrop('modal', owner, 'missing string id', raw);
  return compact<PluginModalSpec>({
    id,
    title: str(r.title) ?? id,
    subtitle: str(r.subtitle),
    icon: str(r.icon),
    accent: normalizeHex(r.accent) ?? undefined,
    maxWidth: cssLength(r.maxWidth),
    panelUrl: sanitizePanelUrl(r.panelUrl),
    moduleFolder: owner,
    render: fn<PluginModalSpec['render']>(r.render),
  });
}

// ---------------------------------------------------------------------------------------------
// Owner-checked registry (one helper for top bar actions, settings sections and inspector panels)
// ---------------------------------------------------------------------------------------------

/**
 * Inserts or updates `item` by id. An id already owned by a different module is rejected, so one
 * module cannot replace another module's (or the host's) entry. The same owner may upgrade its own
 * entry (e.g. web/index.js adding `renderModal` to a declarative top bar spec with the same id).
 */
export function upsertOwned<T extends { id: string; moduleFolder?: string }>(
  map: Map<string, T>,
  item: T,
  kind: string,
): boolean {
  const existing = map.get(item.id);
  const owner = item.moduleFolder ?? '';
  if (existing && (existing.moduleFolder ?? '') !== owner) {
    console.warn(
      `${LOG_PREFIX} ${kind} '${item.id}' is owned by '${existing.moduleFolder || 'host'}'; ` +
        `registration from '${owner || 'host'}' rejected.`,
    );
    return false;
  }
  map.set(item.id, existing ? { ...existing, ...item } : item);
  return true;
}

// ---------------------------------------------------------------------------------------------
// fetchJson
// ---------------------------------------------------------------------------------------------

/** Same-origin JSON helper. Reads the body once; 204 / empty bodies resolve to `undefined`. */
export async function fetchJson<T = unknown>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers || {});
  if (typeof init?.body === 'string' && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const res = await fetch(url, { ...init, headers });
  const text = res.status === 204 || res.status === 205 ? '' : await res.text();
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    if (text) {
      try {
        const body = JSON.parse(text) as { detail?: unknown };
        if (body && body.detail !== undefined && body.detail !== null) {
          detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
        } else {
          detail = text.slice(0, 240);
        }
      } catch {
        detail = text.slice(0, 240);
      }
    }
    throw new Error(detail);
  }
  if (!text.trim()) return undefined as T;
  return JSON.parse(text) as T;
}

// ---------------------------------------------------------------------------------------------
// Versioning, safe mode, theme
// ---------------------------------------------------------------------------------------------

function major(version: string): string {
  return version.split('.')[0]?.trim() ?? '';
}

/** `true` when the backend did not send a version (older backend) or the majors match. */
export function isApiCompatible(backendVersion: unknown): boolean {
  if (backendVersion === undefined || backendVersion === null || backendVersion === '') return true;
  return major(String(backendVersion)) === major(PLUGIN_API_VERSION);
}

export const SAFE_MODE_STORAGE_KEY = 'latentflow_plugins_safe_mode';

export function safeModeFromUrl(): boolean {
  try {
    const v = new URLSearchParams(window.location.search).get('safe_mode');
    return v === '1' || v === 'true';
  } catch {
    return false;
  }
}

export function safeModeFromStorage(): boolean {
  try {
    return localStorage.getItem(SAFE_MODE_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

/** Persists the safe mode switch and reloads the page (module JS cannot be un-imported). */
export function setSafeModeAndReload(on: boolean): void {
  try {
    if (on) localStorage.setItem(SAFE_MODE_STORAGE_KEY, '1');
    else localStorage.removeItem(SAFE_MODE_STORAGE_KEY);
  } catch {
    // storage unavailable: the URL parameter still works
  }
  const url = new URL(window.location.href);
  if (!on) url.searchParams.delete('safe_mode');
  if (url.toString() === window.location.href) window.location.reload();
  else window.location.assign(url.toString());
}

const TOKEN_NAMES = ['bg', 'surface', 'border', 'text', 'muted', 'accent', 'danger', 'radius'] as const;

export function readThemeInfo(): PluginThemeInfo {
  const root = document.documentElement;
  const style = getComputedStyle(root);
  const tokens = {} as Record<(typeof TOKEN_NAMES)[number], string>;
  for (const name of TOKEN_NAMES) tokens[name] = style.getPropertyValue(`--lf-plugin-${name}`).trim();
  return Object.freeze({ id: root.dataset.theme || 'obsidian', tokens: Object.freeze(tokens) });
}
