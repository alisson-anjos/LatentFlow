/**
 * Shared harness for the plugin contract tests: a fake `/api/custom-modules` backend, module hooks
 * for the `_probe` fixture, and the real PluginHostProvider with all four slots mounted the way
 * the Studio mounts them (top bar, settings, inspector, modal portal).
 */
import { act, render, waitFor } from '@testing-library/react';
import { expect, vi } from 'vitest';
import {
  PluginHostProvider,
  PluginInspectorSlot,
  PluginModalHost,
  PluginSettingsPanel,
  PluginTopBarSlot,
  usePluginHost,
} from '../PluginHost';
import type { CustomModuleRecord, LatentFlowPluginAPI, UIExtensionWire } from '../types';

export type ModuleHook = (api: LatentFlowPluginAPI) => unknown;

/** Sets what each fixture module's setup(api) does, keyed by module folder. */
export function setModuleHooks(hooks: Record<string, ModuleHook>): void {
  globalThis.__LF_TEST_HOOKS__ = { ...(globalThis.__LF_TEST_HOOKS__ ?? {}), ...hooks };
}

export function moduleRecord(folder: string, overrides: Partial<CustomModuleRecord> = {}): CustomModuleRecord {
  return {
    folder,
    name: folder,
    version: '0.0.1',
    description: `fixture ${folder}`,
    path: `/fixtures/custom_modules/${folder}`,
    has_requirements: false,
    has_pyproject: false,
    status: 'loaded',
    error: null,
    templates_loaded: 0,
    locales_loaded: 0,
    assets_loaded: 0,
    asset_types: [],
    web_entry: `/api/custom-modules/web/${folder}/index.js`,
    ui_extensions: [],
    warnings: [],
    ...overrides,
  };
}

export interface BackendPayload {
  api_version?: string;
  modules: CustomModuleRecord[];
  ui_extensions?: UIExtensionWire[];
  asset_types?: string[];
}

export function payload(modules: CustomModuleRecord[], extra: Partial<BackendPayload> = {}): BackendPayload {
  return { api_version: '1.0', modules, ui_extensions: [], asset_types: [], ...extra };
}

/** Minimal Response stand-in covering what PluginHost and fetchJson read. */
export function jsonResponse(body: unknown, status = 200) {
  const text = body === undefined ? '' : JSON.stringify(body);
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => JSON.parse(text),
    text: async () => text,
  };
}

function pathOf(input: unknown): string {
  const raw =
    typeof input === 'string'
      ? input
      : input instanceof URL
        ? input.href
        : input && typeof (input as { url?: unknown }).url === 'string'
          ? (input as { url: string }).url
          : String(input);
  return raw.replace(/^https?:\/\/[^/]+/, '').split('?')[0];
}

/** Stubs global fetch: `/api/custom-modules` returns `body`; `routes` maps other paths to JSON. */
export function stubBackend(body: BackendPayload, routes: Record<string, unknown> = {}) {
  const fetchMock = vi.fn(async (input: unknown) => {
    const p = pathOf(input);
    if (p === '/api/custom-modules') return jsonResponse(body);
    if (Object.prototype.hasOwnProperty.call(routes, p)) return jsonResponse(routes[p]);
    return jsonResponse({ detail: `not found: ${p}` }, 404);
  });
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

export type HostContext = NonNullable<ReturnType<typeof usePluginHost>>;

export interface RenderedHost {
  ctx: () => HostContext;
  slot: (name: 'topbar' | 'modal' | 'settings' | 'inspector') => HTMLElement | null;
  rerenderInspector: (nodeType: string) => void;
}

/**
 * Renders the real provider with every slot, then waits until the initial load finished
 * (module list applied and every web/index.js imported and set up).
 */
export async function renderHost(body: BackendPayload, opts: { nodeType?: string } = {}): Promise<RenderedHost> {
  const ref: { current: ReturnType<typeof usePluginHost> } = { current: null };
  function Probe() {
    ref.current = usePluginHost();
    return null;
  }
  const tree = (nodeType: string) => (
    <PluginHostProvider enabled>
      <Probe />
      <div data-testid="studio-sibling">core studio content</div>
      <header data-testid="topbar-host">
        <PluginTopBarSlot />
      </header>
      <section data-testid="settings-host">
        <PluginSettingsPanel />
      </section>
      <aside data-testid="inspector-host">
        <PluginInspectorSlot nodeType={nodeType} nodeId="node-1" params={{ strength: 1 }} onParamChange={() => {}} />
      </aside>
      <PluginModalHost />
    </PluginHostProvider>
  );
  const utils = render(tree(opts.nodeType ?? 'fx_node'));
  await waitForLoad(() => ref.current, body.modules.length);
  return {
    ctx: () => {
      if (!ref.current) throw new Error('PluginHostProvider context is missing');
      return ref.current;
    },
    slot: (name) => document.querySelector<HTMLElement>(`[data-lf-plugin-slot="${name}"]`),
    rerenderInspector: (nodeType: string) => utils.rerender(tree(nodeType)),
  };
}

export async function waitForLoad(get: () => ReturnType<typeof usePluginHost>, moduleCount: number): Promise<void> {
  await waitFor(() => {
    const ctx = get();
    expect(ctx).toBeTruthy();
    expect(vi.mocked(fetch)).toHaveBeenCalled();
    expect(ctx!.modules.length).toBe(moduleCount);
    expect(ctx!.loading).toBe(false);
  });
  // let state updates queued by the last setup() settle
  await act(async () => {});
}

/** Runs `fn` inside act() so registrations made outside setup() re-render the slots. */
export async function inAct(fn: () => unknown): Promise<void> {
  await act(async () => {
    await fn();
  });
}
