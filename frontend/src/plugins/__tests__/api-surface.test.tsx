/**
 * (a) API surface contract: the object a module's setup(api) receives is the frozen v1 API.
 *
 * If this fails after a core change, that change breaks community modules. Removing or renaming a
 * member needs a PLUGIN_API_VERSION major bump and a documented migration. Adding a member is a
 * minor bump: add it to FROZEN_V1_API below on purpose (never remove entries within major 1).
 */
import { describe, expect, it } from 'vitest';
import * as PluginHostModule from '../PluginHost';
import { PLUGIN_API_VERSION } from '../types';
import { isApiCompatible, SAFE_MODE_STORAGE_KEY } from '../utils';
import type { LatentFlowPluginAPI } from '../types';
import { inAct, moduleRecord, payload, renderHost, setModuleHooks, stubBackend } from './harness';

const FROZEN_V1_API = [
  'closeModal',
  'fetchJson',
  'h',
  'moduleFolder',
  'onThemeChange',
  'openModal',
  'registerInspectorPanel',
  'registerSettingsSection',
  'registerTopBarAction',
  'theme',
  'version',
].sort();

const FROZEN_V1_METHODS = [
  'closeModal',
  'fetchJson',
  'h',
  'onThemeChange',
  'openModal',
  'registerInspectorPanel',
  'registerSettingsSection',
  'registerTopBarAction',
];

const THEME_TOKENS = ['accent', 'bg', 'border', 'danger', 'muted', 'radius', 'surface', 'text'];

/** Public exports of PluginHost.tsx that core components and modules' docs rely on. */
const FROZEN_HOST_EXPORTS = [
  'PLUGIN_API_VERSION',
  'PluginErrorBoundary',
  'PluginFailedNotice',
  'PluginHostProvider',
  'PluginInspectorSlot',
  'PluginModalHost',
  'PluginSettingsPanel',
  'PluginTopBarSlot',
  'useHasCustomNodeAsset',
  'usePluginHost',
];

async function captureApi(folder = 'fx_api'): Promise<{ api: LatentFlowPluginAPI; host: Awaited<ReturnType<typeof renderHost>> }> {
  const seen: LatentFlowPluginAPI[] = [];
  setModuleHooks({ [folder]: (api) => void seen.push(api) });
  const body = payload([moduleRecord(folder)]);
  stubBackend(body);
  const host = await renderHost(body);
  expect(seen).toHaveLength(1);
  return { api: seen[0], host };
}

describe('plugin API v1 surface', () => {
  it('declares API version 1.x', () => {
    expect(PLUGIN_API_VERSION).toMatch(/^1\.\d+$/);
    expect(PluginHostModule.PLUGIN_API_VERSION).toBe(PLUGIN_API_VERSION);
  });

  it('keeps every public PluginHost export', () => {
    for (const name of FROZEN_HOST_EXPORTS) {
      expect(PluginHostModule, `PluginHost.tsx must export ${name}`).toHaveProperty(name);
      expect((PluginHostModule as Record<string, unknown>)[name]).toBeTruthy();
    }
  });

  it('gives setup() exactly the frozen v1 member set', async () => {
    const { api, host } = await captureApi('fx_api');
    expect(Object.keys(api).sort()).toEqual(FROZEN_V1_API);
    for (const name of FROZEN_V1_METHODS) {
      expect(typeof (api as unknown as Record<string, unknown>)[name], `api.${name}`).toBe('function');
    }
    expect(api.version).toBe(PLUGIN_API_VERSION);
    expect(api.moduleFolder).toBe('fx_api');
    expect(host.ctx().webStates.fx_api).toBe('active');
  });

  it('hands the host its own object with the same member set', async () => {
    const { host } = await captureApi('fx_api');
    expect(Object.keys(host.ctx().api).sort()).toEqual(FROZEN_V1_API);
    expect(host.ctx().api.moduleFolder).toBe('');
  });

  it('freezes the API object', async () => {
    const { api } = await captureApi('fx_api');
    expect(Object.isFrozen(api)).toBe(true);
    expect(() => {
      (api as unknown as Record<string, unknown>).registerTopBarAction = () => {};
    }).toThrow(TypeError);
  });

  it('exposes theme tokens and theme change subscriptions', async () => {
    const { api } = await captureApi('fx_api');
    const theme = api.theme;
    expect(typeof theme.id).toBe('string');
    expect(Object.keys(theme.tokens).sort()).toEqual(THEME_TOKENS);
    const unsubscribe = api.onThemeChange(() => {});
    expect(typeof unsubscribe).toBe('function');
    unsubscribe();
    // a non-function is refused without throwing
    expect(typeof api.onThemeChange(42 as unknown as () => void)).toBe('function');
  });

  it('builds DOM with h() and keeps fetchJson promise based', async () => {
    const { api } = await captureApi('fx_api');
    const el = api.h('div', { className: 'lf-plugin-card', dataset: { probe: 'x' } }, 'hello', api.h('span', null, 1));
    expect(el).toBeInstanceOf(HTMLElement);
    expect(el.className).toBe('lf-plugin-card');
    expect(el.dataset.probe).toBe('x');
    expect(el.textContent).toBe('hello1');
    const pending = api.fetchJson('/api/custom-modules');
    expect(typeof pending.then).toBe('function');
    await pending;
  });

  it('ignores invalid registrations from plain JS without throwing', async () => {
    const { api, host } = await captureApi('fx_api');
    await inAct(() => {
      const loose = api as unknown as Record<string, (x: unknown) => void>;
      loose.registerTopBarAction(null);
      loose.registerTopBarAction({ label: 'no id' });
      loose.registerSettingsSection(7);
      loose.registerInspectorPanel({ id: 'no-render-no-url' });
      loose.openModal('nope');
    });
    expect(host.ctx().topBarActions).toHaveLength(0);
    expect(host.ctx().settingsSections).toHaveLength(0);
    expect(host.ctx().inspectorPanels).toHaveLength(0);
    expect(host.ctx().activeModal).toBeNull();
  });

  it('makes an API object from before a reload stale', async () => {
    const seen: LatentFlowPluginAPI[] = [];
    setModuleHooks({ fx_reload: (api) => void seen.push(api) });
    const body = payload([moduleRecord('fx_reload')]);
    stubBackend(body);
    const host = await renderHost(body);
    await inAct(() => host.ctx().reloadModules());
    expect(seen).toHaveLength(2);
    expect(seen[1]).not.toBe(seen[0]);
    await inAct(() => seen[0].registerTopBarAction({ id: 'stale', label: 'Stale' }));
    expect(host.ctx().topBarActions.find((a) => a.id === 'stale')).toBeUndefined();
    await inAct(() => seen[1].registerTopBarAction({ id: 'fresh', label: 'Fresh' }));
    expect(host.ctx().topBarActions.find((a) => a.id === 'fresh')).toBeDefined();
  });
});

describe('plugin API versioning and safe mode', () => {
  it('treats a missing backend version as compatible and a different major as not', () => {
    expect(isApiCompatible(undefined)).toBe(true);
    expect(isApiCompatible('1.7')).toBe(true);
    expect(isApiCompatible('2.0')).toBe(false);
  });

  it('does not run module JS when the backend API major differs', async () => {
    let ran = false;
    setModuleHooks({ fx_future: () => void (ran = true) });
    const body = payload([moduleRecord('fx_future')], { api_version: '2.0' });
    stubBackend(body);
    const host = await renderHost(body);
    expect(ran).toBe(false);
    expect(host.ctx().webStates.fx_future).toBe('api_mismatch');
    expect(host.ctx().apiCompatible).toBe(false);
    expect(document.querySelector('[data-lf-plugin-api-mismatch]')).not.toBeNull();
  });

  it('does not run module JS in safe mode but keeps declarative specs', async () => {
    localStorage.setItem(SAFE_MODE_STORAGE_KEY, '1');
    let ran = false;
    setModuleHooks({ fx_safe: () => void (ran = true) });
    const body = payload([moduleRecord('fx_safe')], {
      ui_extensions: [
        {
          id: 'fx_safe.panel',
          title: 'Safe Panel',
          slot: 'topbar',
          panel_url: '/api/custom-modules/web/fx_safe/panel.html',
          module_folder: 'fx_safe',
        },
      ],
    });
    stubBackend(body);
    const host = await renderHost(body);
    expect(ran).toBe(false);
    expect(host.ctx().safeMode.active).toBe(true);
    expect(host.ctx().webStates.fx_safe).toBe('safe_mode');
    expect(document.querySelector('[data-lf-plugin-safe-mode="on"]')).not.toBeNull();
    expect(host.slot('topbar')?.querySelector('[data-lf-plugin-id="fx_safe.panel"]')).not.toBeNull();
  });

  it('skips disabled and incompatible modules entirely', async () => {
    let ran = 0;
    setModuleHooks({ fx_off: () => void ran++, fx_old: () => void ran++ });
    const body = payload([moduleRecord('fx_off', { status: 'disabled' }), moduleRecord('fx_old', { status: 'incompatible' })], {
      ui_extensions: [{ id: 'fx_off.btn', title: 'Off', slot: 'topbar', module_folder: 'fx_off' }],
    });
    stubBackend(body);
    const host = await renderHost(body);
    expect(ran).toBe(0);
    expect(host.ctx().topBarActions).toHaveLength(0);
    expect(document.querySelector('[data-lf-plugin-status="disabled"]')).not.toBeNull();
    expect(document.querySelector('[data-lf-plugin-status="incompatible"]')).not.toBeNull();
  });
});
