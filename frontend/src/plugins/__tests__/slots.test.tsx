/**
 * (b) A fixture module registers into every slot (top bar, settings, inspector, modal) through the
 * real host import path, and each extension renders under its `data-lf-plugin-slot` anchor with
 * `data-lf-plugin-id` / `data-lf-plugin-module`.
 */
import { fireEvent, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import type { LatentFlowPluginAPI, PluginInspectorContext } from '../types';
import { inAct, moduleRecord, payload, renderHost, setModuleHooks, stubBackend } from './harness';

function fullModule(seen: { api?: LatentFlowPluginAPI; inspector?: PluginInspectorContext }) {
  return (api: LatentFlowPluginAPI) => {
    seen.api = api;
    api.registerTopBarAction({
      id: 'fx.action',
      label: 'Fixture Action',
      subtitle: 'Opens the fixture modal',
      icon: 'sparkles',
      accent: '#22c55e',
      renderModal: (container) => {
        container.appendChild(api.h('p', { className: 'lf-plugin-muted' }, 'fixture modal body'));
      },
    });
    api.registerSettingsSection({
      id: 'fx.settings',
      title: 'Fixture Settings',
      description: 'settings description',
      render: (container) => {
        container.appendChild(api.h('input', { className: 'lf-plugin-input', value: 'fixture setting' }));
      },
    });
    api.registerInspectorPanel({
      id: 'fx.inspector',
      title: 'Fixture Inspector',
      nodeTypes: ['fx_node'],
      render: (container, ctx) => {
        seen.inspector = ctx;
        container.appendChild(api.h('span', null, `inspecting ${ctx.nodeType}/${ctx.nodeId}`));
      },
    });
  };
}

describe('slot rendering', () => {
  it('renders a top bar action under the topbar anchor', async () => {
    const seen: { api?: LatentFlowPluginAPI } = {};
    setModuleHooks({ fx_full: fullModule(seen) });
    const body = payload([moduleRecord('fx_full')]);
    stubBackend(body);
    const host = await renderHost(body);
    const topbar = host.slot('topbar');
    expect(topbar).not.toBeNull();
    const btn = topbar!.querySelector<HTMLElement>('[data-lf-plugin-id="fx.action"]');
    expect(btn).not.toBeNull();
    expect(btn!.getAttribute('data-lf-plugin-module')).toBe('fx_full');
    expect(btn!.textContent).toContain('Fixture Action');
  });

  it('opens the modal under the modal anchor and closes it', async () => {
    const seen: { api?: LatentFlowPluginAPI } = {};
    setModuleHooks({ fx_full: fullModule(seen) });
    const body = payload([moduleRecord('fx_full')]);
    stubBackend(body);
    const host = await renderHost(body);
    expect(host.slot('modal')).toBeNull();
    await inAct(() => fireEvent.click(host.slot('topbar')!.querySelector('[data-lf-plugin-id="fx.action"]')!));
    const modal = host.slot('modal');
    expect(modal).not.toBeNull();
    const panel = modal!.querySelector<HTMLElement>('[data-lf-plugin-id="fx.action"]');
    expect(panel?.getAttribute('data-lf-plugin-module')).toBe('fx_full');
    expect(within(modal!).getByText('fixture modal body')).toBeTruthy();
    await inAct(() => seen.api!.closeModal());
    expect(host.slot('modal')).toBeNull();
  });

  it('opens a modal requested with api.openModal', async () => {
    const seen: { api?: LatentFlowPluginAPI } = {};
    setModuleHooks({ fx_full: fullModule(seen) });
    const body = payload([moduleRecord('fx_full')]);
    stubBackend(body);
    const host = await renderHost(body);
    await inAct(() =>
      seen.api!.openModal({
        id: 'fx.direct',
        title: 'Direct Modal',
        render: (c) => void c.appendChild(document.createTextNode('direct modal body')),
      }),
    );
    const modal = host.slot('modal');
    expect(modal?.querySelector('[data-lf-plugin-id="fx.direct"]')).not.toBeNull();
    expect(within(modal!).getByText('direct modal body')).toBeTruthy();
  });

  it('renders a settings section under the settings anchor', async () => {
    setModuleHooks({ fx_full: fullModule({}) });
    const body = payload([moduleRecord('fx_full')]);
    stubBackend(body);
    const host = await renderHost(body);
    const settings = host.slot('settings');
    expect(settings).not.toBeNull();
    const section = settings!.querySelector<HTMLElement>('[data-lf-plugin-id="fx.settings"]');
    expect(section).not.toBeNull();
    expect(section!.getAttribute('data-lf-plugin-module')).toBe('fx_full');
    expect(within(section!).getByText('Fixture Settings')).toBeTruthy();
    expect((section!.querySelector('input.lf-plugin-input') as HTMLInputElement | null)?.value).toBe('fixture setting');
    // the module card lists it as loaded with an active UI module
    const card = settings!.querySelector('.lf-plugin-card[data-lf-plugin-module="fx_full"]');
    expect(card?.querySelector('[data-lf-plugin-status="loaded"]')).not.toBeNull();
  });

  it('lists the declared dependencies the backend reports on the module card', async () => {
    setModuleHooks({ fx_deps: () => {} });
    const body = payload([
      moduleRecord('fx_deps', {
        declared_dependencies: { pyproject: ['einops>=0.8'], requirements_txt: ['numpy==2.0', 7 as unknown as string] },
      }),
    ]);
    stubBackend(body);
    const host = await renderHost(body);
    const card = host.slot('settings')!.querySelector<HTMLElement>('.lf-plugin-card[data-lf-plugin-module="fx_deps"]');
    expect(card?.textContent).toContain('einops>=0.8');
    expect(card?.textContent).toContain('numpy==2.0');
  });

  it('renders an inspector panel only for matching node types', async () => {
    const seen: { api?: LatentFlowPluginAPI; inspector?: PluginInspectorContext } = {};
    setModuleHooks({ fx_full: fullModule(seen) });
    const body = payload([moduleRecord('fx_full')]);
    stubBackend(body);
    const host = await renderHost(body, { nodeType: 'fx_node' });
    const inspector = host.slot('inspector');
    expect(inspector).not.toBeNull();
    expect(inspector!.hidden).toBe(false);
    const panel = inspector!.querySelector<HTMLElement>('[data-lf-plugin-id="fx.inspector"]');
    expect(panel?.getAttribute('data-lf-plugin-module')).toBe('fx_full');
    expect(within(panel!).getByText('inspecting fx_node/node-1')).toBeTruthy();
    expect(seen.inspector?.params).toEqual({ strength: 1 });
    expect(typeof seen.inspector?.onParamChange).toBe('function');

    await inAct(() => host.rerenderInspector('other_node'));
    const after = host.slot('inspector');
    expect(after).not.toBeNull();
    expect(after!.hidden).toBe(true);
    expect(after!.querySelector('[data-lf-plugin-id="fx.inspector"]')).toBeNull();
  });

  it('renders declarative specs (data only) as sandboxed iframes', async () => {
    const body = payload([moduleRecord('fx_decl', { web_entry: undefined })], {
      ui_extensions: [
        {
          id: 'fx_decl.top',
          title: 'Declarative Top',
          slot: 'topbar',
          panel_url: '/api/custom-modules/web/fx_decl/panel.html',
          module_folder: 'fx_decl',
        },
        {
          id: 'fx_decl.settings',
          title: 'Declarative Settings',
          slot: 'settings',
          panel_url: '/api/custom-modules/web/fx_decl/settings.html',
          module_folder: 'fx_decl',
        },
        {
          id: 'fx_decl.inspector',
          title: 'Declarative Inspector',
          slot: 'inspector',
          node_types: ['fx_node'],
          panel_url: '/api/custom-modules/web/fx_decl/inspector.html',
          module_folder: 'fx_decl',
        },
        {
          id: 'fx_decl.evil',
          title: 'Evil',
          slot: 'settings',
          panel_url: 'javascript:alert(1)',
          module_folder: 'fx_decl',
        },
      ],
    });
    stubBackend(body);
    const host = await renderHost(body, { nodeType: 'fx_node' });

    const settingsFrame = host.slot('settings')!.querySelector<HTMLIFrameElement>('[data-lf-plugin-id="fx_decl.settings"] iframe');
    expect(settingsFrame).not.toBeNull();
    expect(settingsFrame!.getAttribute('sandbox')).toBe('allow-scripts allow-forms');
    expect(settingsFrame!.getAttribute('src')).toBe('/api/custom-modules/web/fx_decl/settings.html');

    const inspectorFrame = host.slot('inspector')!.querySelector<HTMLIFrameElement>('[data-lf-plugin-id="fx_decl.inspector"] iframe');
    expect(inspectorFrame).not.toBeNull();
    expect(inspectorFrame!.getAttribute('src')).toBe(
      '/api/custom-modules/web/fx_decl/inspector.html?node_type=fx_node&node_id=node-1',
    );
    expect(inspectorFrame!.getAttribute('sandbox')).toBe('allow-scripts allow-forms');

    // a javascript: panel never becomes an iframe
    const evil = host.slot('settings')!.querySelector('[data-lf-plugin-id="fx_decl.evil"]');
    expect(evil?.querySelector('iframe')).toBeFalsy();

    await inAct(() => fireEvent.click(host.slot('topbar')!.querySelector('[data-lf-plugin-id="fx_decl.top"]')!));
    const modalFrame = host.slot('modal')?.querySelector<HTMLIFrameElement>('iframe');
    expect(modalFrame?.getAttribute('src')).toBe('/api/custom-modules/web/fx_decl/panel.html');
    expect(modalFrame?.getAttribute('sandbox')).toBe('allow-scripts allow-forms');
  });

  it('passes the module API to onClick', async () => {
    const onClick = vi.fn();
    setModuleHooks({
      fx_click: (api) => api.registerTopBarAction({ id: 'fx.click', label: 'Click', onClick }),
    });
    const body = payload([moduleRecord('fx_click')]);
    stubBackend(body);
    const host = await renderHost(body);
    await inAct(() => fireEvent.click(host.slot('topbar')!.querySelector('[data-lf-plugin-id="fx.click"]')!));
    expect(onClick).toHaveBeenCalledTimes(1);
    expect((onClick.mock.calls[0][0] as LatentFlowPluginAPI).moduleFolder).toBe('fx_click');
  });
});
