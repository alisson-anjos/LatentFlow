/**
 * (c) A broken module never unmounts its siblings or blanks the Studio: throwing setup(), render
 * callbacks and click handlers are caught, shown as a localized notice and listed in Settings.
 */
import { fireEvent, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { LatentFlowPluginAPI } from '../types';
import { inAct, moduleRecord, payload, renderHost, setModuleHooks, stubBackend } from './harness';

function goodModule(api: LatentFlowPluginAPI) {
  api.registerTopBarAction({ id: 'good.action', label: 'Good Action', renderModal: (c) => void c.append('good modal') });
  api.registerSettingsSection({ id: 'good.settings', title: 'Good Settings', render: (c) => void c.append('good settings body') });
  api.registerInspectorPanel({ id: 'good.inspector', nodeTypes: ['*'], render: (c) => void c.append('good inspector body') });
}

function runtimeErrorsOf(folder: string): Element | null {
  return document.querySelector(
    `[data-lf-plugin-slot="settings"] .lf-plugin-card[data-lf-plugin-module="${folder}"] [data-lf-plugin-runtime-errors]`,
  );
}

describe('error isolation', () => {
  it('keeps loading the next modules when one setup() throws', async () => {
    setModuleHooks({
      fx_bad: () => {
        throw new Error('setup exploded');
      },
      fx_good: goodModule,
    });
    const body = payload([moduleRecord('fx_bad'), moduleRecord('fx_good')]);
    stubBackend(body);
    const host = await renderHost(body);

    expect(host.ctx().webStates.fx_bad).toBe('failed');
    expect(host.ctx().webStates.fx_good).toBe('active');
    expect(document.querySelector('[data-testid="studio-sibling"]')).not.toBeNull();
    expect(host.slot('topbar')!.querySelector('[data-lf-plugin-id="good.action"]')).not.toBeNull();
    const errors = runtimeErrorsOf('fx_bad');
    expect(errors).not.toBeNull();
    expect(errors!.textContent).toContain('setup exploded');
  });

  it('reports a rejected async setup()', async () => {
    setModuleHooks({
      fx_async_bad: async () => {
        throw new Error('async setup exploded');
      },
      fx_good: goodModule,
    });
    const body = payload([moduleRecord('fx_async_bad'), moduleRecord('fx_good')]);
    stubBackend(body);
    const host = await renderHost(body);
    expect(host.ctx().webStates.fx_async_bad).toBe('failed');
    expect(host.ctx().webStates.fx_good).toBe('active');
    expect(runtimeErrorsOf('fx_async_bad')?.textContent).toContain('async setup exploded');
  });

  it('marks a module whose web entry cannot be imported as failed', async () => {
    setModuleHooks({ fx_good: goodModule });
    const body = payload([
      moduleRecord('fx_missing', { web_entry: '/api/custom-modules/web/fx_missing/does-not-exist.js' }),
      moduleRecord('fx_good'),
    ]);
    stubBackend(body);
    const host = await renderHost(body);
    expect(host.ctx().webStates.fx_missing).toBe('failed');
    expect(host.ctx().webStates.fx_good).toBe('active');
  });

  it('refuses a web entry outside the module web folder without running it', async () => {
    let ran = false;
    setModuleHooks({ fx_victim: () => void (ran = true) });
    const body = payload([
      moduleRecord('fx_sneaky', { web_entry: '/api/custom-modules/web/fx_victim/index.js' }),
      moduleRecord('fx_traversal', { web_entry: '/api/custom-modules/web/fx_traversal/../fx_victim/index.js' }),
    ]);
    stubBackend(body);
    const host = await renderHost(body);
    expect(ran).toBe(false);
    expect(host.ctx().webStates.fx_sneaky).toBe('invalid_entry');
    expect(host.ctx().webStates.fx_traversal).toBe('invalid_entry');
  });

  it('shows a notice for a throwing settings render and keeps sibling sections', async () => {
    setModuleHooks({
      fx_bad: (api) =>
        api.registerSettingsSection({
          id: 'bad.settings',
          title: 'Bad Settings',
          render: () => {
            throw new Error('settings render exploded');
          },
        }),
      fx_good: goodModule,
    });
    const body = payload([moduleRecord('fx_bad'), moduleRecord('fx_good')]);
    stubBackend(body);
    const host = await renderHost(body);
    const settings = host.slot('settings')!;
    const bad = settings.querySelector<HTMLElement>('[data-lf-plugin-id="bad.settings"]');
    expect(bad?.querySelector('[data-lf-plugin-failed]')).not.toBeNull();
    expect(bad!.textContent).toContain('fx_bad');
    const good = settings.querySelector<HTMLElement>('[data-lf-plugin-id="good.settings"]');
    expect(within(good!).getByText('good settings body')).toBeTruthy();
    expect(runtimeErrorsOf('fx_bad')?.textContent).toContain('settings render exploded');
  });

  it('shows a notice for a throwing inspector render and keeps sibling panels', async () => {
    setModuleHooks({
      fx_bad: (api) =>
        api.registerInspectorPanel({
          id: 'bad.inspector',
          nodeTypes: ['*'],
          render: () => {
            throw new Error('inspector render exploded');
          },
        }),
      fx_good: goodModule,
    });
    const body = payload([moduleRecord('fx_bad'), moduleRecord('fx_good')]);
    stubBackend(body);
    const host = await renderHost(body);
    const inspector = host.slot('inspector')!;
    expect(inspector.querySelector('[data-lf-plugin-id="bad.inspector"] [data-lf-plugin-failed]')).not.toBeNull();
    expect(within(inspector.querySelector<HTMLElement>('[data-lf-plugin-id="good.inspector"]')!).getByText('good inspector body')).toBeTruthy();
  });

  it('shows a notice inside the modal for a throwing modal render', async () => {
    setModuleHooks({
      fx_bad: (api) =>
        api.registerTopBarAction({
          id: 'bad.action',
          label: 'Bad Action',
          renderModal: () => {
            throw new Error('modal render exploded');
          },
        }),
      fx_good: goodModule,
    });
    const body = payload([moduleRecord('fx_bad'), moduleRecord('fx_good')]);
    stubBackend(body);
    const host = await renderHost(body);
    await inAct(() => fireEvent.click(host.slot('topbar')!.querySelector('[data-lf-plugin-id="bad.action"]')!));
    const modal = host.slot('modal');
    expect(modal?.querySelector('[data-lf-plugin-failed]')).not.toBeNull();
    // the rest of the Studio and the other module stay mounted
    expect(document.querySelector('[data-testid="studio-sibling"]')).not.toBeNull();
    expect(host.slot('topbar')!.querySelector('[data-lf-plugin-id="good.action"]')).not.toBeNull();
  });

  it('catches a throwing onClick and a throwing h() event handler', async () => {
    let api: LatentFlowPluginAPI | undefined;
    setModuleHooks({
      fx_bad: (a) => {
        api = a;
        a.registerTopBarAction({
          id: 'bad.click',
          label: 'Bad Click',
          onClick: () => {
            throw new Error('click exploded');
          },
        });
      },
    });
    const body = payload([moduleRecord('fx_bad')]);
    stubBackend(body);
    const host = await renderHost(body);
    await inAct(() => fireEvent.click(host.slot('topbar')!.querySelector('[data-lf-plugin-id="bad.click"]')!));
    const btn = api!.h('button', {
      onClick: () => {
        throw new Error('handler exploded');
      },
    });
    document.body.appendChild(btn);
    await inAct(() => fireEvent.click(btn));
    const errors = runtimeErrorsOf('fx_bad');
    expect(errors?.textContent).toContain('click exploded');
    expect(errors?.textContent).toContain('handler exploded');
    expect(document.querySelector('[data-testid="studio-sibling"]')).not.toBeNull();
  });
});
