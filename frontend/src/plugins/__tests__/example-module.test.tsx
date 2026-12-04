/**
 * (h) The real shipped `custom_modules/_example_module/web/index.js` is imported through the real
 * host import path (vitest.config.ts maps `/api/custom-modules/web/example_module/*` onto it) and
 * run against the real provider. It is the reference a community module copies, so it must keep
 * working end to end: declarative spec from the backend, upgrade from web/index.js, modal render,
 * and a call to its own backend route through api.fetchJson.
 */
import { fireEvent, waitFor, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { inAct, moduleRecord, payload, renderHost, stubBackend } from './harness';

/** What the backend sends for the example once it is enabled as `custom_modules/example_module`. */
function examplePayload() {
  return payload(
    [
      moduleRecord('example_module', {
        name: 'latentflow-example-module',
        version: '0.1.0',
        has_requirements: true,
        has_pyproject: true,
        locales_loaded: 1,
      }),
    ],
    {
      ui_extensions: [
        {
          id: 'example_module',
          title: 'Example Plugin',
          subtitle: 'Starter UI panel registered from custom_modules/_example_module',
          icon: 'sparkles',
          accent: '#ec4899',
          slot: 'topbar',
          panel_url: '',
          script_url: '',
          node_types: [],
          max_width: '1040px',
          module_folder: 'example_module',
        },
      ],
    },
  );
}

describe('shipped _example_module', () => {
  it('loads its web/index.js and upgrades its declarative top bar button', async () => {
    const body = examplePayload();
    stubBackend(body);
    const host = await renderHost(body);
    expect(host.ctx().webStates.example_module).toBe('active');
    expect(host.ctx().runtimeErrors.example_module ?? []).toEqual([]);

    const buttons = host.slot('topbar')!.querySelectorAll<HTMLElement>('[data-lf-plugin-id="example_module"]');
    expect(buttons).toHaveLength(1);
    expect(buttons[0].getAttribute('data-lf-plugin-module')).toBe('example_module');
    expect(buttons[0].textContent).toContain('Example Plugin');

    const action = host.ctx().topBarActions.find((a) => a.id === 'example_module');
    expect(typeof action?.renderModal).toBe('function');
    expect(action?.maxWidth).toBe('520px');
  });

  it('opens its modal and pings its own backend route', async () => {
    const body = examplePayload();
    const fetchMock = stubBackend(body, {
      '/api/custom-modules/example/ping': { status: 'ok', module: 'example_module' },
    });
    const host = await renderHost(body);
    await inAct(() => fireEvent.click(host.slot('topbar')!.querySelector('[data-lf-plugin-id="example_module"]')!));

    const modal = host.slot('modal');
    expect(modal).not.toBeNull();
    expect(modal!.querySelector('[data-lf-plugin-module="example_module"]')).not.toBeNull();
    expect(within(modal!).getByText('Hello from custom_modules/example_module/web/index.js!')).toBeTruthy();

    await inAct(() => fireEvent.click(within(modal!).getByText('Ping Custom Router')));
    await waitFor(() =>
      expect(within(host.slot('modal')!).getByText('{"status":"ok","module":"example_module"}')).toBeTruthy(),
    );
    expect(fetchMock.mock.calls.some(([url]) => String(url) === '/api/custom-modules/example/ping')).toBe(true);
    expect(host.ctx().runtimeErrors.example_module ?? []).toEqual([]);
  });

  it('still renders its declarative button when its script is skipped (safe mode)', async () => {
    localStorage.setItem('latentflow_plugins_safe_mode', '1');
    const body = examplePayload();
    stubBackend(body);
    const host = await renderHost(body);
    expect(host.ctx().webStates.example_module).toBe('safe_mode');
    expect(host.slot('topbar')!.querySelector('[data-lf-plugin-id="example_module"]')).not.toBeNull();
  });
});
