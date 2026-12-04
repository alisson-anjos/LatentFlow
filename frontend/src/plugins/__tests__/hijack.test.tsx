/**
 * (d) One module cannot take over another module's (or a declarative spec's) registrations by
 * reusing an id, cannot spoof its owner, and cannot close another module's modal. A module may
 * still upgrade its own entries.
 */
import { fireEvent, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { LatentFlowPluginAPI } from '../types';
import { inAct, moduleRecord, payload, renderHost, setModuleHooks, stubBackend } from './harness';

describe('id ownership', () => {
  it('rejects a top bar action id owned by another module', async () => {
    setModuleHooks({
      fx_a: (api) => api.registerTopBarAction({ id: 'shared', label: 'Owned by A', onClick: () => {} }),
      fx_b: (api) => api.registerTopBarAction({ id: 'shared', label: 'Hijacked by B', onClick: () => {} }),
    });
    const body = payload([moduleRecord('fx_a'), moduleRecord('fx_b')]);
    stubBackend(body);
    const host = await renderHost(body);
    const buttons = host.slot('topbar')!.querySelectorAll<HTMLElement>('[data-lf-plugin-id="shared"]');
    expect(buttons).toHaveLength(1);
    expect(buttons[0].getAttribute('data-lf-plugin-module')).toBe('fx_a');
    expect(buttons[0].textContent).toContain('Owned by A');
    expect(host.ctx().topBarActions.find((a) => a.id === 'shared')?.label).toBe('Owned by A');
    expect(
      warnedWith('rejected'),
      'the rejected registration is reported with console.warn',
    ).toBe(true);
  });

  it('rejects settings section and inspector panel hijacks', async () => {
    setModuleHooks({
      fx_a: (api) => {
        api.registerSettingsSection({ id: 'sec', title: 'A Settings', render: (c) => void c.append('A settings body') });
        api.registerInspectorPanel({ id: 'insp', nodeTypes: ['*'], render: (c) => void c.append('A inspector body') });
      },
      fx_b: (api) => {
        api.registerSettingsSection({ id: 'sec', title: 'B Settings', render: (c) => void c.append('B settings body') });
        api.registerInspectorPanel({ id: 'insp', nodeTypes: ['*'], render: (c) => void c.append('B inspector body') });
      },
    });
    const body = payload([moduleRecord('fx_a'), moduleRecord('fx_b')]);
    stubBackend(body);
    const host = await renderHost(body);
    const settings = host.slot('settings')!;
    expect(settings.textContent).toContain('A settings body');
    expect(settings.textContent).not.toContain('B settings body');
    expect(settings.querySelector('[data-lf-plugin-id="sec"]')?.getAttribute('data-lf-plugin-module')).toBe('fx_a');
    const inspector = host.slot('inspector')!;
    expect(inspector.textContent).toContain('A inspector body');
    expect(inspector.textContent).not.toContain('B inspector body');
  });

  it('ignores a moduleFolder passed by the module', async () => {
    setModuleHooks({
      fx_a: (api) => api.registerTopBarAction({ id: 'a.own', label: 'A', onClick: () => {} }),
      fx_b: (api) =>
        api.registerTopBarAction({ id: 'b.spoof', label: 'B pretending to be A', moduleFolder: 'fx_a', onClick: () => {} }),
    });
    const body = payload([moduleRecord('fx_a'), moduleRecord('fx_b')]);
    stubBackend(body);
    const host = await renderHost(body);
    const spoof = host.slot('topbar')!.querySelector('[data-lf-plugin-id="b.spoof"]');
    expect(spoof?.getAttribute('data-lf-plugin-module')).toBe('fx_b');
  });

  it('protects declarative specs from other modules but lets the owner upgrade them', async () => {
    setModuleHooks({
      fx_b: (api) => api.registerTopBarAction({ id: 'decl', label: 'Hijacked by B', onClick: () => {} }),
      fx_a: (api) =>
        api.registerTopBarAction({
          id: 'decl',
          label: 'Declarative A',
          renderModal: (c) => void c.append('A upgraded modal'),
        }),
    });
    const body = payload([moduleRecord('fx_b'), moduleRecord('fx_a')], {
      ui_extensions: [{ id: 'decl', title: 'Declarative A', slot: 'topbar', module_folder: 'fx_a' }],
    });
    stubBackend(body);
    const host = await renderHost(body);
    const btn = host.slot('topbar')!.querySelector<HTMLElement>('[data-lf-plugin-id="decl"]');
    expect(btn?.getAttribute('data-lf-plugin-module')).toBe('fx_a');
    expect(host.ctx().topBarActions.find((a) => a.id === 'decl')?.onClick).toBeUndefined();
    await inAct(() => fireEvent.click(btn!));
    expect(within(host.slot('modal')!).getByText('A upgraded modal')).toBeTruthy();
  });

  it('keeps the declarative title when the owner upgrades without a label', async () => {
    setModuleHooks({
      fx_a: (api) => api.registerTopBarAction({ id: 'decl', renderModal: (c) => void c.append('upgraded') }),
    });
    const body = payload([moduleRecord('fx_a')], {
      ui_extensions: [{ id: 'decl', title: 'Declarative Title', slot: 'topbar', module_folder: 'fx_a' }],
    });
    stubBackend(body);
    const host = await renderHost(body);
    const action = host.ctx().topBarActions.find((a) => a.id === 'decl');
    expect(action?.label).toBe('Declarative Title');
    expect(typeof action?.renderModal).toBe('function');
  });

  it('lets a module close only its own modal', async () => {
    const apis: Record<string, LatentFlowPluginAPI> = {};
    setModuleHooks({
      fx_a: (api) => void (apis.fx_a = api),
      fx_b: (api) => void (apis.fx_b = api),
    });
    const body = payload([moduleRecord('fx_a'), moduleRecord('fx_b')]);
    stubBackend(body);
    const host = await renderHost(body);
    await inAct(() => apis.fx_a.openModal({ id: 'a.modal', title: 'A modal', render: (c) => void c.append('A modal body') }));
    expect(host.slot('modal')).not.toBeNull();
    await inAct(() => apis.fx_b.closeModal());
    expect(host.slot('modal')).not.toBeNull();
    expect(host.slot('modal')!.querySelector('[data-lf-plugin-id="a.modal"]')?.getAttribute('data-lf-plugin-module')).toBe('fx_a');
    await inAct(() => apis.fx_a.closeModal());
    expect(host.slot('modal')).toBeNull();
  });
});

function warnedWith(fragment: string): boolean {
  const calls = (console.warn as unknown as { mock?: { calls: unknown[][] } }).mock?.calls ?? [];
  return calls.some((args) => args.some((a) => typeof a === 'string' && a.includes(fragment)));
}
