/**
 * (e) Up to 3 top bar actions render inline; more collapse into the Plugins dropdown, where every
 * action (from every module) stays reachable.
 */
import { fireEvent, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import type { LatentFlowPluginAPI } from '../types';
import { inAct, moduleRecord, payload, renderHost, setModuleHooks, stubBackend } from './harness';

function registerActions(prefix: string, count: number, spies: Record<string, ReturnType<typeof vi.fn>>) {
  return (api: LatentFlowPluginAPI) => {
    for (let i = 1; i <= count; i++) {
      const id = `${prefix}.act${i}`;
      spies[id] = vi.fn();
      api.registerTopBarAction({ id, label: `${prefix} action ${i}`, onClick: spies[id] });
    }
  };
}

describe('top bar overflow', () => {
  it('renders three actions inline without a dropdown', async () => {
    const spies: Record<string, ReturnType<typeof vi.fn>> = {};
    setModuleHooks({ fx_three: registerActions('fx_three', 3, spies) });
    const body = payload([moduleRecord('fx_three')]);
    stubBackend(body);
    const host = await renderHost(body);
    const topbar = host.slot('topbar')!;
    expect(topbar.querySelectorAll('[data-lf-plugin-id]')).toHaveLength(3);
    expect(within(topbar).getAllByRole('button')).toHaveLength(3);
    await inAct(() => fireEvent.click(topbar.querySelector('[data-lf-plugin-id="fx_three.act2"]')!));
    expect(spies['fx_three.act2']).toHaveBeenCalledTimes(1);
  });

  it('collapses more than three actions into a dropdown that keeps all of them reachable', async () => {
    const spies: Record<string, ReturnType<typeof vi.fn>> = {};
    setModuleHooks({
      fx_one: registerActions('fx_one', 2, spies),
      fx_two: registerActions('fx_two', 2, spies),
    });
    const body = payload([moduleRecord('fx_one'), moduleRecord('fx_two')]);
    stubBackend(body);
    const host = await renderHost(body);
    const topbar = host.slot('topbar')!;

    // collapsed: one toggle button with a count badge, no inline actions
    expect(topbar.querySelectorAll('[data-lf-plugin-id]')).toHaveLength(0);
    const toggles = within(topbar).getAllByRole('button');
    expect(toggles).toHaveLength(1);
    expect(toggles[0].textContent).toContain('4');

    await inAct(() => fireEvent.click(toggles[0]));
    const items = topbar.querySelectorAll<HTMLElement>('[data-lf-plugin-id]');
    expect(Array.from(items).map((el) => el.getAttribute('data-lf-plugin-id')).sort()).toEqual(
      ['fx_one.act1', 'fx_one.act2', 'fx_two.act1', 'fx_two.act2'],
    );
    expect(topbar.querySelector('[data-lf-plugin-id="fx_two.act1"]')?.getAttribute('data-lf-plugin-module')).toBe('fx_two');

    await inAct(() => fireEvent.click(topbar.querySelector('[data-lf-plugin-id="fx_two.act2"]')!));
    expect(spies['fx_two.act2']).toHaveBeenCalledTimes(1);
    expect((spies['fx_two.act2'].mock.calls[0][0] as LatentFlowPluginAPI).moduleFolder).toBe('fx_two');
    // the menu closes after a choice
    expect(topbar.querySelectorAll('[data-lf-plugin-id]')).toHaveLength(0);

    // reopen and reach an action of the other module
    await inAct(() => fireEvent.click(within(topbar).getByRole('button')));
    await inAct(() => fireEvent.click(topbar.querySelector('[data-lf-plugin-id="fx_one.act1"]')!));
    expect(spies['fx_one.act1']).toHaveBeenCalledTimes(1);
  });

  it('closes the dropdown on an outside click', async () => {
    const spies: Record<string, ReturnType<typeof vi.fn>> = {};
    setModuleHooks({ fx_many: registerActions('fx_many', 5, spies) });
    const body = payload([moduleRecord('fx_many')]);
    stubBackend(body);
    const host = await renderHost(body);
    const topbar = host.slot('topbar')!;
    await inAct(() => fireEvent.click(within(topbar).getByRole('button')));
    expect(topbar.querySelectorAll('[data-lf-plugin-id]')).toHaveLength(5);
    await inAct(() => fireEvent.mouseDown(document.querySelector('[data-testid="studio-sibling"]')!));
    expect(topbar.querySelectorAll('[data-lf-plugin-id]')).toHaveLength(0);
  });
});
