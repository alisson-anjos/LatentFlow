/**
 * Reference UI for a LatentFlow custom module (`custom_modules/_example_module/web/index.js`).
 *
 * Rename the folder to `example_module` and restart LatentFlow: the Studio's PluginHost imports this
 * file after login and calls `setup(api)`. No frontend rebuild is needed.
 *
 * This file shows the supported way to write a module UI (plugin API 1.x, see docs/CUSTOM_MODULES.md):
 *   - ids are namespaced with the module folder (`example_module`, `example_module.settings`, ...);
 *   - styling uses only the `lf-plugin-*` classes and `var(--lf-plugin-*)` tokens, never raw
 *     Tailwind utilities (those are not part of the contract and may disappear in a core refactor);
 *   - render callbacks return a cleanup when they subscribe to anything, and `setup` returns a
 *     teardown so "Reload UI" leaves nothing behind;
 *   - the module only calls its own backend routes under `/api/custom-modules/example/`.
 *
 * Trust note: this script runs with full Studio page privileges. Users install a module because they
 * trust its code; keep it small, readable and free of third-party script loading.
 */

const MODULE = 'example_module';

export function setup(api) {
  const { h } = api;

  // 1) Top bar button + modal. The id matches the declarative UIExtensionSpec registered in
  //    __init__.py, so this call upgrades that button (same owner) instead of adding a second one.
  api.registerTopBarAction({
    id: MODULE,
    label: 'Example Plugin',
    subtitle: 'Starter modal rendered via setup(api)',
    icon: 'sparkles',
    accent: '#ec4899',
    maxWidth: '520px',
    renderModal: (container) => {
      const out = h(
        'pre',
        { className: 'lf-plugin-code', style: { margin: '0', whiteSpace: 'pre-wrap' } },
        'Click the button to call /api/custom-modules/example/ping',
      );
      const button = h(
        'button',
        {
          type: 'button',
          className: 'lf-plugin-btn lf-plugin-btn-primary',
          onClick: async () => {
            button.disabled = true;
            try {
              const res = await api.fetchJson('/api/custom-modules/example/ping');
              out.textContent = JSON.stringify(res);
            } catch (err) {
              out.textContent = `Request failed: ${err instanceof Error ? err.message : String(err)}`;
              out.style.color = 'var(--lf-plugin-danger)';
            } finally {
              button.disabled = false;
            }
          },
        },
        'Ping Custom Router',
      );
      container.appendChild(
        h(
          'div',
          { className: 'lf-plugin-card', style: { padding: '12px', display: 'grid', gap: '12px' } },
          h('p', { style: { margin: '0', fontSize: '12px' } }, 'Hello from custom_modules/example_module/web/index.js!'),
          h('div', null, button),
          out,
        ),
      );
      // Nothing to undo here (the host clears the container); return a cleanup when you add
      // listeners outside the container, timers or subscriptions.
      return undefined;
    },
  });

  // 2) A section in Settings -> Plugins that follows the Studio theme.
  api.registerSettingsSection({
    id: `${MODULE}.settings`,
    title: 'Example Plugin',
    description: 'Shows the current theme tokens (api.theme / api.onThemeChange).',
    render: (container) => {
      const line = h('div', { className: 'lf-plugin-muted', style: { fontSize: '11px' } });
      const swatch = h('span', {
        style: {
          display: 'inline-block',
          width: '12px',
          height: '12px',
          borderRadius: 'var(--lf-plugin-radius)',
          background: 'var(--lf-plugin-accent)',
          verticalAlign: 'middle',
          marginRight: '6px',
        },
      });
      const paint = (theme) => {
        line.textContent = `Theme: ${theme.id} (accent ${theme.tokens.accent || 'default'})`;
      };
      paint(api.theme);
      container.appendChild(h('div', null, swatch, line));
      // Returned cleanup: unsubscribe when the section unmounts.
      return api.onThemeChange(paint);
    },
  });

  // 3) A widget in the Node Inspector, only for this module's own node type.
  api.registerInspectorPanel({
    id: `${MODULE}.inspector`,
    title: 'Example Color Balance',
    nodeTypes: ['example_color_balance'],
    render: (container, ctx) => {
      const value = Number(ctx.params?.temperature ?? 0);
      const label = h('label', { className: 'lf-plugin-label' }, 'Temperature (quick reset)');
      const reset = h(
        'button',
        {
          type: 'button',
          className: 'lf-plugin-btn',
          onClick: () => ctx.onParamChange(ctx.nodeId, 'temperature', 0),
        },
        `Reset ${value.toFixed(2)} to 0`,
      );
      container.appendChild(h('div', { style: { display: 'grid', gap: '6px' } }, label, reset));
      return undefined;
    },
  });

  // Teardown: called before "Reload UI" re-runs setup. Undo anything that outlives the slots
  // (timers, global listeners, observers). The host already drops registrations and theme listeners.
  // This example starts nothing global, so the teardown only logs; replace the body with your own.
  return () => {
    console.debug(`[${MODULE}] teardown`);
  };
}
