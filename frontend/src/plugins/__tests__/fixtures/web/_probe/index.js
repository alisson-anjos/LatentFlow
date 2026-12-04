/**
 * Generic fixture module for the plugin contract tests.
 *
 * vitest.config.ts maps `/api/custom-modules/web/<folder>/index.js` of any test folder onto this
 * file. Each test decides what a module does by putting a function under the module's folder in
 * `globalThis.__LF_TEST_HOOKS__` (see ../../../harness.tsx). The function receives the real
 * scoped API object the host passes to setup(api); its return value is setup's return value.
 */
export function setup(api) {
  const hooks = globalThis.__LF_TEST_HOOKS__ || {};
  const hook = hooks[api.moduleFolder];
  if (typeof hook === 'function') return hook(api);
  return undefined;
}
