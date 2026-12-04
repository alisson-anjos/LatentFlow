/**
 * Vitest config for the plugin contract tests (src/plugins/__tests__).
 *
 * Kept separate from vite.config.ts so the app build is unchanged. The one test-only piece is
 * `customModuleWebFiles`: PluginHost imports a module's script with a runtime URL
 * (`import('/api/custom-modules/web/<folder>/index.js')`). In the browser the backend serves that
 * file; under Vitest this resolver maps the same URL onto files on disk, so the real host import
 * path is exercised without a seam in PluginHost:
 *   - `example_module` / `_example_module` -> the real custom_modules/_example_module/web/<file>
 *   - a folder that has its own fixture dir -> src/plugins/__tests__/fixtures/web/<folder>/<file>
 *   - any other folder                      -> src/plugins/__tests__/fixtures/web/_probe/<file>
 * Unknown files resolve to nothing, so the import fails the way a missing web entry fails live.
 * The `?lf_reload=N` cache-buster added on "Reload UI" is dropped (the module is re-used, and its
 * setup() still runs again with a fresh API object).
 */
import { existsSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import type { Plugin } from 'vite';
import { defineConfig } from 'vitest/config';

const frontendDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(frontendDir, '..');
const fixturesWebDir = path.join(frontendDir, 'src', 'plugins', '__tests__', 'fixtures', 'web');
const exampleWebDir = path.join(repoRoot, 'custom_modules', '_example_module', 'web');
const WEB_PREFIX = '/api/custom-modules/web/';

function isFile(p: string): boolean {
  try {
    return existsSync(p) && statSync(p).isFile();
  } catch {
    return false;
  }
}

function customModuleWebFiles(): Plugin {
  return {
    name: 'latentflow-test-custom-module-web',
    enforce: 'pre',
    resolveId(source) {
      if (!source.startsWith(WEB_PREFIX)) return null;
      const pathname = source.split(/[?#]/, 1)[0];
      let rest: string;
      try {
        rest = decodeURIComponent(pathname.slice(WEB_PREFIX.length));
      } catch {
        return null;
      }
      const slash = rest.indexOf('/');
      if (slash <= 0) return null;
      const folder = rest.slice(0, slash);
      const file = rest.slice(slash + 1);
      let base: string;
      if (folder === 'example_module' || folder === '_example_module') {
        base = exampleWebDir;
      } else if (/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(folder) && existsSync(path.join(fixturesWebDir, folder))) {
        base = path.join(fixturesWebDir, folder);
      } else {
        base = path.join(fixturesWebDir, '_probe');
      }
      const target = path.resolve(base, file);
      if (!target.startsWith(base + path.sep) || !isFile(target)) return null;
      return target;
    },
  };
}

export default defineConfig({
  plugins: [customModuleWebFiles(), react()],
  esbuild: { jsx: 'automatic' },
  server: {
    // the real _example_module lives outside frontend/
    fs: { allow: [repoRoot] },
  },
  test: {
    environment: 'jsdom',
    include: ['src/**/__tests__/**/*.test.{ts,tsx}'],
    setupFiles: ['src/plugins/__tests__/setup.ts'],
    restoreMocks: true,
    unstubGlobals: true,
    testTimeout: 15_000,
  },
});
