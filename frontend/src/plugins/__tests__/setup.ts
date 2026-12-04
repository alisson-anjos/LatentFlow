import { cleanup } from '@testing-library/react';
import { afterEach, beforeEach, vi } from 'vitest';
import type { LatentFlowPluginAPI } from '../types';

declare global {
  // eslint-disable-next-line no-var
  var __LF_TEST_HOOKS__: Record<string, (api: LatentFlowPluginAPI) => unknown> | undefined;
}

beforeEach(() => {
  globalThis.__LF_TEST_HOOKS__ = {};
  try {
    localStorage.clear();
  } catch {
    // storage unavailable in this environment
  }
  // The host logs every rejected registration and caught module error; keep test output readable.
  // Tests that assert on a warning spy on console themselves.
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  vi.spyOn(console, 'error').mockImplementation(() => {});
});

afterEach(() => {
  cleanup();
  globalThis.__LF_TEST_HOOKS__ = {};
  document.body.innerHTML = '';
});
