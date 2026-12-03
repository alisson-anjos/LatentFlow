import type { AssistantSettings, ModelList, ThreadState } from './types';

/** Fired after the settings are saved, so every place that shows them reloads. */
export const SETTINGS_EVENT = 'latentflow:assistant-settings';

async function request<T>(url: string, body?: unknown, method = body === undefined ? 'GET' : 'POST'): Promise<T> {
  const response = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `HTTP ${response.status}`);
  return data as T;
}

export const assistantApi = {
  settings: () => request<AssistantSettings>('/api/assistant/settings'),
  save: async (updates: Partial<AssistantSettings> & { search_key?: string }) => {
    const saved = await request<AssistantSettings>('/api/assistant/settings', updates);
    window.dispatchEvent(new CustomEvent(SETTINGS_EVENT, { detail: saved }));
    return saved;
  },
  models: (provider: string) => request<ModelList>(`/api/assistant/models?provider=${encodeURIComponent(provider)}`),
  thread: (thread: string) => request<ThreadState>(`/api/assistant/thread?thread=${encodeURIComponent(thread)}`),
  forget: (thread: string) => request<ThreadState>(`/api/assistant/thread?thread=${encodeURIComponent(thread)}`, undefined, 'DELETE'),
  send: (thread: string, text: string, context: object) => request<ThreadState>('/api/assistant/message', { thread, text, context }),
  approve: (thread: string, decisions: Record<string, boolean>, context: object) =>
    request<ThreadState>('/api/assistant/approve', { thread, decisions, context }),
  carry: (source: string, target: string) => request<ThreadState>('/api/assistant/carry', { source, target }),
};
