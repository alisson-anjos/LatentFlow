import { useCallback, useEffect, useState } from 'react';
import { assistantApi, SETTINGS_EVENT } from './api';
import type { AssistantSettings } from './types';

export function useAssistantSettings() {
  const [settings, setSettings] = useState<AssistantSettings | null>(null);
  useEffect(() => {
    assistantApi.settings().then(setSettings).catch(() => {});
    const changed = (event: Event) => setSettings((event as CustomEvent<AssistantSettings>).detail);
    window.addEventListener(SETTINGS_EVENT, changed);
    return () => window.removeEventListener(SETTINGS_EVENT, changed);
  }, []);
  const save = useCallback((updates: Partial<AssistantSettings> & { search_key?: string }) => assistantApi.save(updates), []);
  return { settings, save };
}
