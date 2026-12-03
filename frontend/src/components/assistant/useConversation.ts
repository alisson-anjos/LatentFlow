import { useCallback, useEffect, useRef, useState } from 'react';
import { assistantApi } from './api';
import type { ThreadState } from './types';

const WATCH_MS = 1500;

/** One conversation. The work happens on the server, so it is watched there: after a reload, or from the tab the
 *  assistant has just opened, the steps keep appearing until it is done. */
export function useConversation(thread: string, context: object) {
  const [state, setState] = useState<ThreadState>({ thread, messages: [], pending: [] });
  const [asking, setAsking] = useState<string | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [draft, setDraft] = useState<string | null>(null);
  const current = useRef(thread);
  current.current = thread;

  const refresh = useCallback(async (which: string) => {
    const next = await assistantApi.thread(which);
    if (current.current === next.thread) setState(next);
    return next;
  }, []);

  useEffect(() => {
    setFailure(null);
    refresh(thread).catch((e: Error) => setFailure(e.message));
  }, [thread, refresh]);

  const shown: ThreadState = state.thread === thread ? state : { thread, messages: [], pending: [] };
  const busy = asking !== null || Boolean(shown.busy);

  useEffect(() => {
    if (!busy) return;
    const timer = window.setInterval(() => void refresh(current.current).catch(() => {}), WATCH_MS);
    return () => window.clearInterval(timer);
  }, [busy, refresh]);

  const exchange = useCallback(async (call: () => Promise<ThreadState>) => {
    const from = current.current;
    setAsking(from);
    setFailure(null);
    try {
      await call();
    } catch (e) {
      setFailure((e as Error).message);
    } finally {
      setAsking(null);
      setDraft(null);
      refresh(current.current).catch(() => {});
    }
  }, [refresh]);

  // once the server has stored the message, the optimistic copy goes away
  const stored = draft !== null && shown.messages.some((m) => m.role === 'user' && m.content === draft);
  return {
    state: busy ? { ...shown, pending: [] } : shown,
    busy,
    draft: stored ? null : draft,
    error: failure ?? shown.error ?? null,
    send: (text: string) => { setDraft(text); void exchange(() => assistantApi.send(thread, text, context)); },
    decide: (allow: boolean) => void exchange(() => assistantApi.approve(thread, Object.fromEntries(shown.pending.map((c) => [c.id, allow])), context)),
    forget: () => void assistantApi.forget(thread).then(setState).catch((e: Error) => setFailure(e.message)),
  };
}
