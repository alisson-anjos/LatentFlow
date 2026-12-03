import { useSyncExternalStore } from 'react';

/** File transfers in progress, shown in the bar at the top of the canvas (like model loading). */
export interface Transfer {
  id: string;
  label: string;
  sent: number;
  total: number;
  startedAt: number;
  /** 'upload' while bytes travel, 'extract' while the server unpacks a zip */
  stage: 'upload' | 'extract';
}

let transfers: Transfer[] = [];
const listeners = new Set<() => void>();
const emit = () => listeners.forEach((listener) => listener());

function update(id: string, patch: Partial<Transfer>) {
  transfers = transfers.map((t) => (t.id === id ? { ...t, ...patch } : t));
  emit();
}

/** Starts a transfer of `total` bytes; call the returned functions as it advances. */
export function beginTransfer(label: string, total: number) {
  const id = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  transfers = [...transfers, { id, label, sent: 0, total: Math.max(1, total), startedAt: Date.now(), stage: 'upload' }];
  emit();
  let sent = 0;
  return {
    advance(bytes: number) {
      sent = Math.min(sent + bytes, Math.max(1, total));
      update(id, { sent });
    },
    extracting() {
      update(id, { stage: 'extract', sent: Math.max(1, total) });
    },
    end() {
      transfers = transfers.filter((t) => t.id !== id);
      emit();
    },
  };
}

export function useTransfers(): Transfer[] {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => transfers,
  );
}

const MB = 1024 * 1024;

export function describeTransfer(t: Transfer, now = Date.now()) {
  const percent = Math.min(100, (t.sent / t.total) * 100);
  const seconds = Math.max(0.5, (now - t.startedAt) / 1000);
  const speed = t.sent / seconds;
  const remaining = speed > 0 ? (t.total - t.sent) / speed : 0;
  const eta = remaining >= 60 ? `${Math.floor(remaining / 60)}m ${Math.round(remaining % 60)}s` : `${Math.round(remaining)}s`;
  return {
    percent,
    amount: `${(t.sent / MB).toFixed(1)} / ${(t.total / MB).toFixed(1)} MB`,
    speed: `${(speed / MB).toFixed(1)} MB/s`,
    eta,
  };
}
