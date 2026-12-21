import type { LiveSystemStats } from '../types/graph';

/** GPU memory the Studio's own process holds, in MB (what a finished run may have left behind). */
export function studioHeldMb(stats: LiveSystemStats | null): number {
  return (stats?.gpus ?? []).reduce((sum, gpu) => sum + (gpu.studio_reserved_mb ?? 0), 0);
}

/** Held memory worth a question before a new run starts (cached blocks of a few hundred MB are normal). */
export const LEFTOVER_MB = 1024;

export interface FreeVramResult {
  freed_mb: number;
  stuck: boolean;
  after: { index: number; allocated_mb: number; reserved_mb: number }[];
  holders: { what: string; mb: number; held_by: string }[];
}

/** Frees what the Studio still holds from finished runs. Never restarts anything; refused while a run is active. */
export async function freeVram(): Promise<FreeVramResult> {
  const res = await fetch('/api/system/free-vram', { method: 'POST' });
  const body = await res.json();
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  return body as FreeVramResult;
}

export const gb = (mb: number) => (mb / 1024).toFixed(1);
