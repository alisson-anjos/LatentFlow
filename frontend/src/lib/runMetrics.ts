import type { StepMetric } from '../types/graph';

/** The most loss points kept in memory for one run. */
export const MAX_METRICS = 5000;

/** Step metrics as GET /api/runs/{id} returns them (the saved history), in the shape the charts use. */
export function metricsFromDetail(detail: { metrics?: Record<string, unknown>[]; max_steps?: unknown }): StepMetric[] {
  const maxSteps = Number(detail.max_steps || 0);
  return (detail.metrics || []).map((m) => ({
    step: Number(m.step || 0),
    max_steps: maxSteps,
    loss: Number(m.loss || 0),
    grad_norm: Number(m.grad_norm || 0),
    lr: Number(m.lr || 0),
    psnr: Number(m.psnr || 0),
    vram_mb: Number(m.vram_mb || 0),
    step_ms: Number(m.step_ms || 0),
    sample_name: (m.sample_name as string | null) ?? null,
    sample_path: (m.sample_path as string | null) ?? null,
    step_samples: (m.step_samples as StepMetric['step_samples']) ?? null,
    block_grads: (m.block_grads as number[] | null) ?? null,
    gpu_temp: typeof m.gpu_temp === 'number' ? m.gpu_temp : null,
    gpu_power: typeof m.gpu_power === 'number' ? m.gpu_power : null,
    created_at: typeof m.created_at === 'number' ? m.created_at : null,
    loss_breakdown: (m.loss_breakdown as StepMetric['loss_breakdown']) || {},
    alignment_points: (m.alignment_points as StepMetric['alignment_points']) ?? undefined,
  }));
}

/**
 * The saved history with the live points that arrived after it.
 *
 * Used after the telemetry socket was away (a sleeping tab, a proxy that dropped the connection): the
 * points sent while it was away are missing from the live list, so the chart would join the last old point
 * to the first new one with a straight line. The saved history fills that gap.
 */
export function mergeMetrics(saved: StepMetric[], live: StepMetric[]): StepMetric[] {
  if (saved.length === 0) return live;
  const lastSaved = saved[saved.length - 1].step;
  const tail = live.filter((m) => m.step > lastSaved);
  const merged = [...saved, ...tail];
  // the live list carries the latest per-node snapshot on its last point: keep it there
  const liveLast = live[live.length - 1];
  if (liveLast?.per_node && tail.length === 0 && liveLast.step === lastSaved) {
    merged[merged.length - 1] = { ...merged[merged.length - 1], per_node: liveLast.per_node };
  }
  return merged.length > MAX_METRICS ? merged.slice(-MAX_METRICS) : merged;
}
