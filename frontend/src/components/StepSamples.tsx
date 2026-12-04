import { ExternalLink } from 'lucide-react';
import { SampleThumb } from './SampleThumb';
import { useI18n } from '../i18n';
import type { StepMetric, StepSampleRef } from '../types/graph';

function samplesOf(metric: StepMetric): StepSampleRef[] {
  if (metric.step_samples?.length) return metric.step_samples;
  if (!metric.sample_name || !metric.sample_path) return [];
  return [{ name: metric.sample_name, path: metric.sample_path, kind: 'other' }];
}

export function StepSamples({ metric, onOpen }: {
  metric: StepMetric;
  onOpen: (sample: StepSampleRef, step: number, batch: StepSampleRef[]) => void;
}) {
  const { t } = useI18n();
  const samples = samplesOf(metric);
  const first = samples[0];
  if (!first) return null;
  return (
    <button type="button" onClick={() => onOpen(first, metric.step, samples)}
      className="lf-step-samples inline-flex min-w-0 max-w-full items-center gap-1 rounded border border-indigo-400/40 bg-indigo-500/20 pr-1.5 text-indigo-200 hover:bg-indigo-500/35"
      title={first.name} aria-label={`${t('samples.open_target')}: ${first.name}`}>
      <span className="block h-7 w-7 shrink-0"><SampleThumb sample={first} /></span>
      <span className="max-w-28 truncate">{first.name}</span>
      {samples.length > 1 && <span className="shrink-0 rounded bg-slate-950/70 px-1">+{samples.length - 1}</span>}
      <ExternalLink className="h-2.5 w-2.5 shrink-0" />
    </button>
  );
}
