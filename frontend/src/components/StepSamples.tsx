import { useState } from 'react';
import { ExternalLink, LayoutGrid } from 'lucide-react';
import { SampleThumb } from './SampleThumb';
import { StepSamplesModal } from './StepSamplesModal';
import { StepSampleReferences } from './StepSampleReferences';
import { useI18n } from '../i18n';
import type { StepMetric, StepSampleRef } from '../types/graph';

/** files shown directly in the bar; the rest are in the modal */
const INLINE = 6;
const mediaUrl = (path: string) => `/api/dataset/media?path=${encodeURIComponent(path)}`;

/** The dataset files of a step; runs recorded before lists existed only have one name and path. */
function samplesOf(metric: StepMetric): StepSampleRef[] {
  if (metric.step_samples?.length) return metric.step_samples;
  if (!metric.sample_name || !metric.sample_path) return [];
  return [{ name: metric.sample_name, path: metric.sample_path, kind: 'image' }];
}

/** Thumbnails (image, video frame), players (audio) or text chips for everything a training step consumed. */
export function StepSamples({ metric, onOpen, isExcluded, onExclusionChange }: {
  metric: StepMetric;
  onOpen: (sample: StepSampleRef, step: number) => void;
  isExcluded?: (path: string) => boolean;
  onExclusionChange?: (sample: StepSampleRef, step: number) => void;
}) {
  const { t } = useI18n();
  // a snapshot: the bar keeps following the newest step while the modal stays on the one that was opened
  const [opened, setOpened] = useState<{ step: number; samples: StepSampleRef[] } | null>(null);
  const [references, setReferences] = useState<{ step: number; sample: StepSampleRef } | null>(null);
  const samples = samplesOf(metric);
  if (!samples.length) return null;
  return (
    <div className="lf-step-samples flex items-center gap-1.5 max-w-full overflow-x-auto">
      {samples.length > INLINE && (
        <button type="button" onClick={() => setOpened({ step: metric.step, samples })} className="lf-step-samples-all shrink-0 inline-flex items-center gap-1 h-8 px-2 rounded bg-indigo-500/30 hover:bg-indigo-500/50 border border-indigo-300/50 text-indigo-100 cursor-pointer">
          <LayoutGrid className="w-3 h-3" />All {samples.length}
        </button>
      )}
      {samples.slice(0, INLINE).map((sample) => (
        <div key={sample.path} className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => onOpen(sample, metric.step)}
            className="inline-flex items-center gap-1 pr-1.5 rounded bg-indigo-500/20 hover:bg-indigo-500/35 border border-indigo-400/40 text-indigo-200 cursor-pointer overflow-hidden"
            title={`${sample.name}${sample.caption ? ` — ${sample.caption}` : ''}`}
          >
            <span className="block w-8 h-8"><SampleThumb sample={sample} /></span>
            <span className="max-w-[110px] truncate">{sample.name}</span>
            <ExternalLink className="w-2.5 h-2.5 shrink-0" />
          </button>
          {!!sample.references?.length && (
            <button type="button" className="shrink-0 px-1 text-[10px] text-sky-300 underline underline-offset-2"
              title={sample.name} onClick={() => setReferences({ step: metric.step, sample })}>
              {t('samples.view_references')}
            </button>
          )}
          {onExclusionChange && (
            <button type="button" className="shrink-0 rounded border border-amber-500/40 px-1.5 py-1 text-[10px] text-amber-200 hover:bg-amber-500/20"
              onClick={() => onExclusionChange(sample, metric.step)}>
              {t(isExcluded?.(sample.path) ? 'telemetry.restore_target' : 'telemetry.skip_target')}
            </button>
          )}
          {sample.kind === 'audio' && <audio controls preload="none" src={mediaUrl(sample.path)} className="h-7 w-40" />}
        </div>
      ))}
      {opened && (
        <StepSamplesModal step={opened.step} samples={opened.samples} onClose={() => setOpened(null)}
          onOpen={(sample) => { setOpened(null); onOpen(sample, opened.step); }}
          onReferences={(sample) => setReferences({ step: opened.step, sample })} />
      )}
      {references && <StepSampleReferences {...references} onClose={() => setReferences(null)} />}
    </div>
  );
}
