import { FileText, Music, Play } from 'lucide-react';
import type { StepSampleRef } from '../types/graph';

const pictureUrl = (path: string, size: number) => `/api/dataset/image?path=${encodeURIComponent(path)}&max_size=${size}`;

/** The picture (or icon) of one dataset file, filling its parent. Loads only when scrolled into view. */
export function SampleThumb({ sample, size = 96 }: { sample: StepSampleRef; size?: number }) {
  if (sample.kind === 'image' || sample.kind === 'video') {
    return (
      <span className="relative block w-full h-full bg-slate-950">
        <img src={pictureUrl(sample.path, size)} alt={sample.name} loading="lazy" className="w-full h-full object-cover" />
        {sample.kind === 'video' && <Play className="absolute inset-0 m-auto w-3.5 h-3.5 text-white drop-shadow" />}
      </span>
    );
  }
  return (
    <span className="flex w-full h-full items-center justify-center bg-slate-950">
      {sample.kind === 'audio' ? <Music className="w-3.5 h-3.5" /> : <FileText className="w-3.5 h-3.5" />}
    </span>
  );
}
