import { useState } from 'react';
import { useI18n } from '../i18n';

export interface GalleryEntry {
  name: string;
  caption?: string;
  src?: string;
  size?: string;
  kind?: string;
  text?: string;
  media_url?: string;
  source?: string;
}

/** Steps through every item that reached a Data Preview node. */
export default function PreviewGallery({ entries, total }: { entries: GalleryEntry[]; total: number }) {
  const { t } = useI18n();
  const [index, setIndex] = useState(0);
  const position = Math.min(index, entries.length - 1);
  const current = entries[position];
  if (!current) return null;
  const move = (step: number) => (event: React.MouseEvent) => {
    event.stopPropagation();
    setIndex((i) => (Math.min(i, entries.length - 1) + step + entries.length) % entries.length);
  };
  const button = 'nodrag px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-cyan-200 cursor-pointer';
  return (
    <div className="space-y-1">
      {(current.src || current.media_url) && (
        <div className="nodrag rounded-lg bg-[#070a12] border border-cyan-500/30 p-1 flex items-center justify-center overflow-hidden">
          {current.kind === 'video' && current.media_url
            ? <video key={current.media_url} src={current.media_url} poster={current.src} controls preload="none" className="w-full max-h-40" />
            : current.kind === 'audio' && current.media_url
              ? <audio key={current.media_url} src={current.media_url} controls preload="none" className="w-full" />
              : <img src={current.src} alt={current.name} loading="lazy" draggable={false} className="w-full max-h-40 object-contain rounded select-none" />}
        </div>
      )}
      {entries.length > 1 && (
        <div className="flex items-center justify-between gap-2">
          <button type="button" className={button} onClick={move(-1)} title={t('preview.prev')}>‹</button>
          <span className="text-cyan-300">
            {position + 1} / {entries.length}
            {total > entries.length ? ` (of ${total})` : ''}
          </span>
          <button type="button" className={button} onClick={move(1)} title={t('preview.next')}>›</button>
        </div>
      )}
      <div className="text-cyan-300 text-[9px] break-all leading-snug">
        {current.name}
        {current.size ? ` · ${current.size}` : ''}
      </div>
      {current.source && <div className="truncate text-[9px] text-slate-400" title={current.source}>{current.source}</div>}
      {current.text && <pre className="nodrag nowheel max-h-32 overflow-auto whitespace-pre-wrap break-words text-[10px] text-slate-200">{current.text}</pre>}
      {current.caption && (
        <div className="nowheel max-h-14 overflow-y-auto text-violet-200 text-[9px] leading-snug break-words">{current.caption}</div>
      )}
    </div>
  );
}
