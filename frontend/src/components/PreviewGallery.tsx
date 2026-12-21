import { Maximize2 } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useI18n } from '../i18n';

export interface GalleryEntry {
  name: string;
  caption?: string;
  src?: string;
  size?: string;
  kind?: string;
  text?: string;
  spans?: [string, boolean][];
  media_url?: string;
  source?: string;
}

/** Steps through every item that reached a Data Preview node. */
export default function PreviewGallery({ entries, total, expandable = false, compact = false }: {
  entries: GalleryEntry[];
  total: number;
  expandable?: boolean;
  compact?: boolean;
}) {
  const { t } = useI18n();
  const [index, setIndex] = useState(0);
  const [expanded, setExpanded] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const opener = useRef<HTMLButtonElement>(null);
  const position = Math.min(index, entries.length - 1);
  const current = entries[position];

  useEffect(() => {
    if (expanded && current && dialog.current && !dialog.current.open) dialog.current.showModal();
  }, [expanded, current]);

  if (!current) return null;
  const move = (step: number) => {
    setIndex((i) => (Math.min(i, entries.length - 1) + step + entries.length) % entries.length);
  };
  const button = 'nodrag px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-cyan-200 cursor-pointer';
  const navigation = entries.length > 1 && (
    <div className="flex items-center justify-between gap-2">
      <button type="button" className={button} onClick={(event) => { event.stopPropagation(); move(-1); }} aria-label={t('preview.prev')}>‹</button>
      <span className="text-cyan-300 tabular-nums">
        {position + 1} / {entries.length}
        {total > entries.length ? ` (${total})` : ''}
      </span>
      <button type="button" className={button} onClick={(event) => { event.stopPropagation(); move(1); }} aria-label={t('preview.next')}>›</button>
    </div>
  );

  const renderEntry = (large: boolean) => {
    const src = large && current.src?.startsWith('/api/dataset/image?')
      ? current.src.replace(/([?&])max_size=\d+/, '$1max_size=1600')
      : current.src;
    const height = large ? 'max-h-[68dvh]' : 'max-h-40';
    return (
      <div className="space-y-1">
        {(src || current.media_url) && (
          <div className="nodrag flex items-center justify-center overflow-hidden rounded-lg border border-cyan-500/30 bg-[#070a12] p-1">
            {current.kind === 'video' && current.media_url
              ? <video key={current.media_url} src={current.media_url} poster={src} controls preload="none" className={`w-full ${height}`} />
              : current.kind === 'audio' && current.media_url
                ? <audio key={current.media_url} src={current.media_url} controls preload="none" className="w-full" />
                : <img src={src} alt={current.name} loading={large ? 'eager' : 'lazy'} draggable={false} className={`w-full ${height} object-contain rounded select-none`} />}
          </div>
        )}
        <div className={`break-all leading-snug text-cyan-300 ${large ? 'text-sm' : 'text-[9px]'}`}>
          {current.name}
          {current.size ? ` · ${current.size}` : ''}
        </div>
        {current.source && <div className={`text-slate-400 ${large ? 'break-all text-xs' : 'truncate text-[9px]'}`} title={current.source}>{current.source}</div>}
        {current.spans && (
          <pre className="nodrag nowheel max-h-[40dvh] overflow-auto whitespace-pre-wrap break-words text-xs">
            {current.spans.map(([text, active], i) => <span key={i} className={active ? 'bg-emerald-500/15 text-emerald-300' : 'text-slate-400'}>{text}</span>)}
          </pre>
        )}
        {current.text && <pre className={`nodrag nowheel overflow-auto whitespace-pre-wrap break-words text-slate-200 ${large ? 'max-h-[45dvh] text-sm' : 'max-h-32 text-[10px]'}`}>{current.text}</pre>}
        {current.caption && <div className={`nowheel overflow-y-auto break-words leading-snug text-violet-200 ${large ? 'text-sm' : 'max-h-14 text-[9px]'}`}>{current.caption}</div>}
      </div>
    );
  };

  return (
    <div className={compact ? 'shrink-0' : 'space-y-1.5'}>
      {expandable && (
        <button ref={opener} type="button" className={`${button} inline-flex items-center gap-1 whitespace-nowrap`}
          onClick={(event) => { event.stopPropagation(); setExpanded(true); }}>
          <Maximize2 className="h-3 w-3" aria-hidden="true" />
          {t('preview.view_result')}
        </button>
      )}
      {!compact && !expanded && renderEntry(false)}
      {!compact && !expanded && navigation}
      {expanded && createPortal(
        <dialog ref={dialog} aria-label={t('preview.view_result')}
          className="m-auto w-[min(94vw,64rem)] max-w-none max-h-[92dvh] overflow-y-auto rounded-xl border border-slate-700 bg-slate-950 p-4 text-slate-100 backdrop:bg-black/75"
          onClose={() => { setExpanded(false); opener.current?.focus(); }}
          onClick={(event) => {
            event.stopPropagation();
            if (event.target === event.currentTarget) event.currentTarget.close();
          }}
          onKeyDown={(event) => {
            event.stopPropagation();
            if (event.target instanceof HTMLMediaElement || entries.length < 2) return;
            if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
              event.preventDefault();
              move(event.key === 'ArrowLeft' ? -1 : 1);
            }
          }}>
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-3">
              <h2 className="text-sm font-semibold">{t('preview.view_result')}</h2>
              <button type="button" className={button} onClick={() => dialog.current?.close()}>{t('common.close')}</button>
            </div>
            {navigation}
            {renderEntry(true)}
          </div>
        </dialog>,
        document.body,
      )}
    </div>
  );
}
