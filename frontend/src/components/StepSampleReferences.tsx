import { useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';
import { useI18n } from '../i18n';
import type { StepSampleRef } from '../types/graph';

export function StepSampleReferences({ step, sample, onClose }: {
  step: number;
  sample: StepSampleRef;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  const media = [sample, ...(sample.references || [])];
  const title = t('samples.step_references', { step });
  return createPortal(
      <dialog ref={dialog} aria-label={title} onClose={onClose} onKeyDown={(event) => event.stopPropagation()}
        className="m-auto w-[min(94vw,80rem)] max-w-none rounded-xl border border-slate-700 bg-slate-950 p-4 text-slate-100 backdrop:bg-black/70"
        onClick={(event) => {
          event.stopPropagation();
          if (event.target === event.currentTarget) event.currentTarget.close();
        }}>
        <div className="space-y-3">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-sm font-semibold">{title}</h2>
            <button type="button" className="rounded border border-slate-700 px-2 py-1 text-xs"
              onClick={() => dialog.current?.close()}>{t('common.close')}</button>
          </div>
          <div className="flex gap-3 overflow-x-auto pb-2">
            {media.map((item, index) => {
              const label = index ? t('node.preview_input', { number: index }) : t('layout.target');
              const path = encodeURIComponent(item.path);
              return (
                <figure key={index} className="min-w-48 flex-1 basis-64 rounded border border-slate-800 p-2">
                  <figcaption className="mb-2 break-all text-xs text-slate-300">
                    {label} · {[item.folder, item.name].filter(Boolean).join('/')}
                  </figcaption>
                  {(item.kind === 'image' || item.kind === 'video') &&
                    <img loading="lazy" src={`/api/dataset/image?path=${path}&max_size=768`}
                      alt={label} className="max-h-[65vh] w-full object-contain" />}
                  {item.kind === 'audio' && <audio controls preload="none" className="w-full" src={`/api/dataset/media?path=${path}`} />}
                </figure>
              );
            })}
          </div>
        </div>
      </dialog>,
      document.body,
  );
}
