import { useRef, useState } from 'react';
import { useI18n } from '../i18n';
import type { NodeMetricSnapshot } from '../types/graph';

interface Props {
  metric?: NodeMetricSnapshot;
  target?: string | null;
  mode?: string;
}

export function DatasetPreview({ metric, target = metric?.preview_image, mode = 'side_by_side' }: Props) {
  const { t } = useI18n();
  const datasetDialog = useRef<HTMLDialogElement>(null);
  const [datasetPreview, setDatasetPreview] = useState<{
    short: string; label: string; src?: string | null; filename?: string;
  }[]>([]);
  const guides = metric?.guide_items?.length ? metric.guide_items : metric?.guide_image
    ? [{ src: metric.guide_image, filename: undefined, folder: undefined }]
    : [];
  const media = [
    ...(target && mode !== 'guide_only' ? [{
      short: t('node.preview_target_short'), label: t('layout.target'),
      src: target, filename: typeof metric?.details?.current_file === 'string' ? metric.details.current_file : undefined,
    }] : []),
    ...(mode !== 'target_only' ? guides.map((guide, index) => ({
      short: guide.folder || `#${index + 1}`, label: t('node.preview_input', { number: index + 1 }),
      src: guide.src, filename: [guide.folder, guide.filename].filter(Boolean).join('/'),
    })) : []),
  ];
  if (mode === 'off' || !media.length) return null;
  return (
    <div className="nodrag flex flex-wrap items-center gap-1">
      <button
        type="button"
        className="text-[10px] text-sky-300 underline underline-offset-2"
        onClick={(event) => {
          event.stopPropagation();
          setDatasetPreview(media);
          datasetDialog.current?.showModal();
        }}
      >
        {t('node.preview_open')}
      </button>
      {media.map(({ short, label, filename }) => (
        <span key={label} className="max-w-16 truncate rounded bg-slate-900 px-1 text-[9px] text-slate-300"
          title={filename ? `${label} · ${filename}` : label}>
          {short}
        </span>
      ))}
      <dialog ref={datasetDialog} className="m-auto w-[min(94vw,80rem)] max-w-none rounded-xl border border-slate-700 bg-slate-950 p-4 text-slate-100 backdrop:bg-black/70"
        aria-label={t('node.preview')}
        onPointerDown={(event) => event.stopPropagation()}
        onClick={(event) => {
          event.stopPropagation();
          if (event.target === event.currentTarget) event.currentTarget.close();
        }}>
        <div className="space-y-3">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-sm font-semibold">{t('node.preview')}</h2>
            <button type="button" className="rounded border border-slate-700 px-2 py-1 text-xs"
              onClick={() => datasetDialog.current?.close()}>{t('common.close')}</button>
          </div>
          <div className="flex gap-3 overflow-x-auto pb-2">
          {datasetPreview.map(({ label, src, filename }) => (
            <figure key={label} className="flex-1 basis-64 min-w-48 rounded border border-slate-800 p-2">
                <figcaption className="mb-2 break-all text-xs text-slate-300">
                  {label}{filename && ` · ${filename}`}
                </figcaption>
                {src && <img src={src} alt={label} className="max-h-[65vh] w-full object-contain" />}
              </figure>
            ))}
          </div>
        </div>
      </dialog>
    </div>
  );
}
