import { useI18n } from '../i18n';
import type { NodeMetricSnapshot } from '../types/graph';

interface Props {
  metric?: NodeMetricSnapshot;
  target?: string | null;
  mode: string;
  onModeChange: (mode: string) => void;
}

const modes = [
  ['side_by_side', 'node.preview_both'],
  ['target_only', 'layout.target'],
  ['guide_only', 'node.preview_inputs'],
  ['off', 'node.preview_off'],
];

export function DatasetPreview({ metric, target, mode, onModeChange }: Props) {
  const { t } = useI18n();
  const guides = metric?.guide_items?.length ? metric.guide_items : metric?.guide_image
    ? [{ src: metric.guide_image, filename: undefined, folder: undefined }]
    : [];
  if (!target && !guides.length && mode !== 'off') return null;
  const media = [
    ...(target && mode !== 'guide_only' ? [{
      label: t('layout.target'), src: target, filename: metric?.details?.current_file,
    }] : []),
    ...(mode !== 'target_only' ? guides.map((guide, index) => ({
      label: guide.folder || t('node.preview_input', { number: index + 1 }),
      src: guide.src, filename: guide.filename,
    })) : []),
  ];

  return (
    <div className="nodrag nowheel space-y-1">
      <div className="flex flex-wrap gap-1" role="group" aria-label={t('node.preview')}>
        {modes.map(([value, key]) => (
          <button key={value} type="button" aria-pressed={mode === value}
            className={`rounded px-1.5 py-0.5 text-[9px] ${mode === value ? 'bg-sky-500/25 text-sky-200' : 'bg-slate-950 text-slate-400'}`}
            onClick={(event) => {
              event.stopPropagation();
              onModeChange(value);
            }}>{t(key)}</button>
        ))}
      </div>
      {mode !== 'off' && media.length > 0 && (
        <div className="flex gap-1 overflow-x-auto rounded border border-slate-800 bg-slate-950/85 p-1">
          {media.map(({ label, src, filename }, index) => (
            <figure key={index} className="min-w-14 flex-1 basis-16 overflow-hidden rounded text-center"
              title={filename ? `${label} · ${filename}` : label}>
              {src
                ? <img src={src} alt={label} draggable={false} className="h-16 w-full object-contain" />
                : <div className="flex h-16 items-center justify-center truncate px-1 text-[8px] text-slate-400">{String(filename || label)}</div>}
              <figcaption className="truncate px-1 text-[9px] text-slate-300">{label}</figcaption>
            </figure>
          ))}
        </div>
      )}
    </div>
  );
}
