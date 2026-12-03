import { useEffect, useState } from 'react';
import { useI18n } from '../i18n';
import { describeTransfer, useTransfers } from '../lib/transfers';

interface Props {
  stage: string;
  label: string;
  percent: number;
  left?: string;
  right?: string;
  /** no measurable progress (a zip being unpacked): the bar moves on its own */
  busy?: boolean;
}

/** The progress card at the top of the canvas, used for model loading and for file transfers. */
export function TopProgress({ stage, label, percent, left, right, busy }: Props) {
  return (
    <div className="w-full max-w-xl rounded-2xl bg-[#0b1324]/95 border border-sky-400/50 backdrop-blur-xl shadow-2xl shadow-sky-950/60 p-3.5 space-y-2">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <span className="px-2 py-0.5 rounded-md bg-sky-500/25 border border-sky-400/50 text-[10px] font-mono font-bold uppercase tracking-wider text-sky-200 animate-pulse shrink-0">
            {stage}
          </span>
          <span className="text-xs font-semibold text-white truncate" title={label}>
            {label}
          </span>
        </div>
        {!busy && <span className="text-sm font-mono font-bold text-sky-300 shrink-0">{Math.round(percent)}%</span>}
      </div>
      <div className="w-full h-2.5 rounded-full bg-slate-800/90 overflow-hidden border border-slate-700/60">
        <div
          className={`h-full bg-gradient-to-r from-sky-500 via-cyan-400 to-indigo-400 transition-all duration-300 ${busy ? 'animate-pulse' : ''}`}
          style={{ width: `${busy ? 100 : Math.max(4, Math.min(100, percent))}%` }}
        />
      </div>
      {(left || right) && (
        <div className="flex items-center justify-between gap-3 text-[11px] font-mono text-sky-200/85">
          <span className="truncate">{left}</span>
          <span className="text-slate-400 shrink-0">{right}</span>
        </div>
      )}
    </div>
  );
}

/** Every upload in progress, one card each. */
export function TransferProgress() {
  const { t } = useI18n();
  const transfers = useTransfers();
  const [, tick] = useState(0);
  useEffect(() => {
    if (!transfers.length) return;
    const timer = window.setInterval(() => tick((n) => n + 1), 1000); // speed and time left keep moving
    return () => window.clearInterval(timer);
  }, [transfers.length]);
  if (!transfers.length) return null;
  return (
    <>
      {transfers.map((transfer) => {
        const info = describeTransfer(transfer);
        const extracting = transfer.stage === 'extract';
        return (
          <TopProgress
            key={transfer.id}
            stage={t(extracting ? 'upload.stage_extract' : 'upload.stage_upload')}
            label={transfer.label}
            percent={info.percent}
            busy={extracting}
            left={extracting ? t('upload.extracting') : `${info.amount} · ${info.speed}`}
            right={extracting ? undefined : `ETA ${info.eta}`}
          />
        );
      })}
    </>
  );
}
