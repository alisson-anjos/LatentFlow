import { Eraser } from 'lucide-react';
import { useState } from 'react';
import { createPortal } from 'react-dom';
import { useI18n } from '../i18n';
import { freeVram, gb, type FreeVramResult } from '../lib/freeVram';
import { FreeReport } from './SystemMonitorBar';

interface Props {
  /** GPU memory the Studio holds (MB) while no run is active */
  heldMb: number;
  /** what was asked for: start the training or queue it */
  onProceed: () => void;
  onCancel: () => void;
}

/**
 * Asked before a run starts when the Studio still holds GPU memory from a finished one: free it first, start anyway,
 * or cancel. Freeing never restarts anything; when memory stays held, what holds it is shown.
 */
export function VramGuardDialog({ heldMb, onProceed, onCancel }: Props) {
  const { t } = useI18n();
  const [freeing, setFreeing] = useState(false);
  const [result, setResult] = useState<FreeVramResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const freeThenStart = async () => {
    setFreeing(true);
    setError(null);
    try {
      const done = await freeVram();
      if (!done.stuck) {
        onProceed();
        return;
      }
      setResult(done);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setFreeing(false);
    }
  };

  return createPortal(
    <div className="fixed inset-0 z-[70] bg-black/70 backdrop-blur-sm flex items-center justify-center p-4" onClick={onCancel}>
      <div
        role="dialog"
        aria-label={t('vram_guard.title', { held: gb(heldMb) })}
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-md rounded-2xl bg-[#0e131f] border border-slate-700 shadow-2xl p-5 space-y-3"
      >
        <h2 className="text-sm font-semibold text-white">{t('vram_guard.title', { held: gb(heldMb) })}</h2>
        <p className="text-[12px] text-slate-300">{t('vram_guard.body')}</p>
        {result && <FreeReport result={result} />}
        {result && <p className="text-[11px] text-slate-400">{t('vram_guard.stuck_hint')}</p>}
        {error && <p className="text-[11px] text-rose-300">{error}</p>}
        <div className="flex flex-wrap justify-end gap-2 pt-1">
          <button type="button" onClick={onCancel} className="px-3 py-1.5 rounded-lg text-[12px] text-slate-300 hover:text-white cursor-pointer">
            {t('vram_guard.cancel')}
          </button>
          <button
            type="button"
            onClick={onProceed}
            className="px-3 py-1.5 rounded-lg border border-slate-600 text-[12px] text-slate-200 hover:bg-slate-800 cursor-pointer"
          >
            {t('vram_guard.start_anyway')}
          </button>
          {!result && (
            <button
              type="button"
              onClick={() => void freeThenStart()}
              disabled={freeing}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-[12px] text-white disabled:opacity-50 cursor-pointer"
            >
              <Eraser className="w-3.5 h-3.5" />
              {freeing ? t('sys.freeing') : t('vram_guard.free_and_start')}
            </button>
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}
