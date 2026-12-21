import { Cpu, Eraser, Flame, MemoryStick, Zap } from 'lucide-react';
import { useState } from 'react';
import { useI18n } from '../i18n';
import type { LiveSystemStats } from '../types/graph';
import { freeVram, gb, studioHeldMb, type FreeVramResult } from '../lib/freeVram';

interface SystemMonitorBarProps {
  stats: LiveSystemStats | null;
}

export function SystemMonitorBar({ stats }: SystemMonitorBarProps) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useState(false);
  const [freeing, setFreeing] = useState(false);
  const [freed, setFreed] = useState<FreeVramResult | null>(null);
  const [freeError, setFreeError] = useState<string | null>(null);
  const held = studioHeldMb(stats);
  const runFree = async () => {
    setFreeing(true);
    setFreeError(null);
    try {
      setFreed(await freeVram());
    } catch (err) {
      setFreeError((err as Error).message);
    } finally {
      setFreeing(false);
    }
  };
  const gpu = stats?.gpus?.[0];
  const ram = stats?.ram;
  const cpu = stats?.cpu;

  return (
    <div className="relative">
      <button
        onClick={() => setExpanded((v) => !v)}
        className="flex items-center gap-2 px-2 sm:px-2.5 py-1.5 rounded-xl bg-slate-900/90 hover:bg-slate-800/90 border border-slate-700/70 text-[10.5px] font-mono tabular-nums whitespace-nowrap transition-colors cursor-pointer"
        title={t('sys.tooltip')}
      >
        <span className="flex items-center gap-1.5 text-emerald-300">
          <Cpu className="max-[379px]:hidden w-3.5 h-3.5 shrink-0" />
          <span>
            GPU <span className="inline-block w-[4ch] text-right">{gpu ? `${gpu.util_pct.toFixed(0)}%` : '—'}</span>
            <span className="max-sm:hidden"> · <span className="inline-block w-[5ch] text-right">{gpu ? (gpu.vram_used_mb / 1024).toFixed(1) : '—'}</span>/<span className="inline-block w-[3ch] text-right">{gpu ? (gpu.vram_total_mb / 1024).toFixed(0) : '—'}</span>GB</span>
          </span>
        </span>
        <span className="hidden 2xl:flex items-center gap-1.5 text-sky-300 border-l border-slate-700 pl-3">
          <MemoryStick className="w-3.5 h-3.5" />
          <span>RAM <span className="inline-block w-[6ch] text-right">{ram?.total_gb ? ram.used_gb.toFixed(1) : '—'}</span>/<span className="inline-block w-[4ch] text-right">{ram?.total_gb ? ram.total_gb.toFixed(0) : '—'}</span>GB</span>
        </span>
        <span className="hidden xl:flex items-center gap-1 text-amber-300 border-l border-slate-700 pl-3">
          <Flame className="w-3 h-3" />
          <span className="w-[5ch] text-right">{gpu ? `${gpu.temp_c.toFixed(0)}°C` : '—'}</span>
        </span>
      </button>

      {expanded && stats && (
        <div className="absolute right-0 mt-2 w-80 max-md:fixed max-md:inset-x-2 max-md:top-12 max-md:w-auto max-md:max-h-[calc(100dvh-4rem)] max-md:overflow-y-auto rounded-2xl bg-[#0e131f]/98 border border-slate-700/80 shadow-2xl p-4 space-y-3 z-50 backdrop-blur-md">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-white">{t('sys.title')}</span>
            <span className="text-[10px] text-emerald-400 flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
              Live
            </span>
          </div>

          {/* Per-GPU cards */}
          {stats.gpus.map((g) => (
            <div key={g.index} className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800 space-y-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-semibold text-slate-200 truncate">
                  GPU {g.index}: {g.name.replace('NVIDIA GeForce ', '')}
                </span>
                <span className="text-amber-300 font-mono flex items-center gap-1 shrink-0">
                  <Zap className="w-3 h-3" />
                  {g.power_w.toFixed(0)}W · {g.temp_c}°C
                </span>
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-[10px] font-mono text-slate-400">
                  <span>{t('sys.vram')}</span>
                  <span>
                    {(g.vram_used_mb / 1024).toFixed(2)} / {(g.vram_total_mb / 1024).toFixed(1)} GB ({g.vram_pct}%)
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-emerald-500 to-cyan-400 transition-all"
                    style={{ width: `${Math.min(100, g.vram_pct)}%` }}
                  />
                </div>
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-[10px] font-mono text-slate-400">
                  <span>{t('sys.compute')}</span>
                  <span>{g.util_pct}%</span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-indigo-500 to-violet-400 transition-all"
                    style={{ width: `${Math.min(100, g.util_pct)}%` }}
                  />
                </div>
              </div>
            </div>
          ))}

          {/* what the Studio itself holds, and freeing it (never restarts anything) */}
          <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800 space-y-2">
            <div className="flex justify-between text-[10px] font-mono text-slate-400">
              <span>{t('sys.studio_held')}</span>
              <span>{gb(held)} GB</span>
            </div>
            <button
              type="button"
              onClick={() => void runFree()}
              disabled={freeing || Boolean(stats.studio_busy)}
              title={stats.studio_busy ? t('sys.free_busy') : t('sys.free_hint')}
              className="w-full flex items-center justify-center gap-1.5 px-2 py-1 rounded-lg border border-emerald-600/60 text-[11px] text-emerald-200 hover:bg-emerald-500/10 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
            >
              <Eraser className="w-3.5 h-3.5" />
              {freeing ? t('sys.freeing') : t('sys.free_vram')}
            </button>
            {freeError && <p className="text-[10px] text-rose-300">{freeError}</p>}
            {freed && <FreeReport result={freed} />}
          </div>

          {/* System RAM & CPU */}
          <div className="grid grid-cols-2 gap-2">
            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800 space-y-1">
              <div className="text-[10px] text-slate-400">{t('sys.ram')}</div>
              <div className="text-xs font-mono font-semibold text-sky-300">
                {stats.ram.used_gb.toFixed(1)} / {stats.ram.total_gb.toFixed(0)} GB
              </div>
              <div className="h-1 rounded-full bg-slate-800 overflow-hidden">
                <div className="h-full bg-sky-400" style={{ width: `${Math.min(100, stats.ram.pct)}%` }} />
              </div>
            </div>

            <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800 space-y-1">
              <div className="text-[10px] text-slate-400">CPU ({cpu?.cores ?? 0} cores)</div>
              <div className="text-xs font-mono font-semibold text-violet-300">
                {cpu?.pct ?? 0}% (load {cpu?.load_1m ?? 0})
              </div>
              <div className="h-1 rounded-full bg-slate-800 overflow-hidden">
                <div className="h-full bg-violet-400" style={{ width: `${Math.min(100, cpu?.pct ?? 0)}%` }} />
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

/** What a Free VRAM did, and what still holds memory when some is left (a leak to report). */
export function FreeReport({ result }: { result: FreeVramResult }) {
  const { t } = useI18n();
  const left = result.after.reduce((sum, gpu) => sum + gpu.allocated_mb, 0);
  return (
    <div className="space-y-1 text-[10px]">
      <p className={result.stuck ? 'text-amber-300' : 'text-emerald-300'}>
        {result.stuck
          ? t('sys.free_stuck', { freed: gb(Math.max(0, result.freed_mb)), left: gb(left) })
          : t('sys.free_done', { freed: gb(Math.max(0, result.freed_mb)) })}
      </p>
      {result.holders.map((h) => (
        <p key={`${h.what}-${h.held_by}`} className="font-mono text-slate-400 break-all">
          {gb(h.mb)} GB · {h.what.split('.').pop()}
          {h.held_by && <span className="text-slate-500"> ← {h.held_by}</span>}
        </p>
      ))}
    </div>
  );
}
