import { Cpu, Flame, MemoryStick, Zap } from 'lucide-react';
import { useState } from 'react';
import { useI18n } from '../i18n';
import type { LiveSystemStats } from '../types/graph';

interface SystemMonitorBarProps {
  stats: LiveSystemStats | null;
}

export function SystemMonitorBar({ stats }: SystemMonitorBarProps) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useState(false);
  const gpu = stats?.gpus?.[0];
  const ram = stats?.ram;
  const cpu = stats?.cpu;

  return (
    <div className="relative">
      <button
        onClick={() => setExpanded((v) => !v)}
        className="flex items-center gap-2 px-2 sm:px-2.5 py-1.5 rounded-xl bg-slate-900/90 hover:bg-slate-800/90 border border-slate-700/70 text-[10.5px] font-mono whitespace-nowrap transition-colors cursor-pointer"
        title={t('sys.tooltip')}
      >
        {gpu ? (
          <span className="flex items-center gap-1.5 text-emerald-300">
            <Cpu className="max-[379px]:hidden w-3.5 h-3.5 shrink-0" />
            <span>
              GPU {gpu.util_pct.toFixed(0)}%
              <span className="max-sm:hidden"> · {(gpu.vram_used_mb / 1024).toFixed(1)}/
              {(gpu.vram_total_mb / 1024).toFixed(0)}GB</span>
            </span>
          </span>
        ) : (
          <span className="flex items-center gap-1 text-slate-400">
            <Cpu className="w-3.5 h-3.5 shrink-0" />
            <span>GPU —</span>
          </span>
        )}

        {ram && ram.total_gb > 0 && (
          <span className="hidden 2xl:flex items-center gap-1.5 text-sky-300 border-l border-slate-700 pl-3">
            <MemoryStick className="w-3.5 h-3.5" />
            <span>
              RAM {ram.used_gb.toFixed(1)}/{ram.total_gb.toFixed(0)}GB
            </span>
          </span>
        )}

        {gpu && (
          <span className="hidden xl:flex items-center gap-1 text-amber-300 border-l border-slate-700 pl-3">
            <Flame className="w-3 h-3" />
            <span>{gpu.temp_c}°C</span>
          </span>
        )}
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
