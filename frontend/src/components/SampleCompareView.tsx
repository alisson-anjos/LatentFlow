import { Pause, Play } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { SamplePreview } from '../types/graph';

export type SampleCompareMode = 'side_by_side' | 'slider' | 'overlay' | 'diff';

export interface SampleCompareLabels {
  boost: string;
  play: string;
  pause: string;
}

interface SampleCompareViewProps {
  mode: SampleCompareMode;
  baseSample: SamplePreview;
  currentSample: SamplePreview;
  baseSrc: string;
  currentSrc: string;
  split: number;
  onSplitChange: (value: number) => void;
  opacity: number;
  onOpacityChange: (value: number) => void;
  diffBoost: boolean;
  onDiffBoostChange: (value: boolean) => void;
  labels: SampleCompareLabels;
}

export function SampleCompareView({
  mode,
  baseSample,
  currentSample,
  baseSrc,
  currentSrc,
  split,
  onSplitChange,
  opacity,
  onOpacityChange,
  diffBoost,
  onDiffBoostChange,
  labels,
}: SampleCompareViewProps) {
  const isVideo = Boolean(baseSample.video_url && currentSample.video_url);
  const baseVideoSrc = baseSample.video_url || '';
  const curVideoSrc = currentSample.video_url || '';
  const baseVideoRef = useRef<HTMLVideoElement | null>(null);
  const curVideoRef = useRef<HTMLVideoElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const [playing, setPlaying] = useState(true);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    if (!isVideo) return;
    setTime(0);
    setPlaying(true);
    const a = baseVideoRef.current;
    const b = curVideoRef.current;
    if (a) {
      a.currentTime = 0;
      void a.play().catch(() => {});
    }
    if (b) {
      b.currentTime = 0;
      void b.play().catch(() => {});
    }
  }, [isVideo, baseVideoSrc, curVideoSrc, mode]);

  const togglePlay = () => {
    const a = baseVideoRef.current;
    const b = curVideoRef.current;
    if (!a || !b) return;
    if (playing) {
      a.pause();
      b.pause();
      setPlaying(false);
    } else {
      a.currentTime = b.currentTime;
      void a.play().catch(() => {});
      void b.play().catch(() => {});
      setPlaying(true);
    }
  };

  const handleSeek = (nextTime: number) => {
    setTime(nextTime);
    if (baseVideoRef.current) baseVideoRef.current.currentTime = nextTime;
    if (curVideoRef.current) curVideoRef.current.currentTime = nextTime;
  };

  const updateSplitFromClientX = (clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    onSplitChange(pct);
  };

  const videoSyncBar = isVideo && (
    <div className="flex items-center gap-2 px-2.5 py-1 rounded-lg bg-slate-900/90 border border-slate-800 shrink-0">
      <button
        type="button"
        onClick={togglePlay}
        aria-label={playing ? labels.pause : labels.play}
        className="w-6 h-6 inline-flex items-center justify-center rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 cursor-pointer shrink-0"
      >
        {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
      </button>
      <input
        type="range"
        min={0}
        max={duration > 0 ? duration : 1}
        step={0.01}
        value={Math.min(time, duration > 0 ? duration : 1)}
        onChange={(e) => handleSeek(Number(e.target.value))}
        className="flex-1 accent-indigo-400 cursor-pointer"
      />
      <span className="text-[10px] font-mono text-slate-400 tabular-nums shrink-0">
        {time.toFixed(2)}s / {(duration > 0 ? duration : 0).toFixed(2)}s
      </span>
    </div>
  );

  if (mode === 'side_by_side') {
    return (
      <div className="flex-1 min-h-0 flex flex-col gap-2">
        <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="h-full min-h-0 flex flex-col items-center gap-1.5 bg-slate-900/70 p-2 rounded-xl border border-sky-500/40 overflow-hidden">
            <span className="text-[10px] font-mono uppercase tracking-wider text-sky-300 shrink-0">
              A · Step #{baseSample.step}
            </span>
            <div className="flex-1 min-h-0 w-full flex items-center justify-center overflow-hidden">
              {isVideo ? (
                <video
                  ref={baseVideoRef}
                  src={baseVideoSrc}
                  poster={baseSample.image}
                  muted
                  autoPlay
                  loop
                  playsInline
                  className="max-h-full max-w-full rounded-lg"
                />
              ) : (
                <img
                  src={baseSrc}
                  alt={`Step ${baseSample.step}`}
                  className="max-h-full max-w-full object-contain rounded-lg"
                />
              )}
            </div>
          </div>
          <div className="h-full min-h-0 flex flex-col items-center gap-1.5 bg-slate-900/70 p-2 rounded-xl border border-emerald-500/40 overflow-hidden">
            <span className="text-[10px] font-mono uppercase tracking-wider text-emerald-300 shrink-0">
              B · Step #{currentSample.step}
            </span>
            <div className="flex-1 min-h-0 w-full flex items-center justify-center overflow-hidden">
              {isVideo ? (
                <video
                  ref={curVideoRef}
                  src={curVideoSrc}
                  poster={currentSample.image}
                  muted
                  autoPlay
                  loop
                  playsInline
                  onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
                  onTimeUpdate={(e) => {
                    const t = e.currentTarget.currentTime;
                    setTime(t);
                    const other = baseVideoRef.current;
                    if (other && Math.abs(other.currentTime - t) > 0.12) {
                      other.currentTime = t;
                    }
                  }}
                  className="max-h-full max-w-full rounded-lg"
                />
              ) : (
                <img
                  src={currentSrc}
                  alt={`Step ${currentSample.step}`}
                  className="max-h-full max-w-full object-contain rounded-lg"
                />
              )}
            </div>
          </div>
        </div>
        {videoSyncBar}
      </div>
    );
  }

  const baseMedia = isVideo ? (
    <video
      ref={baseVideoRef}
      src={baseVideoSrc}
      poster={baseSample.image}
      muted
      autoPlay
      loop
      playsInline
      className="w-full h-full object-contain select-none pointer-events-none"
    />
  ) : (
    <img
      src={baseSrc}
      alt={`Step ${baseSample.step}`}
      draggable={false}
      className="w-full h-full object-contain select-none pointer-events-none"
    />
  );

  const curMediaStyle =
    mode === 'slider'
      ? { clipPath: `inset(0 0 0 ${split}%)` }
      : mode === 'overlay'
        ? { opacity: opacity / 100 }
        : { mixBlendMode: 'difference' as const };

  const curMedia = isVideo ? (
    <video
      ref={curVideoRef}
      src={curVideoSrc}
      poster={currentSample.image}
      muted
      autoPlay
      loop
      playsInline
      onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
      onTimeUpdate={(e) => {
        const t = e.currentTarget.currentTime;
        setTime(t);
        const other = baseVideoRef.current;
        if (other && Math.abs(other.currentTime - t) > 0.12) {
          other.currentTime = t;
        }
      }}
      style={curMediaStyle}
      className="absolute inset-0 w-full h-full object-contain select-none pointer-events-none"
    />
  ) : (
    <img
      src={currentSrc}
      alt={`Step ${currentSample.step}`}
      draggable={false}
      style={curMediaStyle}
      className="absolute inset-0 w-full h-full object-contain select-none pointer-events-none"
    />
  );

  return (
    <div className="flex-1 min-h-0 flex flex-col gap-2">
      <div
        ref={stageRef}
        onPointerDown={
          mode === 'slider'
            ? (e) => {
                draggingRef.current = true;
                e.currentTarget.setPointerCapture(e.pointerId);
                updateSplitFromClientX(e.clientX);
              }
            : undefined
        }
        onPointerMove={
          mode === 'slider'
            ? (e) => {
                if (!draggingRef.current) return;
                updateSplitFromClientX(e.clientX);
              }
            : undefined
        }
        onPointerUp={
          mode === 'slider'
            ? (e) => {
                draggingRef.current = false;
                if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                  e.currentTarget.releasePointerCapture(e.pointerId);
                }
              }
            : undefined
        }
        className={`relative flex-1 min-h-0 rounded-xl bg-slate-900/70 border border-slate-700/80 overflow-hidden select-none ${
          mode === 'slider' ? 'cursor-ew-resize touch-none' : ''
        }`}
      >
        <div
          style={{
            isolation: 'isolate',
            filter: mode === 'diff' && diffBoost ? 'contrast(3) brightness(1.4)' : undefined,
          }}
          className="relative w-full h-full"
        >
          {baseMedia}
          {curMedia}
        </div>

        {mode === 'slider' && (
          <div
            style={{ left: `${split}%` }}
            className="pointer-events-none absolute inset-y-0 w-0.5 bg-white/90 shadow-[0_0_8px_rgba(0,0,0,0.8)]"
          >
            <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-6 h-6 rounded-full bg-slate-950/90 border border-white/90 text-[10px] text-white flex items-center justify-center shadow-lg">
              ↔
            </div>
          </div>
        )}

        <span className="pointer-events-none absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/75 border border-sky-400/50 text-[10px] font-mono text-sky-200">
          A · Step #{baseSample.step}
        </span>
        <span className="pointer-events-none absolute top-2 right-2 px-1.5 py-0.5 rounded bg-black/75 border border-emerald-400/50 text-[10px] font-mono text-emerald-200">
          B · Step #{currentSample.step}
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-3 px-2.5 py-1.5 rounded-lg bg-slate-900/90 border border-slate-800 shrink-0">
        {mode === 'slider' && (
          <>
            <span className="text-[10px] font-mono text-slate-400 shrink-0">
              {Math.round(split)}%
            </span>
            <input
              type="range"
              min={0}
              max={100}
              value={Math.round(split)}
              onChange={(e) => onSplitChange(Number(e.target.value))}
              className="flex-1 min-w-[140px] accent-indigo-400 cursor-pointer"
            />
          </>
        )}
        {mode === 'overlay' && (
          <>
            <span className="text-[10px] font-mono text-slate-400 shrink-0">
              B: {Math.round(opacity)}%
            </span>
            <input
              type="range"
              min={0}
              max={100}
              value={Math.round(opacity)}
              onChange={(e) => onOpacityChange(Number(e.target.value))}
              className="flex-1 min-w-[140px] accent-emerald-400 cursor-pointer"
            />
          </>
        )}
        {mode === 'diff' && (
          <button
            type="button"
            onClick={() => onDiffBoostChange(!diffBoost)}
            className={`px-2 py-0.5 rounded-md text-[10px] font-mono border cursor-pointer transition-colors ${
              diffBoost
                ? 'bg-amber-500/20 border-amber-400/60 text-amber-200'
                : 'bg-slate-800 border-slate-700 text-slate-300 hover:bg-slate-700'
            }`}
          >
            {labels.boost}
          </button>
        )}
      </div>

      {videoSyncBar}
    </div>
  );
}
