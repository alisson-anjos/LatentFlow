import { AlertTriangle, ArrowLeftRight, Plus, X } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import { useI18n } from '../i18n';
import type { ParamSpec } from '../types/graph';

/* Fields that edit a list. The saved value stays the text that the backend reads. */

interface FieldProps {
  value: string;
  onChange: (value: string) => void;
}

const BOX = 'rounded-lg bg-slate-950 border border-slate-700/80 px-2 py-1.5 text-xs font-mono text-slate-100 focus:outline-none focus:border-indigo-400';
const ADD = 'inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-indigo-500/15 hover:bg-indigo-500/30 border border-indigo-400/35 text-[11px] font-medium text-indigo-200 cursor-pointer';
const chip = (on: boolean) => `px-2.5 py-1 rounded-lg border text-[11px] font-medium cursor-pointer transition-colors ${
  on ? 'bg-indigo-500/35 border-indigo-400 text-white' : 'bg-slate-900 border-slate-700/80 text-slate-400 hover:text-slate-200'}`;

/** Keeps what is being typed, and hands over only numbers within the limits. */
function NumberBox({ value, min, max, step, label, onChange, className = 'w-full' }: {
  value: number; min: number; max?: number; step?: number; label: string; onChange: (n: number) => void; className?: string;
}) {
  const [draft, setDraft] = useState(String(value));
  useEffect(() => setDraft(String(value)), [value]);
  const read = (text: string) => {
    const n = Number(text);
    return text.trim() && Number.isFinite(n) && n >= min && (max === undefined || n <= max) ? n : null;
  };
  return (
    <input
      type="number" aria-label={label} title={label} value={draft} min={min} max={max} step={step ?? 'any'}
      onChange={(e) => {
        setDraft(e.target.value);
        const n = read(e.target.value);
        if (n !== null) onChange(n);
      }}
      onBlur={() => { if (read(draft) === null) setDraft(String(value)); }}
      className={`${BOX} ${className} ${read(draft) === null ? 'border-rose-500' : ''}`}
    />
  );
}

function Labelled({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0 space-y-1">
      <div className="text-[10px] text-slate-400">{label}</div>
      {children}
    </div>
  );
}

function RemoveButton({ onClick }: { onClick: () => void }) {
  const { t } = useI18n();
  return (
    <button type="button" onClick={onClick} title={t('list.remove')} aria-label={t('list.remove')}
      className="shrink-0 p-1 rounded-md text-slate-500 hover:text-rose-400 cursor-pointer">
      <X className="w-3.5 h-3.5" />
    </button>
  );
}

/** A line that the fields cannot show: it stays visible and can be corrected or removed. */
function UnreadLine({ text, onChange, onRemove }: { text: string; onChange: (s: string) => void; onRemove: () => void }) {
  const { t } = useI18n();
  return (
    <div className="flex items-center gap-2 rounded-xl border border-amber-500/40 bg-amber-950/20 p-2">
      <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-300" />
      <input type="text" value={text} title={t('list.unread')} aria-label={t('list.unread')}
        onChange={(e) => onChange(e.target.value)} className={`${BOX} flex-1 min-w-0`} />
      <RemoveButton onClick={onRemove} />
    </div>
  );
}

// --- clips: "640x352 3.3s 12.5fps 1" per line ---

interface Clip { width: number; height: number; seconds: number; fps: number; weight: number }

const CLIP = /^(\d+)\s*[x×]\s*(\d+)\s+([\d.]+)\s*s\s+([\d.]+)\s*fps(?:\s+[x×]?\s*([\d.]+))?$/i;
const SIZES: [number, number][] = [[448, 256], [640, 352], [896, 512], [1280, 720]];
const RATES = [12.5, 25];

function readClip(line: string): Clip | string {
  const found = CLIP.exec(line);
  if (!found) return line;
  const [width, height, seconds, fps, weight] = found.slice(1).map((x) => Number(x ?? 1));
  const clip = { width, height, seconds, fps, weight };
  return Object.values(clip).every((n) => n > 0) ? clip : line;
}

const writeClip = (c: Clip | string) => (typeof c === 'string' ? c : `${c.width}x${c.height} ${c.seconds}s ${c.fps}fps ${c.weight}`);

function ClipsField({ value, onChange }: FieldProps) {
  const { t } = useI18n();
  const rows = value.split('\n').map((s) => s.trim()).filter(Boolean).map(readClip);
  const total = rows.reduce((sum, r) => sum + (typeof r === 'string' ? 0 : r.weight), 0);
  const save = (next: (Clip | string)[]) => onChange(next.map(writeClip).join('\n'));
  const replace = (i: number, row: Clip | string) => save(rows.map((r, k) => (k === i ? row : r)));
  const remove = (i: number) => save(rows.filter((_, k) => k !== i));
  const last = [...rows].reverse().find((r): r is Clip => typeof r !== 'string');
  return (
    <div className="space-y-2" data-testid="clips-field">
      {rows.map((row, i) => typeof row === 'string' ? (
        <UnreadLine key={i} text={row} onChange={(s) => replace(i, s)} onRemove={() => remove(i)} />
      ) : (
        <div key={i} data-testid="clip-row" className="rounded-xl bg-slate-900/80 border border-slate-700/70 p-2.5 space-y-2">
          <div className="flex items-end gap-1.5">
            <div className="flex-1 min-w-0"><Labelled label={t('clips.width')}>
              <NumberBox label={t('clips.width')} value={row.width} min={16} max={8192} step={16} onChange={(width) => replace(i, { ...row, width })} />
            </Labelled></div>
            <button type="button" title={t('clips.swap')} aria-label={t('clips.swap')}
              onClick={() => replace(i, { ...row, width: row.height, height: row.width })}
              className="p-1.5 mb-0.5 rounded-md text-slate-400 hover:text-white cursor-pointer">
              <ArrowLeftRight className="w-3.5 h-3.5" />
            </button>
            <div className="flex-1 min-w-0"><Labelled label={t('clips.height')}>
              <NumberBox label={t('clips.height')} value={row.height} min={16} max={8192} step={16} onChange={(height) => replace(i, { ...row, height })} />
            </Labelled></div>
            {rows.length > 1 && <RemoveButton onClick={() => remove(i)} />}
          </div>
          <div className="grid grid-cols-3 gap-2">
            <Labelled label={t('clips.seconds')}>
              <NumberBox label={t('clips.seconds')} value={row.seconds} min={0.1} max={120} step={0.1} onChange={(seconds) => replace(i, { ...row, seconds })} />
            </Labelled>
            <Labelled label={t('clips.fps')}>
              <select aria-label={t('clips.fps')} value={row.fps} onChange={(e) => replace(i, { ...row, fps: Number(e.target.value) })} className={`${BOX} w-full`}>
                {[...new Set([...RATES, row.fps])].sort((a, b) => a - b).map((r) => <option key={r} value={r}>{r}</option>)}
              </select>
            </Labelled>
            <Labelled label={t('clips.weight')}>
              <NumberBox label={t('clips.weight')} value={row.weight} min={0.1} max={100} step={1} onChange={(weight) => replace(i, { ...row, weight })} />
            </Labelled>
          </div>
          <div className="flex items-center gap-2">
            <div className="flex-1 h-1 rounded-full bg-slate-800 overflow-hidden">
              <div className="h-full bg-indigo-400" style={{ width: `${(100 * row.weight) / total}%` }} />
            </div>
            <span className="text-[10px] text-slate-400">{t('clips.share', { percent: Math.round((100 * row.weight) / total) })}</span>
          </div>
        </div>
      ))}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[10px] text-slate-400">{t('clips.add')}</span>
        {SIZES.map(([width, height]) => (
          <button key={width} type="button" className={ADD}
            onClick={() => save([...rows, { seconds: last?.seconds ?? 3.3, fps: last?.fps ?? 12.5, weight: 1, width, height }])}>
            <Plus className="w-3 h-3" />{width}×{height}
          </button>
        ))}
      </div>
    </div>
  );
}

// --- whole numbers to pick: "6, 8" ---

function NumbersField({ value, onChange, choices }: FieldProps & { choices: string[] }) {
  const { t } = useI18n();
  const parts = value.split(/[,;]/).map((s) => s.trim()).filter(Boolean);
  const picked = parts.filter((s) => /^[1-9]\d*$/.test(s)).map(Number);
  const all = [...new Set([...choices.map(Number), ...picked])].sort((a, b) => a - b);
  const toggle = (n: number) => {
    const next = picked.includes(n) ? picked.filter((x) => x !== n) : [...picked, n];
    if (next.length) onChange([...new Set(next)].sort((a, b) => a - b).join(', '));
  };
  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap gap-1.5">
        {all.map((n) => (
          <button key={n} type="button" aria-pressed={picked.includes(n)} onClick={() => toggle(n)} className={chip(picked.includes(n))}>{n}</button>
        ))}
      </div>
      {(!picked.length || picked.length < parts.length) && <p className="text-[10px] text-amber-300">{t('list.unread')} {value}</p>}
    </div>
  );
}

// --- ranges of blocks: "2-9,30-37", empty for all ---

function RangesField({ value, onChange }: FieldProps) {
  const { t } = useI18n();
  const rows = value.split(',').map((s) => s.trim()).filter(Boolean).map((s) => {
    const found = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(s);
    return found ? { from: Number(found[1]), to: Number(found[2] ?? found[1]) } : s;
  });
  type Row = (typeof rows)[number];
  const save = (next: Row[]) => onChange(next.map((r) => (typeof r === 'string' ? r : r.from === r.to ? `${r.from}` : `${r.from}-${r.to}`)).join(','));
  const replace = (i: number, row: Row) => save(rows.map((r, k) => (k === i ? row : r)));
  const remove = (i: number) => save(rows.filter((_, k) => k !== i));
  return (
    <div className="space-y-2">
      <div className="flex gap-1.5">
        <button type="button" aria-pressed={!rows.length} onClick={() => onChange('')} className={chip(!rows.length)}>{t('list.all')}</button>
        <button type="button" aria-pressed={!!rows.length} onClick={() => { if (!rows.length) save([{ from: 10, to: 25 }]); }} className={chip(!!rows.length)}>{t('list.only')}</button>
      </div>
      {rows.map((row, i) => typeof row === 'string' ? (
        <UnreadLine key={i} text={row} onChange={(s) => replace(i, s)} onRemove={() => remove(i)} />
      ) : (
        <div key={i} className="flex items-center gap-2">
          <span className="text-[10px] text-slate-400">{t('list.from')}</span>
          <NumberBox label={t('list.from')} value={row.from} min={0} step={1} onChange={(n) => { const from = Math.round(n); replace(i, { from, to: Math.max(from, row.to) }); }} />
          <span className="text-[10px] text-slate-400">{t('list.to')}</span>
          <NumberBox label={t('list.to')} value={row.to} min={row.from} step={1} onChange={(n) => replace(i, { ...row, to: Math.round(n) })} />
          <RemoveButton onClick={() => remove(i)} />
        </div>
      ))}
      {!!rows.length && (
        <button type="button" className={ADD} onClick={() => {
          const end = Math.max(-1, ...rows.map((r) => (typeof r === 'string' ? -1 : r.to)));
          save([...rows, { from: end + 1, to: end + 4 }]);
        }}><Plus className="w-3 h-3" />{t('list.add_range')}</button>
      )}
    </div>
  );
}

// --- words to pick: "attention, shared", empty for all ---

function WordsField({ value, onChange, choices }: FieldProps & { choices: string[] }) {
  const { t } = useI18n();
  const [other, setOther] = useState('');
  const picked = value.split(',').map((s) => s.trim()).filter(Boolean);
  const add = () => {
    const words = other.split(',').map((s) => s.trim()).filter(Boolean);
    if (words.length) onChange([...new Set([...picked, ...words])].join(', '));
    setOther('');
  };
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <button type="button" aria-pressed={!picked.length} onClick={() => onChange('')} className={chip(!picked.length)}>{t('list.all')}</button>
      {[...new Set([...choices, ...picked])].map((word) => (
        <button key={word} type="button" aria-pressed={picked.includes(word)} className={chip(picked.includes(word))}
          onClick={() => onChange((picked.includes(word) ? picked.filter((w) => w !== word) : [...picked, word]).join(', '))}>{word}</button>
      ))}
      <input type="text" value={other} placeholder={t('list.other')} aria-label={t('list.other')} onChange={(e) => setOther(e.target.value)}
        onBlur={add} onKeyDown={(e) => { if (e.key === 'Enter') add(); }} className={`${BOX} w-24`} />
    </div>
  );
}

/** The editor that a parameter asks for with ``editor``. */
export function ListField({ param, value, onChange }: FieldProps & { param: ParamSpec }) {
  const choices = param.suggestions ?? [];
  if (param.editor === 'clips') return <ClipsField value={value} onChange={onChange} />;
  if (param.editor === 'numbers') return <NumbersField value={value} onChange={onChange} choices={choices} />;
  if (param.editor === 'ranges') return <RangesField value={value} onChange={onChange} />;
  return <WordsField value={value} onChange={onChange} choices={choices} />;
}
