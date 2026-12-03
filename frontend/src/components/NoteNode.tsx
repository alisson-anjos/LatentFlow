import { type NodeProps } from '@xyflow/react';
import { ChevronDown, ChevronUp, Edit3, Eye, StickyNote } from 'lucide-react';
import { useState } from 'react';
import { useI18n } from '../i18n';
import type { NoteNodeData } from '../types/graph';

const NOTE_COLORS = [
  { name: 'Amber', hex: '#f59e0b' },
  { name: 'Indigo', hex: '#6366f1' },
  { name: 'Emerald', hex: '#10b981' },
  { name: 'Rose', hex: '#f43f5e' },
  { name: 'Sky', hex: '#38bdf8' },
];

function renderSimpleMarkdown(md: string) {
  const lines = md.split('\n');
  return lines.map((line, idx) => {
    const trimmed = line.trim();
    if (!trimmed) return <div key={idx} className="h-1.5" />;
    if (trimmed.startsWith('### ')) {
      return (
        <h4 key={idx} className="text-xs font-bold text-white mt-1">
          {trimmed.slice(4)}
        </h4>
      );
    }
    if (trimmed.startsWith('## ')) {
      return (
        <h3 key={idx} className="text-sm font-bold text-white mt-1">
          {trimmed.slice(3)}
        </h3>
      );
    }
    if (trimmed.startsWith('# ')) {
      return (
        <h2 key={idx} className="text-base font-bold text-white mt-1">
          {trimmed.slice(2)}
        </h2>
      );
    }
    const isBullet = trimmed.startsWith('- ') || trimmed.startsWith('* ');
    const text = isBullet ? trimmed.slice(2) : line;

    // Inline **bold** and `code`
    const parts = text.split(/(\*\*.*?\*\*|`.*?`)/g).map((part, i) => {
      if (part.startsWith('**') && part.endsWith('**')) {
        return (
          <strong key={i} className="font-semibold text-white">
            {part.slice(2, -2)}
          </strong>
        );
      }
      if (part.startsWith('`') && part.endsWith('`')) {
        return (
          <code key={i} className="px-1 py-0.5 rounded bg-slate-950/90 text-indigo-300 font-mono text-[10px]">
            {part.slice(1, -1)}
          </code>
        );
      }
      return <span key={i}>{part}</span>;
    });

    return isBullet ? (
      <div key={idx} className="flex items-start gap-1.5 text-[11px] text-slate-300 leading-relaxed">
        <span className="text-slate-500 mt-0.5">•</span>
        <span>{parts}</span>
      </div>
    ) : (
      <p key={idx} className="text-[11px] text-slate-300 leading-relaxed">
        {parts}
      </p>
    );
  });
}

export function NoteNode({ id, data, selected }: NodeProps) {
  const { t } = useI18n();
  const note = data as NoteNodeData;
  const [editing, setEditing] = useState(false);
  const accent = note.color || '#f59e0b';
  const collapsed = Boolean(note.collapsed);

  return (
    <div
      className={`w-[280px] rounded-2xl backdrop-blur-xl border transition-all shadow-xl ${
        selected ? 'ring-2 ring-white/30' : ''
      }`}
      style={{
        backgroundColor: 'rgba(15, 20, 32, 0.92)',
        borderColor: `${accent}66`,
      }}
    >
      {/* Header */}
      <div
        className="flex items-center justify-between gap-2 px-3 py-2 rounded-t-2xl border-b"
        style={{
          background: `linear-gradient(135deg, ${accent}25 0%, rgba(15,23,42,0.5) 100%)`,
          borderColor: `${accent}33`,
        }}
      >
        <div className="flex items-center gap-2 min-w-0 flex-1">
          <StickyNote className="w-3.5 h-3.5 shrink-0" style={{ color: accent }} />
          {editing ? (
            <input
              type="text"
              value={note.title}
              onChange={(e) => note.onUpdateNote?.(id, { title: e.target.value })}
              className="nodrag w-full bg-slate-950/80 border border-slate-700 rounded px-1.5 py-0.5 text-xs font-semibold text-white focus:outline-none"
            />
          ) : (
            <span
              onDoubleClick={() => setEditing(true)}
              className="text-xs font-semibold text-white truncate cursor-text"
              title={t('note.double_click_edit')}
            >
              {note.title || 'Workflow Note'}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0 nodrag">
          <button
            type="button"
            onClick={() => setEditing((v) => !v)}
            className="p-1 rounded-md text-slate-300 hover:text-white hover:bg-slate-800/80 cursor-pointer"
            title={editing ? t('note.preview_md') : t('note.edit_md')}
          >
            {editing ? <Eye className="w-3.5 h-3.5" /> : <Edit3 className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={() => note.onUpdateNote?.(id, { collapsed: !collapsed })}
            className="p-1 rounded-md text-slate-300 hover:text-white hover:bg-slate-800/80 cursor-pointer"
            title={collapsed ? t('note.expand') : t('note.minimize')}
          >
            {collapsed ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {/* Body */}
      {!collapsed && (
        <div className="p-3 space-y-2.5 nodrag">
          {editing ? (
            <>
              <textarea
                rows={5}
                value={note.content}
                onChange={(e) => note.onUpdateNote?.(id, { content: e.target.value })}
                placeholder={t('note.placeholder')}
                className="w-full rounded-xl bg-slate-950/90 border border-slate-700/80 p-2.5 font-mono text-[11px] text-slate-200 focus:outline-none focus:border-indigo-400 resize-y"
              />
              <div className="flex items-center justify-between">
                <span className="text-[10px] text-slate-500">{t('note.color')}</span>
                <div className="flex items-center gap-1.5">
                  {NOTE_COLORS.map((c) => (
                    <button
                      key={c.hex}
                      type="button"
                      onClick={() => note.onUpdateNote?.(id, { color: c.hex })}
                      className={`w-4 h-4 rounded-full cursor-pointer transition-transform ${
                        accent === c.hex ? 'scale-125 ring-2 ring-white' : 'opacity-75 hover:opacity-100'
                      }`}
                      style={{ backgroundColor: c.hex }}
                      title={c.name}
                    />
                  ))}
                </div>
              </div>
            </>
          ) : (
            <div
              onDoubleClick={() => setEditing(true)}
              className="space-y-1 cursor-text min-h-[36px]"
              title={t('note.edit_hint')}
            >
              {renderSimpleMarkdown(note.content)}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
