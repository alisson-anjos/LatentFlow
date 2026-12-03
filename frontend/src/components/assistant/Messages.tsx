import { Check, Loader2, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useI18n } from '../../i18n';
import { RichText } from './RichText';
import type { AssistantMessage, ToolCall } from './types';

function effect(call: ToolCall, t: (key: string) => string): string {
  if (call.name === 'create_from_template' || (call.name === 'show_workflow' && !call.args.replace_tab_id)) return t('assistant.effect_new');
  const target = call.args.replace_tab_id ?? call.args.tab_id;
  if (call.name === 'show_workflow') return t('assistant.effect_replace').replace('{tab}', String(target));
  if (call.name === 'update_tab' || call.name === 'organise_tab') return t('assistant.effect_change').replace('{tab}', String(target));
  if (call.name === 'start_run') return t('assistant.effect_run').replace('{tab}', String(target));
  return '';
}

function Approval({ calls, busy, onDecide }: { calls: ToolCall[]; busy: boolean; onDecide: (allow: boolean) => void }) {
  const { t } = useI18n();
  return (
    <div className="lf-assistant-approval rounded-xl border border-amber-500/40 bg-amber-500/10 p-2 space-y-1.5">
      <div className="text-amber-200 font-semibold">{t('assistant.approval')}</div>
      {calls.filter((c) => c.action).map((call) => (
        <div key={call.id} className="space-y-0.5">
          {/* what happens to the person's tabs is said in words, always in sight */}
          <div className="lf-approval-effect text-amber-100">{effect(call, t)}{typeof call.args.name === 'string' ? ` “${call.args.name}”` : typeof call.args.path === 'string' ? ` ${call.args.path}` : ''}</div>
          <details className="text-slate-400">
            <summary className="cursor-pointer font-mono">{call.name}</summary>
            <pre className="mt-1 max-h-32 overflow-auto rounded bg-slate-950 p-1.5 text-[10px] whitespace-pre-wrap break-all">{JSON.stringify(call.args, null, 2)}</pre>
          </details>
        </div>
      ))}
      <div className="flex gap-2">
        <button type="button" disabled={busy} onClick={() => onDecide(true)} className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50 cursor-pointer"><Check className="w-3 h-3" />{t('assistant.allow')}</button>
        <button type="button" disabled={busy} onClick={() => onDecide(false)} className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-slate-600 text-slate-200 disabled:opacity-50 cursor-pointer"><X className="w-3 h-3" />{t('assistant.decline')}</button>
      </div>
    </div>
  );
}

export function Messages({ messages, pending, draft, busy, error, onDecide }: {
  messages: AssistantMessage[]; pending: ToolCall[]; draft: string | null; busy: boolean; error: string | null; onDecide: (allow: boolean) => void;
}) {
  const { t } = useI18n();
  const end = useRef<HTMLDivElement | null>(null);
  const [zoomed, setZoomed] = useState<string | null>(null);
  useEffect(() => {
    // braces matter: newer browsers return a promise here, which React would take for a clean-up function
    end.current?.scrollIntoView({ block: 'end' });
  }, [messages.length, busy, pending.length, error]);
  const bubble = 'max-w-[92%] rounded-xl px-2.5 py-1.5';
  return (
    <div className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-2 select-text">
      {!messages.length && !draft && <div className="text-slate-500">{t('assistant.empty')}</div>}
      {messages.map((message, index) => {
        if (message.role === 'tool') {
          // what the model looked at is shown to the person too
          return message.images?.length ? (
            <div key={index} className="lf-assistant-pictures flex flex-wrap gap-1.5">
              {message.images.map((url, i) => (
                <button key={i} type="button" onClick={() => setZoomed(url)} className="cursor-zoom-in">
                  <img src={url} alt="" className="h-20 w-20 rounded-lg border border-slate-700 object-cover" />
                </button>
              ))}
            </div>
          ) : null;
        }
        return (
          <div key={index} className="space-y-1">
            {message.content && (
              <div className={`${bubble} ${message.role === 'user' ? 'ml-auto bg-indigo-600/35 text-white' : 'bg-slate-900 text-slate-200'}`}>
                <RichText text={message.content} />
              </div>
            )}
            {message.calls?.map((call) => (
              <div key={call.id} className="lf-assistant-step pl-1 text-[10px] font-mono text-slate-500">↳ {call.name}</div>
            ))}
          </div>
        );
      })}
      {draft && <div className={`${bubble} ml-auto bg-indigo-600/25 text-slate-200`}>{draft}</div>}
      {pending.some((c) => c.action) && <Approval calls={pending} busy={busy} onDecide={onDecide} />}
      {busy && <div className="flex items-center gap-1.5 text-slate-400"><Loader2 className="w-3 h-3 animate-spin" />{t('assistant.working')}</div>}
      {error && <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 text-rose-200 px-2.5 py-1.5">{error}</div>}
      <div ref={end} />
      {zoomed && createPortal(
        <button type="button" aria-label={t('assistant.close')} onClick={() => setZoomed(null)} className="lf-assistant-zoom fixed inset-0 z-[70] flex items-center justify-center bg-black/85 p-6 cursor-zoom-out">
          <img src={zoomed} alt="" className="max-h-full max-w-full object-contain rounded-xl" />
        </button>,
        document.body,
      )}
    </div>
  );
}
