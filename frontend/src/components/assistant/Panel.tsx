import { Eraser, Send, Settings2, X } from 'lucide-react';
import { useState, type CSSProperties } from 'react';
import { useI18n } from '../../i18n';
import { Messages } from './Messages';
import { SettingsForm } from './SettingsForm';
import type { AssistantSettings } from './types';
import { useConversation } from './useConversation';

export function Panel({ settings, save, tabId, tabName, style, onClose }: {
  settings: AssistantSettings; save: Parameters<typeof SettingsForm>[0]['save']; tabId: string; tabName: string; style: CSSProperties; onClose: () => void;
}) {
  const { t, locale } = useI18n();
  const perTab = settings.history_scope === 'tab';
  const thread = perTab ? `tab:${tabId}` : 'global';
  const talk = useConversation(thread, { tab_id: tabId, tab_name: tabName, locale });
  const [text, setText] = useState('');
  const [configuring, setConfiguring] = useState(false);
  const submit = () => {
    if (!text.trim() || talk.busy) return;
    talk.send(text.trim());
    setText('');
  };
  const icon = 'p-1 rounded text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer';
  return (
    <div style={style} className="lf-assistant-panel fixed z-[55] flex flex-col rounded-2xl bg-[#0e131f] border border-slate-700 shadow-2xl text-xs overflow-hidden">
      <div className="flex items-center gap-2 px-3 py-2 border-b border-slate-800">
        <span className="font-semibold text-white">{t('assistant.title')}</span>
        <span className="min-w-0 truncate text-[10px] text-slate-500" title={perTab ? tabName : undefined}>{perTab ? tabName : t('assistant.history_global')}</span>
        <span className="ml-auto flex items-center">
          <button type="button" title={t('assistant.forget')} aria-label={t('assistant.forget')} onClick={talk.forget} className={icon}><Eraser className="w-3.5 h-3.5" /></button>
          <button type="button" title={t('assistant.settings')} aria-label={t('assistant.settings')} onClick={() => setConfiguring((v) => !v)} className={icon}><Settings2 className="w-3.5 h-3.5" /></button>
          <button type="button" title={t('assistant.close')} aria-label={t('assistant.close')} onClick={onClose} className={icon}><X className="w-3.5 h-3.5" /></button>
        </span>
      </div>
      {configuring ? (
        <div className="flex-1 min-h-0 overflow-y-auto p-3"><SettingsForm settings={settings} save={save} /></div>
      ) : (
        <>
          <Messages messages={talk.state.messages} pending={talk.state.pending} draft={talk.draft} busy={talk.busy} error={talk.error} onDecide={talk.decide} />
          {settings.approval === 'all' && <div className="px-3 py-1 border-t border-amber-500/30 bg-amber-500/10 text-[10px] text-amber-200">{t('assistant.approval_all_badge')}</div>}
          <div className="flex items-end gap-1.5 p-2 border-t border-slate-800">
            <textarea
              value={text}
              rows={Math.min(5, Math.max(1, text.split('\n').length))}
              placeholder={t('assistant.placeholder')}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); } }}
              className="flex-1 resize-none rounded-lg bg-slate-950 border border-slate-700 px-2 py-1.5 text-slate-100 outline-none focus:border-indigo-400"
            />
            <button type="button" aria-label={t('assistant.send')} title={t('assistant.send')} disabled={!text.trim() || talk.busy} onClick={submit} className="p-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white disabled:opacity-40 cursor-pointer"><Send className="w-3.5 h-3.5" /></button>
          </div>
        </>
      )}
    </div>
  );
}
