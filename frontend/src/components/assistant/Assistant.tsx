import { Sparkles } from 'lucide-react';
import { useCallback, useState } from 'react';
import { useI18n } from '../../i18n';
import './assistant.css';
import { Panel } from './Panel';
import { useAssistantSettings } from './useAssistantSettings';
import { SIZE, useDraggable } from './useDraggable';

const WIDTH = 384;

/** The assistant: a small orb the person can drag anywhere; it opens into a chat beside itself. */
export function Assistant({ tabId, tabName, docked = false }: { tabId: string; tabName: string; docked?: boolean }) {
  const { t } = useI18n();
  const { settings, save } = useAssistantSettings();
  const [open, setOpen] = useState(false);
  const toggle = useCallback(() => setOpen((v) => !v), []);
  const { position, handlers } = useDraggable(toggle);
  if (!settings?.enabled) return null;
  if (docked) {
    // Phone layout: a button in the top bar, and the chat fills the screen below it.
    const panel = { left: 8, top: 56, width: window.innerWidth - 16, height: window.innerHeight - 64 };
    return (
      <>
        {open && <Panel settings={settings} save={save} tabId={tabId} tabName={tabName} style={panel} onClose={() => setOpen(false)} />}
        <button
          type="button"
          aria-label={t('assistant.title')}
          aria-expanded={open}
          title={t('assistant.orb')}
          onClick={toggle}
          className="lf-orb relative shrink-0 h-8 w-8 rounded-full p-[2px]"
        >
          <span className="lf-orb-swirl absolute inset-0 rounded-full" />
          <span className="relative flex w-full h-full items-center justify-center rounded-full bg-[#0e131f]/85 text-indigo-200 pointer-events-none">
            <Sparkles className="w-3.5 h-3.5" />
          </span>
        </button>
      </>
    );
  }

  const width = Math.min(WIDTH, window.innerWidth - 16);
  const height = Math.min(520, window.innerHeight - 80);
  const left = position.x > window.innerWidth / 2 ? position.x - width - 8 : position.x + SIZE + 8;
  const style = {
    width, height,
    left: Math.max(8, Math.min(window.innerWidth - width - 8, left)),
    top: Math.max(60, Math.min(window.innerHeight - height - 8, position.y + SIZE - height)),
  };
  return (
    <>
      {open && <Panel settings={settings} save={save} tabId={tabId} tabName={tabName} style={style} onClose={() => setOpen(false)} />}
      <button
        type="button"
        aria-label={t('assistant.title')}
        aria-expanded={open}
        title={t('assistant.orb')}
        {...handlers}
        onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), toggle())}
        style={{ left: position.x, top: position.y, width: SIZE, height: SIZE }}
        className="lf-orb fixed z-[56] rounded-full p-[2px] shadow-lg shadow-indigo-900/50 cursor-grab touch-none"
      >
        <span className="lf-orb-swirl absolute inset-0 rounded-full" />
        <span className="relative flex w-full h-full items-center justify-center rounded-full bg-[#0e131f]/85 text-indigo-200 pointer-events-none">
          <Sparkles className="w-4 h-4" />
        </span>
      </button>
    </>
  );
}
