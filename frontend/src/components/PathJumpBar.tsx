import { useEffect, useState } from 'react';
import { CornerDownLeft, FolderSearch } from 'lucide-react';
import { useI18n } from '../i18n';

interface PathJumpBarProps {
  /** the folder shown now, written as the browser returns it */
  current: string;
  /** why the last path typed could not be opened (from the server) */
  notice?: string;
  onGo: (path: string) => void;
}

/** A field to type or paste any folder path (a dataset outside the workspace) and open it in the browser. */
export function PathJumpBar({ current, notice, onGo }: PathJumpBarProps) {
  const { t } = useI18n();
  const [value, setValue] = useState(current);
  useEffect(() => setValue(current), [current]);

  const go = () => {
    const text = value.trim().replace(/^["']|["']$/g, '');
    if (text) onGo(text);
  };

  return (
    <div className="space-y-1">
      <form
        className="flex items-center gap-1.5"
        onSubmit={(e) => {
          e.preventDefault();
          go();
        }}
      >
        <div className="relative flex-1 min-w-0">
          <FolderSearch className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={value}
            onChange={(e) => setValue(e.target.value)}
            placeholder={t('fs.path_placeholder')}
            title={t('fs.path_hint')}
            aria-label={t('fs.path_label')}
            spellCheck={false}
            className="w-full pl-8 pr-2 py-1.5 rounded-lg bg-slate-950 border border-slate-800 focus:border-indigo-400 outline-none text-[11px] font-mono text-slate-200 placeholder:text-slate-600"
          />
        </div>
        <button
          type="submit"
          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-[11px] text-slate-300 cursor-pointer"
        >
          <CornerDownLeft className="w-3 h-3" />
          <span>{t('fs.path_go')}</span>
        </button>
      </form>
      {notice && <p className="text-[10.5px] text-amber-300">{notice}</p>}
    </div>
  );
}
