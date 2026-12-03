import { useEffect, useState, type ReactNode } from 'react';
import { useI18n } from '../i18n';

interface FamilyFilterProps {
  options: string[];
  groups: Record<string, string>;
  value: string;
  /** Family of the backbone in the current graph, selected by default when it has options here. */
  preferred?: string;
  children: (visible: string[]) => ReactNode;
}

const ALL = 'All';

/** Chips that narrow a long preset list to one model family. */
export default function FamilyFilter({ options, groups, preferred, children }: FamilyFilterProps) {
  const { t } = useI18n();
  const families = [...new Set(options.map((o) => groups[o]).filter(Boolean))];
  const suggested = preferred && families.includes(preferred) ? preferred : ALL;
  const [family, setFamily] = useState(suggested);
  useEffect(() => setFamily(suggested), [suggested]);
  // only the chosen family is listed; the current value stays shown on the closed select even when it is another one
  const visible = family === ALL ? options : options.filter((o) => groups[o] === family);
  return (
    <div className="space-y-1.5">
      {families.length > 1 && (
        <div className="flex flex-wrap gap-1">
          {[ALL, ...families].map((name) => (
            <button
              key={name}
              type="button"
              onClick={() => setFamily(name)}
              className={`px-2 py-0.5 rounded-md text-[10px] border cursor-pointer ${
                family === name
                  ? 'bg-indigo-500/25 border-indigo-400/70 text-indigo-100'
                  : 'bg-slate-900/70 border-slate-700/70 text-slate-400 hover:text-slate-200'
              }`}
            >
              {name === ALL ? t('tpl.family_all') : name}
              {name === preferred ? ' •' : ''}
            </button>
          ))}
        </div>
      )}
      {children(visible)}
    </div>
  );
}
