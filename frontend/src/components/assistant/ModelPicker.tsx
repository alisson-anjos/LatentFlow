import { RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useI18n } from '../../i18n';
import { assistantApi } from './api';
import type { ModelList } from './types';

const OTHER = '__other__';

/** The provider's own list of models; a name can still be typed when it cannot be listed. */
export function ModelPicker({ provider, value, onChange, className, offerDefault = true }: {
  provider: string; value: string; onChange: (model: string) => void; className: string;
  /** whether "the provider's default" is a choice; not where the default itself is being set */
  offerDefault?: boolean;
}) {
  const { t } = useI18n();
  const [list, setList] = useState<ModelList | null>(null);
  const [typing, setTyping] = useState(false);
  const [draft, setDraft] = useState(value);
  const load = useCallback(() => {
    setList(null);
    assistantApi.models(provider).then(setList).catch((e: Error) => setList({ models: [], default: '', error: e.message }));
  }, [provider]);
  useEffect(() => { load(); setTyping(false); }, [load]);
  useEffect(() => setDraft(value), [value]);

  const models = list?.models ?? [];
  const free = typing || (list !== null && !models.length);
  return (
    <div className="space-y-1">
      <div className="flex gap-1">
        {free ? (
          <input value={draft} placeholder={list?.default || t('assistant.model_default')} onChange={(e) => setDraft(e.target.value)} onBlur={() => draft !== value && onChange(draft)} className={className} />
        ) : (
          <select aria-label={t('assistant.model')} value={value} disabled={list === null} onChange={(e) => (e.target.value === OTHER ? setTyping(true) : onChange(e.target.value))} className={className}>
            {(offerDefault || !value || list === null) && <option value="">{list === null ? t('assistant.working') : `${t('assistant.model_default')}${list.default ? ` (${list.default})` : ''}`}</option>}
            {value && !models.includes(value) && <option value={value}>{value}</option>}
            {models.map((model) => <option key={model} value={model}>{model}</option>)}
            <option value={OTHER}>{t('assistant.model_other')}</option>
          </select>
        )}
        <button type="button" title={t('assistant.model_reload')} aria-label={t('assistant.model_reload')} onClick={() => { setTyping(false); load(); }} className="px-2 rounded-lg border border-slate-700 text-slate-300 hover:text-white cursor-pointer">
          <RefreshCw className="w-3 h-3" />
        </button>
      </div>
      {list?.error && <div className="text-amber-200/90">{list.error}</div>}
    </div>
  );
}
