import { useState } from 'react';
import { useI18n } from '../../i18n';
import { ProviderHelp } from '../ProviderHelp';
import { McpServersPanel } from './McpServersPanel';
import { ModelPicker } from './ModelPicker';
import type { AssistantSettings } from './types';
import { OPEN_INTEGRATIONS } from '../../lib/errorActions';

type Save = (updates: Partial<AssistantSettings> & { search_key?: string }) => Promise<unknown>;

const PROVIDERS: Array<[AssistantSettings['provider'], string]> = [
  ['ollama', 'Ollama'], ['lmstudio', 'LM Studio'], ['openai', 'OpenAI'], ['anthropic', 'Claude (Anthropic)'], ['local_transformers', 'Qwen3.5 / Qwen4 (Transformers)'], ['local', 'Qwen3-VL (PyTorch)'],
];
const ENGINES: AssistantSettings['search_engine'][] = ['none', 'searxng', 'brave', 'tavily', 'google', 'keenable'];
const FIELD = 'w-full rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 text-slate-200 outline-none focus:border-indigo-400';

export function SettingsForm({ settings, save }: { settings: AssistantSettings; save: Save }) {
  const { t } = useI18n();
  const [error, setError] = useState<string | null>(null);
  const put = (updates: Parameters<Save>[0]) => { setError(null); save(updates).catch((e: Error) => setError(e.message)); };
  const check = (key: 'enabled' | 'research' | 'vision' | 'hf_mcp' | 'thinking', label: string, help?: string) => (
    <label className="flex items-start gap-2 cursor-pointer">
      <input type="checkbox" checked={Boolean(settings[key])} onChange={(e) => put({ [key]: e.target.checked })} className="mt-0.5 accent-indigo-500" />
      <span><span className="text-slate-200">{label}</span>{help && <span className="block text-slate-500">{help}</span>}</span>
    </label>
  );
  return (
    <div className="lf-assistant-settings space-y-2 text-[11px]">
      {check('enabled', t('assistant.enabled'))}
      <label className="block space-y-1"><span className="text-slate-400">{t('assistant.provider')}</span>
        <select value={settings.provider} onChange={(e) => put({ provider: e.target.value as AssistantSettings['provider'], model: '' })} className={FIELD}>
          {PROVIDERS.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
        </select>
      </label>
      <div className="block space-y-1"><span className="text-slate-400">{t('assistant.model')}</span>
        <ModelPicker provider={settings.provider} value={settings.model} onChange={(model) => put({ model })} className={FIELD} />
      </div>
      <div className="text-slate-500">{t('assistant.keys_hint')}</div>
      {!['local', 'local_transformers'].includes(settings.provider) && (
        <button type="button" className="lf-assistant-open-integrations text-indigo-300 underline hover:text-indigo-200"
          onClick={() => window.dispatchEvent(new CustomEvent(OPEN_INTEGRATIONS, {
            detail: { tab: ['openai', 'anthropic'].includes(settings.provider) ? 'cloud_ai' : 'local_ai' },
          }))}>
          {t('assistant.open_integrations')}
        </button>
      )}
      <ProviderHelp provider={settings.provider} />
      <div className="grid grid-cols-2 gap-2">
        <label className="block space-y-1"><span className="text-slate-400">{t('assistant.context_tokens')}</span>
          <select value={String(settings.context_tokens ?? 0)} onChange={(e) => put({ context_tokens: Number(e.target.value) })} className={FIELD}>
            {[0, 4096, 8192, 16384, 32768, 65536, 131072].map((n) => (
              <option key={n} value={n}>{n ? `${n / 1024}K` : t('assistant.context_auto')}</option>
            ))}
          </select>
        </label>
        <label className="block space-y-1"><span className="text-slate-400">{t('assistant.reply_tokens')}</span>
          <select value={String(settings.reply_tokens ?? 2048)} onChange={(e) => put({ reply_tokens: Number(e.target.value) })} className={FIELD}>
            {[512, 1024, 2048, 4096, 8192].map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
      </div>
      {['ollama', 'lmstudio'].includes(settings.provider) && <p className="text-slate-500">{t('assistant.context_server_note')}</p>}
      <label className="block space-y-1"><span className="text-slate-400">{t('assistant.history')}</span>
        <select value={settings.history_scope} onChange={(e) => put({ history_scope: e.target.value as 'tab' | 'global' })} className={FIELD}>
          <option value="tab">{t('assistant.history_tab')}</option>
          <option value="global">{t('assistant.history_global')}</option>
        </select>
      </label>
      <label className="block space-y-1"><span className="text-slate-400">{t('assistant.approval_mode')}</span>
        <select value={settings.approval ?? 'ask'} onChange={(e) => put({ approval: e.target.value as AssistantSettings['approval'] })} className={`lf-approval-mode ${FIELD}`}>
          <option value="ask">{t('assistant.approval_ask')}</option>
          <option value="canvas">{t('assistant.approval_canvas')}</option>
          <option value="all">{t('assistant.approval_all')}</option>
        </select>
        {settings.approval === 'all' && <span className="block text-amber-200">{t('assistant.approval_all_warning')}</span>}
      </label>
      {settings.provider === 'local_transformers' && check('thinking', t('assistant.thinking'), t('assistant.thinking_help'))}
      {['local', 'local_transformers'].includes(settings.provider) && (
        <label className="block space-y-1">
          <span className="text-slate-400">{t('assistant.dynamic_vram')}</span>
          <select
            value={settings.dynamic_vram ?? 'auto'}
            onChange={(e) => put({ dynamic_vram: e.target.value as AssistantSettings['dynamic_vram'] })}
            className={FIELD}
          >
            <option value="auto">{t('assistant.dynamic_vram_auto')}</option>
            <option value="full">{t('assistant.dynamic_vram_full')}</option>
            <option value="off">{t('assistant.dynamic_vram_off')}</option>
          </select>
          <span className="block text-slate-500">{t('assistant.dynamic_vram_help')}</span>
        </label>
      )}
      {check('vision', t('assistant.vision'), t('assistant.vision_help'))}
      <McpServersPanel onHfMcpChange={(enabled) => put({ hf_mcp: enabled })} />
      {check('research', t('assistant.research'), t('assistant.research_help'))}
      {settings.research && (
        <div className="space-y-2 pl-5">
          <label className="block space-y-1"><span className="text-slate-400">{t('assistant.search_engine')}</span>
            <select value={settings.search_engine} onChange={(e) => put({ search_engine: e.target.value as AssistantSettings['search_engine'] })} className={FIELD}>
              {ENGINES.map((id) => <option key={id} value={id}>{id}</option>)}
            </select>
          </label>
          <ProviderHelp provider={settings.search_engine} />
          {settings.search_engine === 'searxng' && <input defaultValue={settings.search_url} placeholder="http://127.0.0.1:8888" onBlur={(e) => put({ search_url: e.target.value })} className={FIELD} />}
          {['brave', 'tavily', 'google', 'keenable'].includes(settings.search_engine) && <input type="password" placeholder={settings.has_search_key ? '••••••' : 'API key'} onBlur={(e) => e.target.value && put({ search_key: e.target.value })} className={FIELD} />}
          {settings.search_engine === 'google' && <input defaultValue={settings.search_cx} placeholder="Search engine ID (cx)" onBlur={(e) => put({ search_cx: e.target.value })} className={FIELD} />}
        </div>
      )}
      {error && <div className="text-rose-300">{error}</div>}
    </div>
  );
}
