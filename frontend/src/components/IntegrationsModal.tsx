import { CheckCircle2, Cloud, Cpu, Loader2, Plug, Save, Server, X, XCircle } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useI18n } from '../i18n';
import { ModelPicker } from './assistant/ModelPicker';
import { ProviderHelp } from './ProviderHelp';

interface IntegrationsModalProps {
  open: boolean;
  onClose: () => void;
  /** section to show when opened from an error message */
  initialTab?: string;
}

type TabKey = 'local_ai' | 'cloud_ai' | 'cloud_gpu' | 'tracking';

interface TestState {
  loading?: boolean;
  ok?: boolean;
  message?: string;
  models?: string[];
}

export function IntegrationsModal({ open, onClose, initialTab }: IntegrationsModalProps) {
  const { t } = useI18n();
  const [tab, setTab] = useState<TabKey>('local_ai');
  const [config, setConfig] = useState<Record<string, Record<string, unknown>>>({});
  const [tests, setTests] = useState<Record<string, TestState>>({});
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);

  useEffect(() => {
    if (open && initialTab) setTab(initialTab as TabKey);
  }, [open, initialTab]);

  useEffect(() => {
    if (!open) return;
    fetch('/api/integrations')
      .then((r) => r.json())
      .then((data) => setConfig(data))
      .catch(() => {});
  }, [open]);

  if (!open) return null;

  const setField = (provider: string, field: string, value: unknown) => {
    setConfig((prev) => ({
      ...prev,
      [provider]: { ...(prev[provider] || {}), [field]: value },
    }));
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      const res = await fetch('/api/integrations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      const updated = await res.json();
      setConfig(updated);
      setSavedNotice(true);
      setTimeout(() => setSavedNotice(false), 2000);
    } finally {
      setSaving(false);
    }
  };

  const handleTest = async (provider: string) => {
    setTests((prev) => ({ ...prev, [provider]: { loading: true } }));
    try {
      const res = await fetch('/api/integrations/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider, override: config[provider] }),
      });
      const data = await res.json();
      setTests((prev) => ({
        ...prev,
        [provider]: { loading: false, ok: data.ok, message: data.message, models: data.models },
      }));
    } catch {
      setTests((prev) => ({
        ...prev,
        [provider]: { loading: false, ok: false, message: 'Network error testing connection.' },
      }));
    }
  };

  const renderTestStatus = (provider: string) => {
    const t = tests[provider];
    if (!t) return null;
    if (t.loading) {
      return (
        <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
          Testing connection...
        </div>
      );
    }
    return (
      <div className="space-y-1.5">
        <div className={`flex items-center gap-1.5 text-[11px] ${t.ok ? 'text-emerald-300' : 'text-rose-300'}`}>
          {t.ok ? <CheckCircle2 className="w-3.5 h-3.5 shrink-0" /> : <XCircle className="w-3.5 h-3.5 shrink-0" />}
          <span>{t.message}</span>
        </div>
        {t.models && t.models.length > 0 && (
          <div className="flex flex-wrap gap-1">
            {t.models.slice(0, 8).map((m) => (
              <button
                key={m}
                onClick={() => setField(provider, 'default_model', m)}
                className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-950 border border-slate-700 text-indigo-300 hover:border-indigo-400 cursor-pointer"
                title="Click to set as default model"
              >
                {m}
              </button>
            ))}
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-6">
      <div className="w-full max-w-3xl max-h-[85vh] rounded-2xl bg-[#0e131f] border border-slate-700/70 shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-pink-500/20 border border-pink-500/30 flex items-center justify-center text-pink-400">
              <Plug className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-white">{t('integrations.title')}</h2>
              <p className="text-xs text-slate-400">
                {t('integrations.subtitle')}
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Tabs */}
        <div className="px-6 pt-3 border-b border-slate-800/80 flex gap-2 overflow-x-auto">
          {[
            { id: 'local_ai' as const, label: t('integrations.tab.local_ai'), icon: Server },
            { id: 'cloud_ai' as const, label: t('integrations.tab.cloud_ai'), icon: Cloud },
            { id: 'cloud_gpu' as const, label: t('integrations.tab.cloud_gpu'), icon: Cpu },
            { id: 'tracking' as const, label: t('integrations.tab.tracking'), icon: Plug },
          ].map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium border-b-2 transition-colors cursor-pointer whitespace-nowrap ${
                  active
                    ? 'border-indigo-400 text-white'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-6 space-y-4">
          {tab === 'local_ai' && (
            <>
              {/* Ollama */}
              <div className="p-4 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-sm font-semibold text-white">Ollama (Local VLM / LLM)</div>
                    <div className="text-[11px] text-slate-400">Auto-discovers local models like qwen3.5:9b, llava, llama3.2-vision</div>
                  </div>
                  <button
                    onClick={() => handleTest('ollama')}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-indigo-300 border border-slate-700 cursor-pointer"
                  >
                    Test &amp; Discover
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">Base URL</label>
                    <input
                      type="text"
                      value={String(config.ollama?.base_url ?? 'http://127.0.0.1:11434')}
                      onChange={(e) => setField('ollama', 'base_url', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">Default Model</label>
                    <ModelPicker
                      provider="ollama"
                      offerDefault={false}
                      value={String(config.ollama?.default_model ?? '')}
                      onChange={(model) => setField('ollama', 'default_model', model)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                </div>
                <ProviderHelp provider="ollama" />
                {renderTestStatus('ollama')}
              </div>

              {/* LM Studio */}
              <div className="p-4 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-sm font-semibold text-white">LM Studio (Local OpenAI-Compatible)</div>
                    <div className="text-[11px] text-slate-400">Connects to LM Studio Local Server on port 1234</div>
                  </div>
                  <button
                    onClick={() => handleTest('lmstudio')}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-indigo-300 border border-slate-700 cursor-pointer"
                  >
                    Test &amp; Discover
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">Server Endpoint</label>
                    <input
                      type="text"
                      value={String(config.lmstudio?.base_url ?? 'http://127.0.0.1:1234/v1')}
                      onChange={(e) => setField('lmstudio', 'base_url', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">Default Model</label>
                    <ModelPicker
                      provider="lmstudio"
                      offerDefault={false}
                      value={String(config.lmstudio?.default_model ?? '')}
                      onChange={(model) => setField('lmstudio', 'default_model', model)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                </div>
                <ProviderHelp provider="lmstudio" />
                {renderTestStatus('lmstudio')}
              </div>
            </>
          )}

          {tab === 'cloud_ai' && (
            <>
              {/* OpenAI */}
              <div className="p-4 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-sm font-semibold text-white">OpenAI (GPT-4o / GPT-4.1 Vision)</div>
                    <div className="text-[11px] text-slate-400">Dataset scoring, auto-captioning &amp; RL Reward Judge</div>
                  </div>
                  <button
                    onClick={() => handleTest('openai')}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-indigo-300 border border-slate-700 cursor-pointer"
                  >
                    Test API Key
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">
                      API Key {Boolean(config.openai?.has_api_key) && `(saved: ${String(config.openai?.api_key_masked)})`}
                    </label>
                    <input
                      type="password"
                      placeholder="sk-..."
                      value={String(config.openai?.api_key ?? '')}
                      onChange={(e) => setField('openai', 'api_key', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">Default Model</label>
                    <ModelPicker
                      provider="openai"
                      offerDefault={false}
                      value={String(config.openai?.default_model ?? '')}
                      onChange={(model) => setField('openai', 'default_model', model)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                </div>
                <ProviderHelp provider="openai" />
                {renderTestStatus('openai')}
              </div>

              {/* Anthropic Claude */}
              <div className="p-4 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-sm font-semibold text-white">Anthropic Claude (Sonnet / Opus Vision)</div>
                    <div className="text-[11px] text-slate-400">High-precision aesthetic &amp; prompt-faithfulness RL judge</div>
                  </div>
                  <button
                    onClick={() => handleTest('anthropic')}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-indigo-300 border border-slate-700 cursor-pointer"
                  >
                    Test API Key
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">
                      API Key {Boolean(config.anthropic?.has_api_key) && `(saved: ${String(config.anthropic?.api_key_masked)})`}
                    </label>
                    <input
                      type="password"
                      placeholder="sk-ant-..."
                      value={String(config.anthropic?.api_key ?? '')}
                      onChange={(e) => setField('anthropic', 'api_key', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">Default Model</label>
                    <ModelPicker
                      provider="anthropic"
                      offerDefault={false}
                      value={String(config.anthropic?.default_model ?? '')}
                      onChange={(model) => setField('anthropic', 'default_model', model)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                </div>
                <ProviderHelp provider="anthropic" />
                {renderTestStatus('anthropic')}
              </div>
            </>
          )}

          {tab === 'cloud_gpu' && (
            <>
              {/* RunPod */}
              <div className="p-4 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="flex items-center gap-2">
                      <div className="text-sm font-semibold text-white">RunPod Cloud GPUs</div>
                      <a
                        href="https://get.runpod.io/z4bz8o1va7a7"
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-[10.5px] px-2 py-0.5 rounded-full bg-violet-500/20 hover:bg-violet-500/35 border border-violet-400/35 text-violet-200 transition-colors whitespace-nowrap"
                      >
                        {t('integrations.get_runpod')}
                      </a>
                    </div>
                    <div className="text-[11px] text-slate-400">Launch multi-GPU H100/B200/RTX 5090 pods directly with LatentFlow</div>
                  </div>
                  <button
                    onClick={() => handleTest('runpod')}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-indigo-300 border border-slate-700 cursor-pointer"
                  >
                    Verify RunPod
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">
                      RunPod API Key {Boolean(config.runpod?.has_api_key) && `(saved: ${String(config.runpod?.api_key_masked)})`}
                    </label>
                    <input
                      type="password"
                      placeholder="rpa_..."
                      value={String(config.runpod?.api_key ?? '')}
                      onChange={(e) => setField('runpod', 'api_key', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">Preferred GPU</label>
                    <input
                      type="text"
                      value={String(config.runpod?.default_gpu ?? 'NVIDIA GeForce RTX 5090')}
                      onChange={(e) => setField('runpod', 'default_gpu', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                </div>
                <ProviderHelp provider="runpod" />
                {renderTestStatus('runpod')}
              </div>

              {/* Vast.ai */}
              <div className="p-4 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-sm font-semibold text-white">Vast.ai GPU Marketplace</div>
                    <div className="text-[11px] text-slate-400">Spot multi-GPU nodes with 1-command pod bootstrap (`scripts/start_pod.sh`)</div>
                  </div>
                  <button
                    onClick={() => handleTest('vastai')}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-indigo-300 border border-slate-700 cursor-pointer"
                  >
                    Verify Vast.ai
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">
                      Vast.ai API Key {Boolean(config.vastai?.has_api_key) && `(saved: ${String(config.vastai?.api_key_masked)})`}
                    </label>
                    <input
                      type="password"
                      placeholder="vast_..."
                      value={String(config.vastai?.api_key ?? '')}
                      onChange={(e) => setField('vastai', 'api_key', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">Preferred GPU</label>
                    <input
                      type="text"
                      value={String(config.vastai?.default_gpu ?? 'RTX_5090')}
                      onChange={(e) => setField('vastai', 'default_gpu', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                </div>
                <ProviderHelp provider="vastai" />
                {renderTestStatus('vastai')}
              </div>
            </>
          )}

          {tab === 'tracking' && (
            <>
              {/* Hugging Face Hub Token */}
              <div className="p-4 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="text-sm font-semibold text-white">Hugging Face Hub Token</div>
                    <div className="text-[11px] text-slate-400">
                      Auto-download gated/private models (MiniMax-H3, Flux, Qwen-Image-2.1, LTX-2.5) &amp; datasets
                    </div>
                  </div>
                  <button
                    onClick={() => handleTest('huggingface')}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-amber-300 border border-slate-700 cursor-pointer"
                  >
                    Verify HF Token
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">
                      HF Token {Boolean(config.huggingface?.has_api_key) && `(saved: ${String(config.huggingface?.api_key_masked)})`}
                    </label>
                    <input
                      type="password"
                      placeholder="hf_..."
                      value={String(config.huggingface?.api_key ?? '')}
                      onChange={(e) => setField('huggingface', 'api_key', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] uppercase text-slate-400 font-medium">Models Directory</label>
                    <input
                      type="text"
                      placeholder="./models"
                      value={String(config.huggingface?.models_dir ?? './models')}
                      onChange={(e) => setField('huggingface', 'models_dir', e.target.value)}
                      className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                    />
                  </div>
                </div>
                <ProviderHelp provider="huggingface" />
                {renderTestStatus('huggingface')}
              </div>

              {/* Weights & Biases */}
              <div className="p-4 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <div className="text-sm font-semibold text-white">Weights &amp; Biases (W&amp;B)</div>
                  <div className="text-[11px] text-slate-400">
                    Stream live Loss, Grad Norm, PSNR, Rewards &amp; Sample Images to your W&amp;B dashboard
                  </div>
                </div>
                <button
                  onClick={() => handleTest('wandb')}
                  className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-indigo-300 border border-slate-700 cursor-pointer"
                >
                  Verify W&amp;B Key
                </button>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="text-[10px] uppercase text-slate-400 font-medium">
                    W&amp;B API Key {Boolean(config.wandb?.has_api_key) && `(saved: ${String(config.wandb?.api_key_masked)})`}
                  </label>
                  <input
                    type="password"
                    placeholder="wandb_v1_..."
                    value={String(config.wandb?.api_key ?? '')}
                    onChange={(e) => setField('wandb', 'api_key', e.target.value)}
                    className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                  />
                </div>
                <div>
                  <label className="text-[10px] uppercase text-slate-400 font-medium">Default Project</label>
                  <input
                    type="text"
                    value={String(config.wandb?.default_project ?? 'latentflow-training')}
                    onChange={(e) => setField('wandb', 'default_project', e.target.value)}
                    className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200 font-mono"
                  />
                </div>
              </div>
              <ProviderHelp provider="wandb" />
                {renderTestStatus('wandb')}
              <div className="text-[11px] text-slate-400 pt-2 border-t border-slate-800/70">
                <strong className="text-slate-200">TensorBoard:</strong> Select{' '}
                <code className="text-teal-300">tensorboard</code> or{' '}
                <code className="text-teal-300">wandb_and_tensorboard</code> inside the{' '}
                <em>Metrics &amp; Tracking</em> node to log locally.
              </div>
            </div>
            </>
          )}
        </div>

        {/* Footer */}
        <div className="px-6 py-3.5 border-t border-slate-800 flex items-center justify-between bg-slate-950/60">
          <div className="text-xs text-emerald-400">
            {savedNotice ? 'Settings saved to ~/.latentflow/integrations.json' : ''}
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={onClose}
              className="px-3.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-xs text-slate-300 border border-slate-700 cursor-pointer"
            >
              Close
            </button>
            <button
              onClick={handleSave}
              disabled={saving}
              className="flex items-center gap-1.5 px-4 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white cursor-pointer disabled:opacity-50"
            >
              <Save className="w-3.5 h-3.5" />
              <span>{saving ? 'Saving...' : 'Save Settings'}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
