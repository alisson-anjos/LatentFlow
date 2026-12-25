import { ExternalLink, HelpCircle } from 'lucide-react';
import { useI18n } from '../i18n';

/** Where each service hands out its key (or its program); checked on 2026-12-03. */
const LINKS: Record<string, string> = {
  openai: 'https://platform.openai.com/api-keys',
  anthropic: 'https://platform.claude.com/settings/keys',
  ollama: 'https://ollama.com/download',
  lmstudio: 'https://lmstudio.ai/download',
  huggingface: 'https://huggingface.co/settings/tokens',
  wandb: 'https://wandb.ai/authorize',
  runpod: 'https://console.runpod.io/user/credentials',
  vastai: 'https://cloud.vast.ai/manage-keys/',
  brave: 'https://api-dashboard.search.brave.com/',
  tavily: 'https://app.tavily.com/',
  google: 'https://programmablesearchengine.google.com/',
  searxng: 'https://docs.searxng.org/',
  keenable: 'https://docs.keenable.ai/api-keys',
};

/** A folded "how do I set this up?" with the steps and the official page. */
export function ProviderHelp({ provider }: { provider: string }) {
  const { t } = useI18n();
  const link = LINKS[provider];
  if (!link) return null;
  return (
    <details className="lf-provider-help text-[11px] text-slate-400">
      <summary className="inline-flex items-center gap-1 cursor-pointer text-indigo-300 hover:text-indigo-200">
        <HelpCircle className="w-3 h-3" />{t('help.how')}
      </summary>
      <div className="mt-1.5 rounded-lg border border-slate-800 bg-slate-950/70 p-2 space-y-1.5">
        <p className="leading-relaxed whitespace-pre-line">{t(`help.${provider}`)}</p>
        <a href={link} target="_blank" rel="noreferrer noopener" className="inline-flex items-center gap-1 text-indigo-300 underline break-all">
          {link.replace(/^https:\/\//, '')}<ExternalLink className="w-3 h-3 shrink-0" />
        </a>
      </div>
    </details>
  );
}
