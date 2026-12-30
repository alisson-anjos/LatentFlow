import { Check, Download, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useI18n } from '../i18n';

interface ExtraPackage {
  id: string;
  title: string;
  purpose: string;
  installed: boolean;
  state: 'idle' | 'running' | 'failed';
  log: string;
}

function usePackages() {
  const [packages, setPackages] = useState<ExtraPackage[]>([]);
  const load = useCallback((path = '', init?: RequestInit) => {
    fetch(`/api/extra-packages${path}`, init)
      .then((r) => (r.ok ? r.json() : null))
      .then((list) => { if (Array.isArray(list)) setPackages(list as ExtraPackage[]); })
      .catch(() => {});
  }, []);
  useEffect(() => load(), [load]);
  const running = packages.some((p) => p.state === 'running');
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => load(), 2000);
    return () => window.clearInterval(timer);
  }, [running, load]);
  return { packages, install: (id: string) => load(`/${id}/install`, { method: 'POST' }) };
}

function InstallButton({ item, install }: { item: ExtraPackage; install: (id: string) => void }) {
  const { t } = useI18n();
  if (item.installed) {
    return <span className="inline-flex items-center gap-1 text-emerald-300 text-[11px]"><Check className="w-3 h-3" />{t('packages.installed')}</span>;
  }
  const running = item.state === 'running';
  return (
    <button
      type="button"
      disabled={running}
      onClick={(e) => { e.stopPropagation(); install(item.id); }}
      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/35 border border-amber-400/50 text-amber-100 text-[11px] cursor-pointer disabled:cursor-wait"
    >
      {running ? <RefreshCw className="w-3 h-3 animate-spin" /> : <Download className="w-3 h-3" />}
      {t(running ? 'packages.installing' : 'packages.install').replace('{name}', item.title)}
    </button>
  );
}

/** The button next to a message that says a package is missing. */
export function PackageFix({ id }: { id: string }) {
  const { packages, install } = usePackages();
  const item = packages.find((p) => p.id === id);
  if (!item) return null;
  return (
    <span className="inline-flex flex-wrap items-center gap-1.5 ml-2 align-middle">
      <InstallButton item={item} install={install} />
      {item.state === 'failed' && <span className="text-rose-300 break-all">{item.log.slice(-300)}</span>}
    </span>
  );
}

/** Settings: every extra package with its state. */
export function ExtraPackagesSection() {
  const { t, tParamTooltip } = useI18n();
  const { packages, install } = usePackages();
  return (
    <section className="space-y-2.5 mt-6">
      <h3 className="text-xs font-semibold text-white">{t('packages.title')}</h3>
      <p className="text-[11px] text-slate-400">{t('packages.hint')}</p>
      {packages.map((item) => (
        <div key={item.id} className="flex items-center justify-between gap-3 px-3 py-2 rounded-xl border border-slate-700">
          <div className="min-w-0">
            <div className="text-xs text-slate-100">{item.title}</div>
            <div className="text-[11px] text-slate-400">{tParamTooltip(item.purpose)}</div>
            {item.state === 'failed' && <div className="text-[11px] text-rose-300 break-all">{item.log.slice(-300)}</div>}
          </div>
          <InstallButton item={item} install={install} />
        </div>
      ))}
    </section>
  );
}
