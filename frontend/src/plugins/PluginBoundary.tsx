/**
 * Isolation primitives for plugin UI: an error boundary per slot, a DOM mount that never lets a
 * module callback throw into React, and the only iframe element used for module panels.
 */
import { AlertTriangle } from 'lucide-react';
import { Component, useEffect, useRef, useState, type CSSProperties, type ErrorInfo, type ReactNode } from 'react';
import { useI18n } from '../i18n';
import type { PluginCleanup } from './types';
import { errorMessage, sanitizePanelUrl } from './utils';

export type PluginErrorReporter = (moduleFolder: string, where: string, err: unknown) => void;

/** Small localized "plugin failed" notice naming the module. */
export function PluginFailedNotice({ moduleFolder, message }: { moduleFolder?: string; message?: string }) {
  const { t } = useI18n();
  return (
    <div className="lf-plugin-host-notice lf-plugin-host-notice-danger" role="alert" data-lf-plugin-failed="">
      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
      <div className="min-w-0">
        <div className="font-semibold">{t('plugins.failed', { module: moduleFolder || t('plugins.unknown_module') })}</div>
        {message && <div className="lf-plugin-host-mono break-all">{message.slice(0, 300)}</div>}
      </div>
    </div>
  );
}

interface BoundaryProps {
  moduleFolder?: string;
  where: string;
  report?: PluginErrorReporter;
  /** When this value changes, a failed boundary tries to render its children again. */
  resetKey?: unknown;
  children: ReactNode;
}

interface BoundaryState {
  error: string | null;
  key: unknown;
}

/** Error boundary wrapped around every plugin slot / mounted extension. */
export class PluginErrorBoundary extends Component<BoundaryProps, BoundaryState> {
  state: BoundaryState = { error: null, key: undefined };

  static getDerivedStateFromError(err: unknown): Partial<BoundaryState> {
    return { error: errorMessage(err) || 'error' };
  }

  static getDerivedStateFromProps(props: BoundaryProps, state: BoundaryState): Partial<BoundaryState> | null {
    if (props.resetKey !== state.key) return { key: props.resetKey, error: null };
    return null;
  }

  componentDidCatch(err: unknown, info: ErrorInfo) {
    try {
      this.props.report?.(this.props.moduleFolder ?? '', this.props.where, err);
    } catch {
      // reporting must never throw
    }
    console.error(`[custom_modules] ${this.props.moduleFolder || 'plugin'} failed in ${this.props.where}`, err, info);
  }

  render() {
    if (this.state.error !== null) {
      return <PluginFailedNotice moduleFolder={this.props.moduleFolder} message={this.state.error} />;
    }
    return this.props.children;
  }
}

/**
 * Mounts a module's imperative DOM renderer into a container. Throws from `mount` or from its
 * cleanup are caught, reported, and replaced with a notice; they never reach React.
 */
export function DomMount({
  mount,
  owner,
  where,
  report,
  className,
}: {
  mount: (container: HTMLElement) => PluginCleanup;
  owner: string;
  where: string;
  report: PluginErrorReporter;
  className?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState<string | null>(null);

  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    setFailed(null);
    node.innerHTML = '';
    let cleanup: PluginCleanup = undefined;
    try {
      cleanup = mount(node);
      const maybePromise = cleanup as unknown as Promise<unknown> | undefined;
      if (maybePromise && typeof maybePromise.then === 'function') {
        maybePromise.then(undefined, (err) => report(owner, where, err));
        cleanup = undefined;
      }
    } catch (err) {
      report(owner, where, err);
      setFailed(errorMessage(err));
    }
    return () => {
      if (typeof cleanup === 'function') {
        try {
          cleanup();
        } catch (err) {
          report(owner, `${where} cleanup`, err);
        }
      }
      node.innerHTML = '';
    };
  }, [mount, owner, where, report]);

  return (
    <>
      {failed !== null && <PluginFailedNotice moduleFolder={owner} message={failed} />}
      <div ref={ref} className={className} hidden={failed !== null} />
    </>
  );
}

/**
 * The only iframe used for module panels. Sandboxed without `allow-same-origin`, so a panel runs
 * in an opaque origin: it cannot read Studio storage/cookies or call the Studio API as the user.
 * URLs are re-checked here (defence in depth): unsafe URLs render nothing.
 */
export function PluginFrame({
  url,
  title,
  className,
  style,
}: {
  url: string | undefined;
  title: string;
  className?: string;
  style?: CSSProperties;
}) {
  const safe = sanitizePanelUrl(url);
  if (!safe) return null;
  return (
    <iframe
      src={safe}
      title={title}
      sandbox="allow-scripts allow-forms"
      referrerPolicy="no-referrer"
      loading="lazy"
      className={className}
      style={style}
    />
  );
}
