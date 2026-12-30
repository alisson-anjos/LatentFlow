import { ExternalLink, KeyRound } from 'lucide-react';
import { useI18n } from '../i18n';
import { openTokenSettings, packageProblem, tokenProblem } from '../lib/errorActions';
import { PackageFix } from './ExtraPackages';

/** Buttons that take the user to the fix of an error message; nothing for other messages. */
export function ErrorFix({ message }: { message: string }) {
  const { t } = useI18n();
  const missing = packageProblem(message);
  if (missing) return <PackageFix id={missing} />;
  const problem = tokenProblem(message);
  if (!problem) return null;
  return (
    <span className="lf-error-fix inline-flex items-center gap-1.5 ml-2 align-middle">
      <button
        type="button"
        onClick={(e) => { e.stopPropagation(); openTokenSettings(); }}
        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-amber-500/20 hover:bg-amber-500/35 border border-amber-400/50 text-amber-100 text-[10px] cursor-pointer"
      >
        <KeyRound className="w-3 h-3" />{t('error_fix.set_hf_token')}
      </button>
      {problem.licenseUrl && (
        <a
          href={problem.licenseUrl}
          target="_blank"
          rel="noreferrer"
          onClick={(e) => e.stopPropagation()}
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg border border-slate-600 text-slate-200 hover:border-indigo-400 text-[10px]"
        >
          <ExternalLink className="w-3 h-3" />{t('error_fix.accept_license')}
        </a>
      )}
    </span>
  );
}
