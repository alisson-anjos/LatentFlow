import { useI18n } from '../i18n';
import type { WorkflowTemplateDef } from '../types/graph';

/** Says on the template card whether it can run today, and what is missing if not. */
export default function AvailabilityBadge({ availability }: { availability?: WorkflowTemplateDef['availability'] }) {
  const { t } = useI18n();
  if (!availability) return null;
  const { runnable, missing, needs } = availability;
  const label = !runnable ? t('avail.not_runnable') : needs.length ? t('avail.needs_setup') : t('avail.ready');
  const tone = !runnable
    ? 'bg-rose-500/15 text-rose-200 border-rose-500/40'
    : needs.length
      ? 'bg-amber-500/15 text-amber-200 border-amber-500/40'
      : 'bg-emerald-500/15 text-emerald-200 border-emerald-500/40';
  const detail = !runnable ? missing.join('\n') : needs.length ? `${t('avail.needs_setup')}: ${needs.join(', ')}` : t('avail.ready_tip');
  return (
    <span title={detail} className={`h-5 inline-flex items-center px-2 rounded-md border text-[10px] font-semibold whitespace-nowrap ${tone}`}>
      {label}
    </span>
  );
}
