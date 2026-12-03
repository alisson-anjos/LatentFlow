import { useI18n } from '../../i18n';
import { SettingsForm } from './SettingsForm';
import { useAssistantSettings } from './useAssistantSettings';

/** The assistant's settings inside the Studio Settings window, where it can be switched back on. */
export function AssistantSettingsSection() {
  const { t } = useI18n();
  const { settings, save } = useAssistantSettings();
  if (!settings) return null;
  return (
    <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/50 p-3">
      <div className="text-xs font-semibold text-slate-200">{t('assistant.title')}</div>
      <SettingsForm settings={settings} save={save} />
    </div>
  );
}
