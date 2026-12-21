import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import en from './locales/en.json';
import es from './locales/es.json';
import nodesEs from './locales/nodes_es.json';
import nodesPt from './locales/nodes_pt.json';
import nodesRu from './locales/nodes_ru.json';
import nodesZh from './locales/nodes_zh.json';
import paramsEs from './locales/params_es.json';
import paramsPt from './locales/params_pt.json';
import paramsRu from './locales/params_ru.json';
import paramsZh from './locales/params_zh.json';
import portsEs from './locales/ports_es.json';
import portsPt from './locales/ports_pt.json';
import portsRu from './locales/ports_ru.json';
import portsZh from './locales/ports_zh.json';
import pt from './locales/pt.json';
import ru from './locales/ru.json';
import templatesEs from './locales/templates_es.json';
import templatesPt from './locales/templates_pt.json';
import templatesRu from './locales/templates_ru.json';
import templatesZh from './locales/templates_zh.json';
import tooltipsEs from './locales/tooltips_es.json';
import tooltipsPt from './locales/tooltips_pt.json';
import tooltipsRu from './locales/tooltips_ru.json';
import tooltipsZh from './locales/tooltips_zh.json';
import zh from './locales/zh.json';

/** Replaces {name} placeholders in a message. */
function fill(text: string, vars?: Record<string, string | number>): string {
  return vars ? text.replace(/\{(\w+)\}/g, (all, name) => (name in vars ? String(vars[name]) : all)) : text;
}

export type Locale = 'en' | 'es' | 'pt' | 'zh' | 'ru';

export const LOCALE_OPTIONS: Array<{ id: Locale; label: string; native: string }> = [
  { id: 'en', label: 'English (Default)', native: 'English' },
  { id: 'es', label: 'Spanish', native: 'Español' },
  { id: 'pt', label: 'Portuguese (BR)', native: 'Português' },
  { id: 'zh', label: 'Chinese (Simplified)', native: '中文' },
  { id: 'ru', label: 'Russian', native: 'Русский' },
];

const MESSAGES: Record<Locale, Record<string, string>> = {
  en,
  es,
  pt,
  zh,
  ru,
};

type NodeTranslationMap = Record<string, { title: string; desc: string }>;
const NODE_TRANSLATIONS: Partial<Record<Locale, NodeTranslationMap>> = {
  es: nodesEs,
  pt: nodesPt,
  zh: nodesZh,
  ru: nodesRu,
};

const PORT_TRANSLATIONS: Partial<Record<Locale, Record<string, string>>> = {
  es: portsEs,
  pt: portsPt,
  zh: portsZh,
  ru: portsRu,
};

const PARAM_TRANSLATIONS: Partial<Record<Locale, Record<string, string>>> = {
  es: paramsEs,
  pt: paramsPt,
  zh: paramsZh,
  ru: paramsRu,
};

const TOOLTIP_TRANSLATIONS: Partial<Record<Locale, Record<string, string>>> = {
  es: tooltipsEs,
  pt: tooltipsPt,
  zh: tooltipsZh,
  ru: tooltipsRu,
};

type TemplateTranslationMap = Record<string, { name: string; desc: string; badge?: string }>;
const TEMPLATE_TRANSLATIONS: Partial<Record<Locale, TemplateTranslationMap>> = {
  es: templatesEs,
  pt: templatesPt,
  zh: templatesZh,
  ru: templatesRu,
};

const VALID_LOCALES = new Set<Locale>(Object.keys(MESSAGES) as Locale[]);

interface I18nContextValue {
  locale: Locale;
  setLocale: (loc: Locale) => void;
  t: (key: string, vars?: Record<string, string | number>) => string;
  tNodeTitle: (type: string, fallbackTitle: string) => string;
  tNodeDesc: (type: string, fallbackDesc: string) => string;
  tPortLabel: (label: string) => string;
  tParamLabel: (label: string) => string;
  tParamTooltip: (text: string) => string;
  tCategory: (category: string) => string;
  tTemplateName: (id: string, fallback: string) => string;
  tTemplateDesc: (id: string, fallback: string) => string;
  tTemplateBadge: (id: string, fallback: string) => string;
}

const I18nContext = createContext<I18nContextValue>({
  locale: 'en',
  setLocale: () => {},
  t: (k, vars) => fill(MESSAGES.en[k] || k, vars),
  tNodeTitle: (_type, fallback) => fallback,
  tNodeDesc: (_type, fallback) => fallback,
  tPortLabel: (label) => label,
  tParamLabel: (label) => label,
  tParamTooltip: (text) => text,
  tCategory: (category) => category,
  tTemplateName: (_id, fallback) => fallback,
  tTemplateDesc: (_id, fallback) => fallback,
  tTemplateBadge: (_id, fallback) => fallback,
});

export function I18nProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(() => {
    const saved = localStorage.getItem('latentflow_locale') as Locale | null;
    return saved && VALID_LOCALES.has(saved) ? saved : 'en';
  });
  const [pluginLocales, setPluginLocales] = useState<
    Record<string, { nodes?: NodeTranslationMap; ports?: Record<string, string>; params?: Record<string, string>; tooltips?: Record<string, string> }>
  >({});

  useEffect(() => {
    fetch('/api/custom-modules/locales')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data && typeof data === 'object') setPluginLocales(data);
      })
      .catch(() => {});
  }, []);

  const setLocale = (loc: Locale) => {
    setLocaleState(loc);
    localStorage.setItem('latentflow_locale', loc);
  };

  const t = (key: string, vars?: Record<string, string | number>) => fill(MESSAGES[locale][key] || MESSAGES.en[key] || key, vars);

  const tNodeTitle = (type: string, fallbackTitle: string) =>
    pluginLocales[locale]?.nodes?.[type]?.title || NODE_TRANSLATIONS[locale]?.[type]?.title || fallbackTitle;

  const tNodeDesc = (type: string, fallbackDesc: string) =>
    pluginLocales[locale]?.nodes?.[type]?.desc || NODE_TRANSLATIONS[locale]?.[type]?.desc || fallbackDesc;

  const tPortLabel = (label: string) =>
    pluginLocales[locale]?.ports?.[label] || PORT_TRANSLATIONS[locale]?.[label] || label;

  const tParamLabel = (label: string) =>
    pluginLocales[locale]?.params?.[label] || PARAM_TRANSLATIONS[locale]?.[label] || label;

  const tParamTooltip = (text: string) =>
    pluginLocales[locale]?.tooltips?.[text] || TOOLTIP_TRANSLATIONS[locale]?.[text] || text;

  const tCategory = (category: string) =>
    MESSAGES[locale][`cat.${category}`] || MESSAGES.en[`cat.${category}`] || category;

  const tTemplateName = (id: string, fallback: string) =>
    TEMPLATE_TRANSLATIONS[locale]?.[id]?.name || fallback;

  const tTemplateDesc = (id: string, fallback: string) =>
    TEMPLATE_TRANSLATIONS[locale]?.[id]?.desc || fallback;

  const tTemplateBadge = (id: string, fallback: string) =>
    TEMPLATE_TRANSLATIONS[locale]?.[id]?.badge || fallback;

  return (
    <I18nContext.Provider
      value={{
        locale,
        setLocale,
        t,
        tNodeTitle,
        tNodeDesc,
        tPortLabel,
        tParamLabel,
        tParamTooltip,
        tCategory,
        tTemplateName,
        tTemplateDesc,
        tTemplateBadge,
      }}
    >
      {children}
    </I18nContext.Provider>
  );
}

export function useI18n() {
  return useContext(I18nContext);
}
