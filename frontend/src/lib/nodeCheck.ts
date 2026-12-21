import en from '../i18n/locales/en.json';

// Preserve API diagnostics and filenames. Only translate known validator responses.
const checks = Object.entries(en).filter(([key]) => key.startsWith('node_check.')).map(([key, text]) => {
  const pattern = text.split(/\{\d+\}/).map(part => part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('(.+?)');
  return [new RegExp('^' + pattern + '$'), key] as const;
});

export function nodeCheck(message: string, t: (key: string) => string) {
  for (const [pattern, key] of checks) {
    const match = pattern.exec(message);
    if (match) return t(key).replace(/\{(\d+)\}/g, (_, i) => match[Number(i)]);
  }
  return message;
}
