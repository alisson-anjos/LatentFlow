/** Translate known engine messages while preserving file names and raw diagnostics. */
const notices: [RegExp, string][] = [
  [/^\[Resume\] selected (.+) \(step (\d+)\)$/, 'selected'],
  [/^\[Resume\] Starting fresh\. No checkpoint selected\.$/, 'fresh'],
  [/^\[Resume\] Automatic checkpoint selection is disabled\. Starting fresh\.$/, 'disabled'],
  [/^\[Resume\] adapted (\d+) layers to rank (\d+) and the configured scale; optimizer starts fresh at step (\d+)$/, 'resized'],
  [/^\[Resume\] optimizer state restored; continuing at step (\d+)$/, 'optimizer_restored'],
  [/^\[Resume\] no optimizer state saved for step (\d+): the optimizer starts fresh$/, 'optimizer_missing'],
  [/^\[Cache\] (\d+) reused from disk, (\d+) encoded -> (.+)$/, 'cache'],
  [/^\[Cache\] Disk cache is off\. Add Latent & Embed Cache to reuse encodings across runs\.$/, 'cache_off'],
  [/^(?:Execution error: )?Resume: '(.+)' does not match the selected (.+) adapter type or weight decomposition setting\. Restore the original adapter type or start fresh\.$/, 'wrong_type'],
];

export function trainingNotice(message: string, t: (key: string) => string): string {
  for (const [pattern, name] of notices) {
    const match = pattern.exec(message);
    if (!match) continue;
    const key = `training_notice.${name}`;
    const text = t(key);
    return text === key ? message : text.replace(/\{(\d+)\}/g, (original, index) => match[Number(index)] ?? original);
  }
  return message;
}
