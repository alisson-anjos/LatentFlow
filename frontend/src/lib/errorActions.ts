/** Errors the user can fix from the interface: what they are about and how to open the right place. */

export const OPEN_INTEGRATIONS = 'latentflow:open-integrations';

export interface TokenProblem {
  /** page of the restricted repository, when the message names one */
  licenseUrl: string | null;
}

/** A message about a missing or refused Hugging Face token, or an unaccepted license. */
export function tokenProblem(message: string): TokenProblem | null {
  const aboutHub = /hugging ?face|huggingface\.co|HF_TOKEN|HF token/i.test(message);
  const refused = /token|restricted|gated|401|403|unauthorized/i.test(message);
  if (!aboutHub || !refused) return null;
  const url = message.match(/https:\/\/huggingface\.co\/[\w.-]+\/[\w.-]+/);
  return { licenseUrl: url ? url[0].replace(/\.+$/, '') : null };
}

/** A message that names an extra package in quotes, as the 'package_missing' check and EntroPack's own error do. */
export function packageProblem(message: string): string | null {
  return /['`]entropack['`]/.test(message) ? 'entropack' : null;
}

export function openTokenSettings(): void {
  window.dispatchEvent(new CustomEvent(OPEN_INTEGRATIONS, { detail: { tab: 'tracking' } }));
}
