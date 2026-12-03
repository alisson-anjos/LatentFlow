export const SESSION_EXPIRED = 'latentflow:session-expired';

/** Every API call that comes back 401 (the session ended) is announced, so the app can ask to sign in again. */
export function watchSession(): void {
  const original = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const response = await original(input, init);
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (response.status === 401 && url.includes('/api/') && !url.includes('/api/auth/')) {
      window.dispatchEvent(new Event(SESSION_EXPIRED));
    }
    return response;
  };
}

/** A readable reason for a failed API response; servers answer errors with `detail`. */
export function errorMessage(status: number, body: unknown): string {
  if (status === 401) return 'Session expired: sign in again.';
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === 'string' && detail) return detail;
  const nested = (detail as { message?: unknown } | undefined)?.message;
  if (typeof nested === 'string' && nested) return nested;
  return `The server answered with an error (HTTP ${status}).`;
}
