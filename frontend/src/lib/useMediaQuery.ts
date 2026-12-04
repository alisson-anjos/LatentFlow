import { useEffect, useState } from 'react';

/** Phone layout: telemetry-first view, compact top bar and an inline assistant button. */
export const PHONE_QUERY = '(max-width: 767px)';

/** Tracks a CSS media query, updating when the viewport crosses it. */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() => typeof window !== 'undefined' && window.matchMedia(query).matches);
  useEffect(() => {
    const list = window.matchMedia(query);
    const update = () => setMatches(list.matches);
    update();
    list.addEventListener('change', update);
    return () => list.removeEventListener('change', update);
  }, [query]);
  return matches;
}
