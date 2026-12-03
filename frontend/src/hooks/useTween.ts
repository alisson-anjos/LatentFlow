import { useEffect, useRef, useState } from 'react';

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

/** Numbers that glide to each new target instead of jumping. A change of length jumps. */
export function useTween(target: number[], duration: number): number[] {
  const [shown, setShown] = useState(target);
  const current = useRef(target);
  const key = target.join(',');

  useEffect(() => {
    const from = current.current;
    if (from.length !== target.length || duration <= 0) {
      current.current = target;
      setShown(target);
      return;
    }
    let frame = 0;
    const started = performance.now();
    const step = (now: number) => {
      const t = ease(Math.min(1, (now - started) / duration));
      current.current = target.map((v, i) => from[i] + (v - from[i]) * t);
      setShown(current.current);
      if (now - started < duration) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
    // `key` stands for the contents of `target`
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, duration]);

  return shown.length === target.length ? shown : target;
}
