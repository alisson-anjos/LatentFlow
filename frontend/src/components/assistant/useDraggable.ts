import { useCallback, useEffect, useRef, useState, type PointerEvent } from 'react';

const KEY = 'latentflow_assistant_position';
export const SIZE = 40;

const clamp = (x: number, y: number) => ({
  x: Math.max(4, Math.min(window.innerWidth - SIZE - 4, x)),
  y: Math.max(4, Math.min(window.innerHeight - SIZE - 4, y)),
});

function initial() {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || 'null');
    if (saved && Number.isFinite(saved.x) && Number.isFinite(saved.y)) return clamp(saved.x, saved.y);
  } catch {
    // a damaged entry falls back to the corner
  }
  return clamp(window.innerWidth - 90, window.innerHeight - 330);
}

/** A position the person drags around; a press that did not move counts as a click. */
export function useDraggable(onClick: () => void) {
  const [position, setPosition] = useState(initial);
  const grab = useRef<{ dx: number; dy: number; x: number; y: number; moved: boolean } | null>(null);

  useEffect(() => {
    const resize = () => setPosition((p) => clamp(p.x, p.y));
    window.addEventListener('resize', resize);
    return () => window.removeEventListener('resize', resize);
  }, []);

  const onPointerDown = useCallback((e: PointerEvent) => {
    grab.current = { dx: e.clientX - position.x, dy: e.clientY - position.y, x: e.clientX, y: e.clientY, moved: false };
    (e.target as Element).setPointerCapture?.(e.pointerId);
  }, [position]);
  const onPointerMove = useCallback((e: PointerEvent) => {
    const held = grab.current;
    if (!held) return;
    if (!held.moved && Math.hypot(e.clientX - held.x, e.clientY - held.y) < 5) return;
    held.moved = true;
    setPosition(clamp(e.clientX - held.dx, e.clientY - held.dy));
  }, []);
  const onPointerUp = useCallback((e: PointerEvent) => {
    const held = grab.current;
    grab.current = null;
    if (!held) return;
    if (!held.moved) { onClick(); return; }
    localStorage.setItem(KEY, JSON.stringify(clamp(e.clientX - held.dx, e.clientY - held.dy)));
  }, [onClick]);

  return { position, handlers: { onPointerDown, onPointerMove, onPointerUp } };
}
