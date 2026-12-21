import { useCallback, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { HelpCircle } from 'lucide-react';

const WIDTH = 224;
const MARGIN = 8;

/** Keep the bubble in the same browser layer as its trigger, outside the scrolling panel. */
export function ParamTooltip({ text }: { text: string }) {
  const icon = useRef<HTMLSpanElement>(null);
  const bubble = useRef<HTMLSpanElement>(null);
  const id = useId();
  const [host, setHost] = useState<HTMLElement | null>(null);
  const show = useCallback(() => {
    setHost(icon.current?.closest<HTMLDialogElement>('dialog[open]') ?? document.body);
  }, []);

  useLayoutEffect(() => {
    if (!host) return;
    const position = () => {
      const tip = bubble.current;
      const box = icon.current?.getBoundingClientRect();
      if (!box || !tip) return;
      const above = box.top - MARGIN * 2;
      const below = window.innerHeight - box.bottom - MARGIN * 2;
      const width = Math.min(WIDTH, window.innerWidth - 2 * MARGIN);
      tip.style.width = width + 'px';
      tip.style.maxHeight = Math.max(above, below) + 'px';
      const left = Math.min(box.left + box.width / 2 - width / 2, window.innerWidth - width - MARGIN);
      tip.style.left = Math.max(MARGIN, left) + 'px';
      tip.style.top = (above >= tip.offsetHeight || above >= below
        ? box.top - tip.offsetHeight - MARGIN
        : box.bottom + MARGIN) + 'px';
    };
    position();
    window.addEventListener('resize', position);
    window.addEventListener('scroll', position, true);
    return () => {
      window.removeEventListener('resize', position);
      window.removeEventListener('scroll', position, true);
    };
  }, [host, text]);

  return (
    <span ref={icon} tabIndex={0} aria-describedby={host ? id : undefined}
      onMouseEnter={show} onMouseLeave={() => setHost(null)} onFocus={show} onBlur={() => setHost(null)}
      className="lf-help inline-flex items-center">
      <HelpCircle className="w-3.5 h-3.5 text-slate-500 hover:text-indigo-400 transition-colors cursor-help" />
      {host && createPortal(
        <span id={id} ref={bubble} role="tooltip"
          className="lf-tooltip pointer-events-none fixed z-[80] p-2.5 rounded-xl bg-slate-950 border border-slate-700/90 shadow-2xl text-[10px] leading-relaxed text-slate-200 normal-case tracking-normal font-normal break-words">
          {text}
        </span>,
        host,
      )}
    </span>
  );
}
