import { useLayoutEffect, useRef, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

const MARGIN = 8;

interface Props {
  id: string;
  anchor: HTMLElement;
  /** Changes when the anchor moved without a scroll or resize, such as a canvas zoom. */
  revision?: string;
  width?: number;
  /** Sit beside the anchor when there is room; otherwise, and by default, above or below it. */
  side?: 'left' | 'right';
  children: ReactNode;
}

/** Keep the bubble in the same browser layer as its trigger, outside scrolling and zoomed containers. */
export function TooltipBubble({ id, anchor, revision, width: preferred = 224, side, children }: Props) {
  const bubble = useRef<HTMLSpanElement>(null);

  useLayoutEffect(() => {
    const position = () => {
      const tip = bubble.current;
      if (!tip) return;
      const box = anchor.getBoundingClientRect();
      const width = Math.min(preferred, window.innerWidth - 2 * MARGIN);
      tip.style.width = width + 'px';

      const beside = side === 'left' ? box.left - 3 * MARGIN - width : box.right + 3 * MARGIN;
      if (side && beside >= MARGIN && beside + width <= window.innerWidth - MARGIN) {
        tip.style.maxHeight = window.innerHeight - 2 * MARGIN + 'px';
        const middle = box.top + box.height / 2 - tip.offsetHeight / 2;
        tip.style.left = beside + 'px';
        tip.style.top = Math.max(MARGIN, Math.min(middle, window.innerHeight - tip.offsetHeight - MARGIN)) + 'px';
        return;
      }

      const above = box.top - MARGIN * 2;
      const below = window.innerHeight - box.bottom - MARGIN * 2;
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
  }, [anchor, children, preferred, revision, side]);

  return createPortal(
    <span id={id} ref={bubble} role="tooltip"
      className="lf-tooltip pointer-events-none fixed z-[80] p-2.5 rounded-xl bg-slate-950 border border-slate-700/90 shadow-2xl text-[10px] leading-relaxed text-slate-200 normal-case tracking-normal font-normal break-words">
      {children}
    </span>,
    anchor.closest<HTMLDialogElement>('dialog[open]') ?? document.body,
  );
}
