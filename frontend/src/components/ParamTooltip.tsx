import { useCallback, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { HelpCircle } from 'lucide-react';

const WIDTH = 224;
const MARGIN = 8;

/** A help bubble drawn on the page itself, so no scrolling panel or flyout can cut it off. */
export function ParamTooltip({ text }: { text: string }) {
  const icon = useRef<HTMLSpanElement | null>(null);
  const [place, setPlace] = useState<{ left: number; top: number; below: boolean } | null>(null);

  const show = useCallback(() => {
    const box = icon.current?.getBoundingClientRect();
    if (!box) return;
    const left = Math.min(Math.max(MARGIN, box.left + box.width / 2 - WIDTH / 2), window.innerWidth - WIDTH - MARGIN);
    // above the icon unless there is no room for a few lines
    const below = box.top < 140;
    setPlace({ left, top: below ? box.bottom + MARGIN : box.top - MARGIN, below });
  }, []);

  return (
    <span ref={icon} tabIndex={0} onMouseEnter={show} onMouseLeave={() => setPlace(null)} onFocus={show} onBlur={() => setPlace(null)} className="lf-help inline-flex items-center">
      <HelpCircle className="w-3.5 h-3.5 text-slate-500 hover:text-indigo-400 transition-colors cursor-help" />
      {place && createPortal(
        <span
          role="tooltip"
          style={{ left: place.left, top: place.top, width: WIDTH, transform: place.below ? undefined : 'translateY(-100%)' }}
          className="lf-tooltip pointer-events-none fixed z-[80] p-2.5 rounded-xl bg-slate-950 border border-slate-700/90 shadow-2xl text-[10px] leading-relaxed text-slate-200 normal-case tracking-normal font-normal"
        >
          {text}
        </span>,
        document.body,
      )}
    </span>
  );
}
