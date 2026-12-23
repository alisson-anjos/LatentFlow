import { useId, useState, type SyntheticEvent } from 'react';
import { HelpCircle } from 'lucide-react';
import { TooltipBubble } from './TooltipBubble';

export function ParamTooltip({ text }: { text: string }) {
  const id = useId();
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const show = (event: SyntheticEvent<HTMLElement>) => setAnchor(event.currentTarget);
  const hide = () => setAnchor(null);

  return (
    <span tabIndex={0} aria-describedby={anchor ? id : undefined}
      onMouseEnter={show} onMouseLeave={hide} onFocus={show} onBlur={hide}
      className="lf-help inline-flex items-center">
      <HelpCircle className="w-3.5 h-3.5 text-slate-500 hover:text-indigo-400 transition-colors cursor-help" />
      {anchor && <TooltipBubble id={id} anchor={anchor}>{text}</TooltipBubble>}
    </span>
  );
}
