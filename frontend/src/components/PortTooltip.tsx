import { useCallback, useEffect, useId, useRef, useState, type FocusEvent, type MouseEvent, type ReactNode } from 'react';
import { useStore } from '@xyflow/react';
import { useI18n } from '../i18n';
import type { PortSpec } from '../types/graph';
import { TooltipBubble } from './TooltipBubble';

const HOVER_DELAY_MS = 250;

interface Props {
  port: PortSpec;
  direction: 'input' | 'output';
  /** What the node needs right now, when it differs from the port's own setting. */
  required?: boolean;
  /** A connection is being dragged: stay out of its way. */
  dragging: boolean;
  className?: string;
  children: ReactNode;
}

/** Wraps a port (its handle and label) and explains it on hover or keyboard focus. */
export function PortTooltip({ port, direction, required = port.required, dragging, className, children }: Props) {
  const { tPortLabel } = useI18n();
  const id = useId();
  const timer = useRef<number | undefined>(undefined);
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const hide = useCallback(() => {
    window.clearTimeout(timer.current);
    setAnchor(null);
  }, []);
  useEffect(() => hide, [hide]);
  useEffect(() => {
    if (dragging) hide();
  }, [dragging, hide]);

  const enter = (event: MouseEvent<HTMLElement>) => {
    if (dragging || event.buttons) return;
    const row = event.currentTarget;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setAnchor(row), HOVER_DELAY_MS);
  };
  const focus = (event: FocusEvent<HTMLElement>) => {
    // a mouse press also focuses the row; only the keyboard should open it
    if (event.target === event.currentTarget && event.currentTarget.matches(':focus-visible')) setAnchor(event.currentTarget);
  };

  return (
    // the empty title keeps a title of the node itself from showing over the port
    <div className={className} title="" role="group" tabIndex={0}
      aria-label={tPortLabel(port.label)} aria-describedby={anchor ? id : undefined}
      onMouseEnter={enter} onMouseLeave={hide} onPointerDownCapture={hide}
      onFocus={focus} onBlur={hide} onKeyDown={(event) => event.key === 'Escape' && hide()}>
      {children}
      {anchor && !dragging && <PortBubble id={id} anchor={anchor} port={port} direction={direction} required={required} />}
    </div>
  );
}

function PortBubble({ id, anchor, port, direction, required }: {
  id: string; anchor: HTMLElement; port: PortSpec; direction: 'input' | 'output'; required: boolean;
}) {
  const { t, tPortLabel, tParamTooltip } = useI18n();
  const viewport = useStore((state) => state.transform.join());
  return (
    <TooltipBubble id={id} anchor={anchor} revision={viewport} width={256} side={direction === 'input' ? 'left' : 'right'}>
      <span className="block text-[11px] font-semibold text-white">{tPortLabel(port.label)}</span>
      <span className="flex items-center gap-1.5 mb-1.5 text-slate-400">
        <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: port.color }} />
        <span>
          {t(direction === 'input' ? 'port.input' : 'port.output')}
          {direction === 'input' && ` · ${t(required ? 'canvas.required' : 'canvas.optional')}`}
          {' · '}<span className="font-mono">{port.port_type}</span>
        </span>
      </span>
      {port.description && <span className="block">{tParamTooltip(port.description)}</span>}
    </TooltipBubble>
  );
}
