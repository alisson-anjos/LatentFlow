import {
  BaseEdge,
  getBezierPath,
  getSmoothStepPath,
  getStraightPath,
  type EdgeProps,
} from '@xyflow/react';
import { useEffect, useRef, useState } from 'react';

const PACKET_DURATION_MS = 650;

export function AnimatedEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  style,
  data,
}: EdgeProps) {
  const edgeStyle = (data?.edgeStyle as string) || 'bezier';
  const [edgePath] =
    edgeStyle === 'smoothstep'
      ? getSmoothStepPath({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition })
      : edgeStyle === 'straight'
        ? getStraightPath({ sourceX, sourceY, targetX, targetY })
        : getBezierPath({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition });

  const isRunning = Boolean(data?.isRunning);
  const isActiveFlow = Boolean(data?.isActiveFlow);
  const animationMode = (data?.animationMode as 'full' | 'subtle' | 'off') || 'full';

  // The travelling packet stays for at least one full traversal, so a fast node never cuts it off mid-wire.
  // The countdown starts when the flow moves on: cancelling it then left the wire lit for the rest of the run.
  const [trailActive, setTrailActive] = useState(false);
  const litSince = useRef(0);

  useEffect(() => {
    if (!isRunning || animationMode === 'off') {
      setTrailActive(false);
      return;
    }
    if (isActiveFlow) {
      litSince.current = performance.now();
      setTrailActive(true);
      return;
    }
    const left = Math.max(0, PACKET_DURATION_MS - (performance.now() - litSince.current));
    const timer = window.setTimeout(() => setTrailActive(false), left);
    return () => window.clearTimeout(timer);
  }, [isRunning, isActiveFlow, animationMode]);

  const showActive = isRunning && animationMode !== 'off' && (isActiveFlow || trailActive);
  const showPackets = showActive && animationMode === 'full';
  const color = (data?.color as string) || '#818cf8';

  return (
    <g>
      {showActive && (
        <path
          d={edgePath}
          fill="none"
          stroke={color}
          strokeOpacity={animationMode === 'subtle' ? 0.2 : 0.3}
          strokeWidth={animationMode === 'subtle' ? 5 : 7}
        />
      )}

      <BaseEdge
        id={id}
        path={edgePath}
        style={{
          stroke: color,
          strokeWidth: showActive ? 2.6 : 2,
          strokeOpacity: showActive ? 0.98 : isRunning && animationMode !== 'off' ? 0.35 : 0.65,
          ...style,
        }}
        className={showPackets ? 'edge-flowing' : undefined}
      />

      {showPackets && (
        <>
          <circle r="4" fill="#ffffff" filter="drop-shadow(0 0 6px #ffffff)">
            <animateMotion dur="0.65s" repeatCount="indefinite" path={edgePath} />
          </circle>
          <circle r="3" fill={color}>
            <animateMotion dur="0.65s" begin="0.32s" repeatCount="indefinite" path={edgePath} />
          </circle>
        </>
      )}
    </g>
  );
}
