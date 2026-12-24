import type { Edge, Node } from '@xyflow/react';
import type { FlowNodeData } from '../types/graph';

export interface StreamAddition {
  nodeId: string;
  type: string;
  title: string;
  adds: 'guide' | 'reference';
}

/** Nodes after `start` that attach a guide or reference to its items (bypassed nodes attach nothing). */
export function streamAdditions(start: string, nodes: Node[], edges: Edge[]): StreamAddition[] {
  const byId = new Map(nodes.map((node) => [node.id, node.data as FlowNodeData]));
  const seen = new Set([start]);
  const waiting = [start];
  const found: StreamAddition[] = [];
  while (waiting.length) {
    const id = waiting.shift();
    for (const edge of edges) {
      const data = byId.get(edge.target);
      if (edge.source !== id || seen.has(edge.target) || !data?.spec) continue;
      seen.add(edge.target);
      waiting.push(edge.target);
      // a loader plugged into the 'guide' input is the guide itself, not a target that receives one
      if (data.spec.adds && !data.bypassed && edge.targetHandle !== 'guide') {
        found.push({ nodeId: edge.target, type: data.spec.type, title: data.customTitle || data.spec.title, adds: data.spec.adds });
      }
    }
  }
  return found;
}
