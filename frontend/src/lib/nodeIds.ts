/** Node ids: cables name nodes by id, so every node of a workflow needs its own (as in ComfyUI). */

let counter = 0;

/** A new id for a node of `type` that no node in `taken` uses. */
export function newNodeId(type: string, taken: Iterable<string> = []): string {
  const used = new Set(taken);
  for (;;) {
    counter = (counter + 1) % 1_000_000;
    const id = `${type}_${Date.now().toString(36)}${counter.toString(36)}`;
    if (!used.has(id)) return id;
  }
}

/**
 * Nodes of an imported workflow with repeated (or empty) ids renamed, and each cable pointed at the right copy.
 * A cable keeps the first node of a repeated id, the way the file listed it; the renamed copies keep their position
 * and settings but start without cables, since the file cannot say which cable was meant for them.
 */
export function dedupeNodeIds<N extends { id: string; type: string }, E extends { source: string; target: string }>(
  nodes: N[],
  edges: E[],
): { nodes: N[]; edges: E[]; renamed: string[] } {
  const seen = new Set<string>();
  const renamed: string[] = [];
  const out = nodes.map((node) => {
    if (node.id && !seen.has(node.id)) {
      seen.add(node.id);
      return node;
    }
    const id = newNodeId(node.type || 'node', [...seen, ...nodes.map((n) => n.id)]);
    seen.add(id);
    renamed.push(node.id || '(empty)');
    return { ...node, id };
  });
  return { nodes: out, edges: edges.filter((e) => seen.has(e.source) && seen.has(e.target)), renamed };
}
