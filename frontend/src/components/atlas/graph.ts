export interface ModuleRow {
  path: string;
  kind: string;
  total: number;
  trainable: number;
  stack: boolean;
  gradient: number | null;
  tensors: { name: string; shape: number[]; dtype: string; device: string; trainable: boolean }[];
}

export function hierarchy(rows: ModuleRow[]) {
  const children = new Map<string, ModuleRow[]>();
  for (const row of rows.slice(1)) {
    const parent = row.path.split('.').slice(0, -1).join('.');
    if (!children.has(parent)) children.set(parent, []);
    children.get(parent)!.push(row);
  }
  return children;
}

export function norm(row: ModuleRow, values?: number[] | null) {
  const value = row.gradient === null ? undefined : values?.[row.gradient];
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

export function palette(rows: ModuleRow[], values?: number[] | null) {
  const norms = rows.map(row => norm(row, values));
  const peak = norms.reduce<number>((max, n) => Math.max(max, n ?? 0), 0);
  return rows.map((row, i) => {
    const n = norms[i];
    if (n === undefined) return row.trainable ? '#9983ff' : '#60748f';
    return `hsl(${185 - 158 * Math.sqrt(peak ? n / peak : 0)}, 85%, 60%)`;
  });
}
