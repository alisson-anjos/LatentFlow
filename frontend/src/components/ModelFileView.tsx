import { useEffect, useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import { ChevronDown, ChevronRight, Loader2, Maximize2, Search, X } from 'lucide-react';
import { useI18n } from '../i18n';

interface Tensor { name: string; dtype: string; shape: Array<number | string>; parameters: number; bytes: number }
interface Contents {
  format: string;
  name: string;
  file_bytes: number;
  kind: string;
  adapter: { layers: number; ranks: number[]; dora: boolean; alpha_stored: boolean } | null;
  tensor_count: number;
  parameters: number;
  dtypes: Record<string, { tensors: number; bytes: number }>;
  metadata: Record<string, unknown>;
  tensors: Tensor[];
  truncated: boolean;
}

interface Group { name: string; path: string; groups: Map<string, Group>; tensor?: Tensor; count: number; parameters: number; bytes: number }

const bytes = (n: number) => (n >= 1024 ** 3 ? `${(n / 1024 ** 3).toFixed(2)} GB` : n >= 1024 ** 2 ? `${(n / 1024 ** 2).toFixed(1)} MB` : `${(n / 1024).toFixed(1)} KB`);
const count = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n.toLocaleString('en-US'));

function treeOf(tensors: Tensor[]): Group {
  const root: Group = { name: '', path: '', groups: new Map(), count: 0, parameters: 0, bytes: 0 };
  for (const tensor of tensors) {
    let node = root;
    const parts = tensor.name.split(/[./]/);
    for (const [index, part] of [null, ...parts].entries()) {
      if (part !== null) {
        let next = node.groups.get(part);
        if (!next) {
          next = { name: part, path: parts.slice(0, index).join('.'), groups: new Map(), count: 0, parameters: 0, bytes: 0 };
          node.groups.set(part, next);
        }
        node = next;
      }
      node.count += 1;
      node.parameters += tensor.parameters;
      node.bytes += tensor.bytes;
    }
    node.tensor = tensor;
  }
  return root;
}

function Branch({ group, depth, open }: { group: Group; depth: number; open: boolean }) {
  const [expanded, setExpanded] = useState(open);
  // a chain with a single child reads better on one line
  let node = group;
  let label = group.name;
  while (!node.tensor && node.groups.size === 1) {
    node = [...node.groups.values()][0];
    label += `.${node.name}`;
  }
  const indent = { paddingLeft: `${depth * 12 + 4}px` };
  if (node.tensor && node.groups.size === 0) {
    return (
      <div style={indent} className="lf-tensor flex items-baseline gap-2 py-0.5 hover:bg-slate-800/60 rounded">
        <span className="text-slate-200 break-all" title={node.tensor.name}>{label}</span>
        <span className="text-cyan-300 whitespace-nowrap">[{node.tensor.shape.join(' × ')}]</span>
        <span className="text-amber-300/90">{node.tensor.dtype}</span>
        <span className="ml-auto text-slate-500 whitespace-nowrap">{bytes(node.tensor.bytes)}</span>
      </div>
    );
  }
  return (
    <div>
      <button type="button" style={indent} onClick={() => setExpanded((v) => !v)} className="lf-branch w-full flex items-baseline gap-1.5 py-0.5 text-left hover:bg-slate-800/60 rounded cursor-pointer">
        {expanded ? <ChevronDown className="w-3 h-3 self-center shrink-0" /> : <ChevronRight className="w-3 h-3 self-center shrink-0" />}
        <span className="text-indigo-200 break-all">{label}</span>
        <span className="text-slate-500 whitespace-nowrap">{node.count} tensors · {count(node.parameters)}</span>
        <span className="ml-auto text-slate-500 whitespace-nowrap">{bytes(node.bytes)}</span>
      </button>
      {expanded && [...node.groups.values()].map((child) => <Branch key={child.name} group={child} depth={depth + 1} open={false} />)}
    </div>
  );
}

function Body({ data }: { data: Contents }) {
  const { t } = useI18n();
  const [tab, setTab] = useState<'structure' | 'metadata'>('structure');
  const [query, setQuery] = useState('');
  const found = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return needle ? data.tensors.filter((t) => `${t.name} ${t.dtype} ${t.shape.join('x')}`.toLowerCase().includes(needle)) : data.tensors;
  }, [data, query]);
  const tree = useMemo(() => treeOf(found), [found]);
  const keys = Object.keys(data.metadata);

  return (
    <div className="flex-1 min-h-0 flex flex-col gap-2 text-[11px]">
      <div className="flex flex-wrap gap-1.5">
        <span className="px-2 py-0.5 rounded bg-fuchsia-500/20 border border-fuchsia-400/40 text-fuchsia-100">{data.format}</span>
        <span className="px-2 py-0.5 rounded bg-indigo-500/20 border border-indigo-400/40 text-indigo-100">{data.kind}</span>
        <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-200">{data.tensor_count} tensors</span>
        <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-200">{count(data.parameters)} values</span>
        <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-200">{bytes(data.file_bytes)}</span>
        {Object.entries(data.dtypes).map(([dtype, info]) => (
          <span key={dtype} className="px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-amber-200">{dtype} × {info.tensors} ({bytes(info.bytes)})</span>
        ))}
        {data.adapter && (
          <span className="lf-adapter px-2 py-0.5 rounded bg-emerald-500/20 border border-emerald-400/40 text-emerald-100">
            {data.adapter.layers} layers · rank {data.adapter.ranks.join(', ')}{data.adapter.dora ? ' · DoRA' : ''}{data.adapter.alpha_stored ? ' · alpha stored' : ''}
          </span>
        )}
      </div>
      <div className="flex items-center gap-1.5">
        {(['structure', 'metadata'] as const).map((id) => (
          <button key={id} type="button" onClick={() => setTab(id)} className={`px-2.5 py-1 rounded-lg border cursor-pointer ${tab === id ? 'bg-indigo-600/40 border-indigo-400 text-white' : 'border-slate-700 text-slate-300'}`}>
            {id === 'structure' ? t('mf.structure') : `Metadata (${keys.length})`}
          </button>
        ))}
        {tab === 'structure' && (
          <label className="flex items-center gap-1 flex-1 min-w-0 rounded-lg border border-slate-700 bg-slate-950 px-2">
            <Search className="w-3 h-3 text-slate-500 shrink-0" />
            <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder={t('mf.search_placeholder')} className="w-full min-w-0 bg-transparent py-1 outline-none text-slate-100" />
          </label>
        )}
      </div>
      <div className="flex-1 min-h-0 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-1.5 font-mono">
        {tab === 'structure' ? (
          <>
            {[...tree.groups.values()].map((g) => <Branch key={`${g.name}:${query}`} group={g} depth={0} open={found.length <= 40 || tree.groups.size === 1} />)}
            {!found.length && <div className="text-slate-500 p-1">{t('mf.no_match')}</div>}
            {data.truncated && <div className="text-amber-300 p-1">Only the first {data.tensors.length} tensors are listed.</div>}
          </>
        ) : keys.length ? (
          keys.map((key) => (
            <details key={key} open={JSON.stringify(data.metadata[key]).length < 300} className="lf-meta py-0.5">
              <summary className="cursor-pointer text-indigo-200">{key}</summary>
              <pre className="whitespace-pre-wrap break-all text-slate-300 pl-4">{typeof data.metadata[key] === 'string' ? String(data.metadata[key]) : JSON.stringify(data.metadata[key], null, 2)}</pre>
            </details>
          ))
        ) : (
          <div className="text-slate-500 p-1">{t('mf.no_metadata')}</div>
        )}
      </div>
    </div>
  );
}

export const MODEL_FILES = /\.(safetensors|sft|gguf|onnx|pt|pth|ckpt|bin|npy|npz)$/i;

/** Structure and metadata of a model file of the workspace. */
export function ModelFileView({ path }: { path: string }) {
  const { t } = useI18n();
  const [data, setData] = useState<Contents | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [large, setLarge] = useState(false);

  useEffect(() => {
    setData(null);
    setError(null);
    let current = true;
    fetch(`/api/model-files/inspect?path=${encodeURIComponent(path)}`)
      .then(async (r) => {
        const body = await r.json();
        if (!r.ok) throw new Error(typeof body.detail === 'string' ? body.detail : `HTTP ${r.status}`);
        if (current) setData(body as Contents);
      })
      .catch((e: Error) => { if (current) setError(e.message); });
    return () => { current = false; };
  }, [path]);

  if (error) return <div className="text-[11px] text-rose-300">{error}</div>;
  if (!data) return <div className="flex items-center gap-1.5 text-[11px] text-slate-400"><Loader2 className="w-3.5 h-3.5 animate-spin" />{t('mf.reading_header')}</div>;
  return (
    <div className="lf-safetensors flex flex-col gap-2 h-[26rem]">
      <button type="button" onClick={() => setLarge(true)} className="self-end inline-flex items-center gap-1 text-[11px] text-slate-300 hover:text-white cursor-pointer"><Maximize2 className="w-3 h-3" />{t('mf.large_view')}</button>
      <Body data={data} />
      {large && createPortal(
        <div onClick={() => setLarge(false)} className="fixed inset-0 z-[70] bg-black/80 backdrop-blur-md flex items-center justify-center p-6">
          <div onClick={(e) => e.stopPropagation()} className="lf-safetensors-large w-full max-w-5xl h-[85vh] flex flex-col gap-2 rounded-2xl bg-[#0e131f] border border-slate-700 p-4">
            <div className="flex items-center justify-between text-xs text-white">
              <span className="font-mono truncate">{data.name}</span>
              <button type="button" aria-label={t('common.close')} onClick={() => setLarge(false)} className="p-1 rounded text-slate-400 hover:text-white cursor-pointer"><X className="w-4 h-4" /></button>
            </div>
            <Body data={data} />
          </div>
        </div>,
        document.body,
      )}
    </div>
  );
}
