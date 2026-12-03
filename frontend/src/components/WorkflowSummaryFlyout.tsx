import type { Node } from '@xyflow/react';
import { Check, ClipboardList, Copy, Crosshair, Search, SlidersHorizontal, X } from 'lucide-react';
import { useMemo, useState } from 'react';
import { useI18n } from '../i18n';
import type { FlowNodeData } from '../types/graph';

interface WorkflowSummaryFlyoutProps {
  open: boolean;
  onClose: () => void;
  workflowName: string;
  modality: string;
  nodes: Node[];
  onFocusNode: (nodeId: string) => void;
}

const STAGE_ORDER: Record<string, { label: string; rank: number }> = {
  model: { label: 'Model & Backbone', rank: 1 },
  adapter: { label: 'Adapters & LoRA', rank: 2 },
  encoder: { label: 'Encoders & Alignment', rank: 3 },
  data: { label: 'Dataset & Conditioning', rank: 4 },
  loss: { label: 'Losses & Critics', rank: 5 },
  optimizer: { label: 'Optimizer & Schedule', rank: 6 },
  trainer: { label: 'Trainer Engine', rank: 7 },
  utility: { label: 'Utilities & Telemetry', rank: 8 },
};

function formatParamValue(v: unknown): string {
  if (v === null || v === undefined || v === '') return '—';
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (typeof v === 'number') return String(v);
  if (Array.isArray(v)) return v.join(', ');
  if (typeof v === 'object') return JSON.stringify(v);
  return String(v);
}

export function WorkflowSummaryFlyout({
  open,
  onClose,
  workflowName,
  modality,
  nodes,
  onFocusNode,
}: WorkflowSummaryFlyoutProps) {
  const { t, tNodeTitle } = useI18n();
  const [query, setQuery] = useState('');
  const [copiedMode, setCopiedMode] = useState<'md' | 'yaml' | 'oneline' | null>(null);

  const workflowNodes = useMemo(() => {
    return nodes
      .filter((n) => n.type !== 'noteNode' && n.data)
      .map((n) => {
        const d = n.data as unknown as FlowNodeData;
        const cat = d.spec?.category || 'utility';
        const stage = STAGE_ORDER[cat] || { label: cat, rank: 9 };
        return {
          id: n.id,
          label: d.customTitle || tNodeTitle(d.spec?.type || '', d.spec?.title || n.id),
          nodeType: d.spec?.type || 'node',
          category: cat,
          stageLabel: stage.label,
          stageRank: stage.rank,
          bypassed: Boolean(d.bypassed),
          params: (d.params || {}) as Record<string, unknown>,
        };
      })
      .sort((a, b) => a.stageRank - b.stageRank || a.label.localeCompare(b.label));
  }, [nodes, tNodeTitle]);

  const filteredNodes = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return workflowNodes;
    return workflowNodes.filter((n) => {
      if (n.label.toLowerCase().includes(q) || n.nodeType.toLowerCase().includes(q)) return true;
      return Object.entries(n.params).some(
        ([k, v]) => k.toLowerCase().includes(q) || formatParamValue(v).toLowerCase().includes(q),
      );
    });
  }, [workflowNodes, query]);

  const grouped = useMemo(() => {
    const map = new Map<string, typeof filteredNodes>();
    for (const n of filteredNodes) {
      const list = map.get(n.stageLabel) || [];
      list.push(n);
      map.set(n.stageLabel, list);
    }
    return Array.from(map.entries());
  }, [filteredNodes]);

  const buildOneLiner = () => {
    const active = workflowNodes.filter((n) => !n.bypassed);
    const parts: string[] = [`${workflowName} (${modality})`];
    const dit = active.find((n) => n.nodeType === 'dit_model');
    if (dit?.params.architecture) parts.push(String(dit.params.architecture));
    const lora = active.find((n) => n.nodeType === 'lora_adapter');
    if (lora) parts.push(`LoRA r${lora.params.rank ?? '?'} α${lora.params.alpha ?? '?'}`);
    const opt = active.find((n) => n.nodeType === 'optimizer');
    if (opt) parts.push(`${opt.params.optimizer_type || 'AdamW'} lr=${opt.params.learning_rate ?? '?'}`);
    const ds = active.find((n) => n.nodeType === 'dataset_loader');
    if (ds?.params.resolution) parts.push(`res=${ds.params.resolution} bs=${ds.params.batch_size ?? 1}`);
    const tr = active.find((n) => n.nodeType === 'trainer_engine');
    if (tr) parts.push(`${tr.params.max_steps ?? '?'} steps (${tr.params.mixed_precision || 'bf16'})`);
    return parts.join(' · ');
  };

  const buildMarkdown = () => {
    const lines: string[] = [
      `## LatentFlow Recipe — ${workflowName}`,
      `> **Modality:** \`${modality}\` · **Nodes:** ${workflowNodes.length} (${workflowNodes.filter((n) => n.bypassed).length} bypassed)`,
      '',
    ];
    for (const [stage, list] of grouped) {
      lines.push(`### ${stage}`);
      for (const node of list) {
        const tag = node.bypassed ? ' *(BYPASSED)*' : '';
        lines.push(`- **${node.label}** (\`${node.nodeType}\`)${tag}`);
        for (const [k, v] of Object.entries(node.params)) {
          const val = formatParamValue(v);
          if (val === '—') continue;
          lines.push(`  - \`${k}\`: \`${val}\``);
        }
      }
      lines.push('');
    }
    return lines.join('\n').trim();
  };

  const buildYaml = () => {
    const lines: string[] = [
      `workflow: "${workflowName}"`,
      `modality: "${modality}"`,
      `nodes:`,
    ];
    for (const node of workflowNodes) {
      lines.push(`  - id: "${node.id}"`);
      lines.push(`    type: "${node.nodeType}"`);
      lines.push(`    label: "${node.label}"`);
      if (node.bypassed) lines.push(`    bypassed: true`);
      lines.push(`    params:`);
      for (const [k, v] of Object.entries(node.params)) {
        lines.push(`      ${k}: ${JSON.stringify(v)}`);
      }
    }
    return lines.join('\n');
  };

  const handleCopy = async (mode: 'md' | 'yaml' | 'oneline') => {
    const text = mode === 'md' ? buildMarkdown() : mode === 'yaml' ? buildYaml() : buildOneLiner();
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    setCopiedMode(mode);
    setTimeout(() => setCopiedMode(null), 1800);
  };

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/55 backdrop-blur-[2px] flex justify-end"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Workflow Config Summary"
    >
      <aside
        className="w-full sm:w-[440px] max-w-[100vw] h-full bg-[#0d111a] border-l border-slate-800 shadow-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 py-3.5 border-b border-slate-800 flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-xl bg-cyan-500/15 border border-cyan-400/35 flex items-center justify-center shrink-0">
              <ClipboardList className="w-4 h-4 text-cyan-300" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-slate-100 truncate">{t('recipe.title')}</h2>
              <p className="text-[11px] text-slate-400 truncate">
                {workflowName} · <span className="uppercase font-mono text-cyan-300">{modality}</span> ·{' '}
                {workflowNodes.length} nodes
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer"
            aria-label="Close Workflow Summary"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* 1-Click Share / Copy Bar */}
        <div className="px-4 py-2.5 border-b border-slate-800/80 bg-slate-950/60 space-y-2 shrink-0">
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => handleCopy('md')}
              className="flex-1 min-w-[110px] inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-indigo-600/25 hover:bg-indigo-600/40 border border-indigo-500/45 text-[11px] font-semibold text-indigo-100 cursor-pointer"
            >
              {copiedMode === 'md' ? <Check className="w-3.5 h-3.5 text-emerald-300" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedMode === 'md' ? t('recipe.copied_md') : t('recipe.copy_md')}</span>
            </button>
            <button
              type="button"
              onClick={() => handleCopy('yaml')}
              className="inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-semibold text-slate-200 cursor-pointer"
            >
              {copiedMode === 'yaml' ? <Check className="w-3.5 h-3.5 text-emerald-300" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedMode === 'yaml' ? 'Copied!' : 'YAML'}</span>
            </button>
            <button
              type="button"
              onClick={() => handleCopy('oneline')}
              className="inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-semibold text-slate-200 cursor-pointer"
            >
              {copiedMode === 'oneline' ? <Check className="w-3.5 h-3.5 text-emerald-300" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedMode === 'oneline' ? 'Copied!' : '1-Line'}</span>
            </button>
          </div>

          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t('recipe.search')}
              className="w-full pl-8 pr-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500/60"
            />
          </div>
        </div>

        {/* Grouped Config List */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {grouped.length === 0 ? (
            <div className="py-10 text-center text-xs text-slate-500">
              {t('recipe.no_matches')}
            </div>
          ) : (
            grouped.map(([stageLabel, stageNodes]) => (
              <section key={stageLabel} className="space-y-2">
                <div className="flex items-center gap-1.5 text-[10.5px] font-bold uppercase tracking-wider text-slate-400">
                  <SlidersHorizontal className="w-3 h-3 text-cyan-400" />
                  <span>{stageLabel}</span>
                </div>

                {stageNodes.map((node) => {
                  const entries = Object.entries(node.params).filter(([, v]) => formatParamValue(v) !== '—');
                  return (
                    <div
                      key={node.id}
                      className={`p-3 rounded-xl border transition-colors ${
                        node.bypassed
                          ? 'bg-slate-950/50 border-fuchsia-500/35 border-dashed opacity-70'
                          : 'bg-slate-900/80 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 mb-2">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="text-xs font-semibold text-slate-100 truncate">{node.label}</span>
                          {node.bypassed && (
                            <span className="px-1.5 py-0.5 rounded bg-fuchsia-500/20 text-fuchsia-300 text-[9px] font-mono uppercase shrink-0">
                              {t('recipe.bypassed')}
                            </span>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            onFocusNode(node.id);
                            onClose();
                          }}
                          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-slate-800 hover:bg-indigo-600/30 text-[10px] text-slate-300 hover:text-indigo-200 cursor-pointer shrink-0"
                          title="Select & inspect this node on canvas"
                        >
                          <Crosshair className="w-3 h-3" />
                          <span>{t('recipe.focus')}</span>
                        </button>
                      </div>

                      {entries.length === 0 ? (
                        <div className="text-[11px] text-slate-500 italic">{t('recipe.default_params')}</div>
                      ) : (
                        <dl className="grid grid-cols-1 gap-1 text-[11px]">
                          {entries.map(([k, v]) => {
                            const val = formatParamValue(v);
                            return (
                              <div
                                key={k}
                                className="flex items-baseline justify-between gap-3 py-0.5 border-b border-slate-800/50 last:border-b-0"
                              >
                                <dt className="text-slate-400 font-mono shrink-0">{k}</dt>
                                <dd
                                  className="text-slate-100 font-mono text-right truncate max-w-[230px]"
                                  title={val}
                                >
                                  {val}
                                </dd>
                              </div>
                            );
                          })}
                        </dl>
                      )}
                    </div>
                  );
                })}
              </section>
            ))
          )}
        </div>
      </aside>
    </div>
  );
}
