import { ChevronDown, ChevronRight, Info, PanelLeftClose, PanelLeftOpen, Plus, Search } from 'lucide-react';
import { useState } from 'react';
import { useI18n } from '../i18n';
import type { NodeSpec } from '../types/graph';
import { NodeArtwork } from './NodeArtwork';

const CATEGORY_ORDER: NodeSpec['category'][] = [
  'Data',
  'Image · Dimension',
  'Image · Adjust',
  'Image · Filter',
  'Image · Channels',
  'Image · Compose',
  'Dataset',
  'Captions',
  'AI Loop',
  'Encoders',
  'Models',
  'Model Architect',
  'Model Tools',
  'Compute',
  'Training',
  'Observability',
];

interface NodePaletteProps {
  specs: NodeSpec[];
  open?: boolean;
  onToggleOpen?: () => void;
  onAddNode: (spec: NodeSpec) => void;
}

export function NodePalette({ specs, open = true, onToggleOpen, onAddNode }: NodePaletteProps) {
  const { t, tNodeTitle, tNodeDesc, tCategory } = useI18n();
  const [query, setQuery] = useState('');
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  const [hoveredSpec, setHoveredSpec] = useState<NodeSpec | null>(null);

  if (!open) {
    return (
      <button
        type="button"
        onClick={onToggleOpen}
        className="fixed md:absolute top-16 md:top-3 left-3 z-30 flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-[#0d111a]/95 hover:bg-slate-800 border border-slate-700/80 text-xs font-semibold text-slate-200 shadow-xl backdrop-blur-md cursor-pointer transition-colors"
        title={t('menu.show_modular_blocks')}
        aria-label={t('menu.show_modular_blocks')}
      >
        <PanelLeftOpen className="w-3.5 h-3.5 text-indigo-400" />
        <span>{t('palette.title')}</span>
      </button>
    );
  }

  const q = query.trim().toLowerCase();
  const filtered = q
    ? specs.filter(
        (s) =>
          s.title.toLowerCase().includes(q) ||
          tNodeTitle(s.type, s.title).toLowerCase().includes(q) ||
          s.category.toLowerCase().includes(q) ||
          tCategory(s.category).toLowerCase().includes(q) ||
          s.description.toLowerCase().includes(q) ||
          tNodeDesc(s.type, s.description).toLowerCase().includes(q)
      )
    : specs;

  const grouped = CATEGORY_ORDER.map((category) => ({
    category,
    items: filtered.filter((s) => s.category === category),
  })).filter((g) => g.items.length > 0);

  return (
    <aside className="hidden md:flex w-52 lg:w-64 xl:w-68 shrink-0 bg-[#0d111a]/95 border-r border-slate-800/80 flex-col overflow-hidden">
      {/* Header + Search */}
      <div className="p-3 border-b border-slate-800/80 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300 truncate">
            {t('palette.title')}
          </h2>
          <div className="flex items-center gap-1.5 shrink-0">
            <span className="text-[10px] font-mono text-slate-500">{specs.length}</span>
            {onToggleOpen && (
              <button
                type="button"
                onClick={onToggleOpen}
                className="p-1 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
                title={t('menu.hide_modular_blocks')}
                aria-label={t('menu.hide_modular_blocks')}
              >
                <PanelLeftClose className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>

        <div className="relative">
          <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t('palette.search')}
            className="w-full pl-8 pr-2.5 py-1.5 rounded-lg bg-slate-900/90 border border-slate-800 text-xs text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-indigo-500"
          />
        </div>
      </div>

      {/* Categorized List */}
      <div className="flex-1 overflow-y-auto p-2.5 space-y-2.5">
        {grouped.map((group) => {
          const isCollapsed = Boolean(collapsed[group.category]) && !q;
          return (
            <div key={group.category}>
              <button
                onClick={() =>
                  setCollapsed((prev) => ({ ...prev, [group.category]: !prev[group.category] }))
                }
                className="w-full flex items-center justify-between px-1.5 py-1 rounded-md hover:bg-slate-900/70 text-[10px] font-semibold uppercase tracking-widest text-slate-400 cursor-pointer"
              >
                <span className="flex items-center gap-1">
                  {isCollapsed ? <ChevronRight className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                  {tCategory(group.category)}
                </span>
                <span className="text-slate-600 font-mono">{group.items.length}</span>
              </button>

              {!isCollapsed && (
                <div className="mt-1 space-y-1.5">
                  {group.items.map((spec) => (
                    <div
                      key={spec.type}
                      draggable
                      onMouseEnter={() => setHoveredSpec(spec)}
                      onDragStart={(e) => {
                        e.dataTransfer.setData('application/latentflow-node', spec.type);
                        e.dataTransfer.effectAllowed = 'move';
                      }}
                      onClick={() => onAddNode(spec)}
                      className="group flex items-center gap-2.5 px-2.5 py-2 rounded-xl bg-slate-900/70 hover:bg-slate-800/90 border border-slate-800/90 hover:border-slate-600/80 cursor-grab active:cursor-grabbing transition-all"
                    >
                      <NodeArtwork type={spec.type} accent={spec.accent} size={30} />
                      <div className="min-w-0 flex-1">
                        <div className="text-xs font-medium text-slate-200 truncate">
                          {tNodeTitle(spec.type, spec.title)}
                        </div>
                        <div className="text-[10px] text-slate-500 truncate">
                          {spec.inputs.length} in · {spec.outputs.length} out
                        </div>
                      </div>
                      <Plus className="w-3.5 h-3.5 text-slate-600 group-hover:text-slate-300 transition-colors" />
                    </div>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Contextual Info Card at bottom of Palette */}
      <div className="p-3 border-t border-slate-800/80 bg-slate-950/60 min-h-[76px]">
        {hoveredSpec ? (
          <div className="space-y-1">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
              <Info className="w-3 h-3 text-indigo-400 shrink-0" />
              <span className="truncate">{tNodeTitle(hoveredSpec.type, hoveredSpec.title)}</span>
            </div>
            <p className="text-[10px] leading-relaxed text-slate-400 line-clamp-3">
              {tNodeDesc(hoveredSpec.type, hoveredSpec.description)}
            </p>
          </div>
        ) : (
          <p className="text-[10px] text-slate-500 leading-relaxed">
            {t('palette.hint')}
          </p>
        )}
      </div>
    </aside>
  );
}
