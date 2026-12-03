import { ArrowRight, Bookmark, Download, Film, Image as ImageIcon, Info, Layers, Music, Plus, Search, Sparkles, Trash2, X } from 'lucide-react';
import AvailabilityBadge from './AvailabilityBadge';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { useI18n } from '../i18n';
import type { WorkflowTemplateDef } from '../types/graph';
import { exportSavedWorkflow, type SavedWorkflowItem } from './SavedWorkflowsModal';

const CHIP = 'h-5 inline-flex items-center whitespace-nowrap px-2 rounded-md border text-[9.5px]';
const squash = (text: string) => text.toLowerCase().replace(/[^a-z0-9]/g, '');
/** A footer tag that only says again what a chip above already says. */
const repeats = (tag: string, shown: string[]) => shown.some((other) => other && squash(other).startsWith(squash(tag)));

function TemplateDescription({ text, compact = false }: { text: string; compact?: boolean }) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useState(false);
  return (
    <div className="flex items-start gap-2">
      <p className={`min-w-0 flex-1 whitespace-pre-line break-words text-xs leading-relaxed text-slate-400 ${expanded ? '' : compact ? 'line-clamp-2' : 'line-clamp-3'}`}>
        {text}
      </p>
      <button
        type="button"
        aria-label={t('templates.full_description')}
        title={t('templates.full_description')}
        aria-expanded={expanded}
        className="shrink-0 rounded p-1 text-slate-400 hover:text-white focus-visible:outline focus-visible:outline-indigo-400"
        onClick={(event) => {
          event.stopPropagation();
          setExpanded((value) => !value);
        }}
      >
        <Info size={15} aria-hidden="true" />
      </button>
    </div>
  );
}

interface TemplateGalleryProps {
  open: boolean;
  templates: WorkflowTemplateDef[];
  activeTemplateId: string;
  onSelect: (template: WorkflowTemplateDef) => void;
  onSelectSaved?: (wf: SavedWorkflowItem, inNewTab: boolean) => void;
  onClose: () => void;
}

type ModalityBucket = 'all' | 'saved' | 'image' | 'video' | 'audio' | 'other';

const FAMILY_ACCENTS: Record<string, string> = {
  'MiniMax-H3': '#fb923c',
  'MOSS-Image': '#f472b6',
  'Qwen-Image-2.1': '#a78bfa',
  'FLUX.2 Klein': '#38bdf8',
  'LTX-2.5': '#22d3ee',
  'Dataset Forge': '#10b981',
  Universal: '#818cf8',
};

const MODALITY_META: Record<
  Exclude<ModalityBucket, 'all' | 'saved'>,
  { label: string; color: string; bg: string; border: string; icon: typeof ImageIcon }
> = {
  image: {
    label: 'Image',
    color: '#38bdf8',
    bg: 'rgba(56, 189, 248, 0.14)',
    border: 'rgba(56, 189, 248, 0.4)',
    icon: ImageIcon,
  },
  video: {
    label: 'Video',
    color: '#c084fc',
    bg: 'rgba(192, 132, 252, 0.14)',
    border: 'rgba(192, 132, 252, 0.4)',
    icon: Film,
  },
  audio: {
    label: 'Audio',
    color: '#fbbf24',
    bg: 'rgba(251, 191, 36, 0.14)',
    border: 'rgba(251, 191, 36, 0.4)',
    icon: Music,
  },
  other: {
    label: 'Other',
    color: '#34d399',
    bg: 'rgba(52, 211, 153, 0.14)',
    border: 'rgba(52, 211, 153, 0.4)',
    icon: Layers,
  },
};

function classifyModality(tpl: WorkflowTemplateDef): Exclude<ModalityBucket, 'all' | 'saved'> {
  const m = (tpl.modality || '').toLowerCase();
  const text = `${tpl.name} ${tpl.description || ''} ${(tpl.tags || []).join(' ')}`.toLowerCase();
  if (m === 'audio' || text.includes('audio-only') || text.includes('musicgen') || text.includes('tts')) {
    return 'audio';
  }
  if (m === 'video') return 'video';
  if (m === 'image') return 'image';
  return 'other';
}

export function TemplateGallery({
  open,
  templates,
  activeTemplateId,
  onSelect,
  onSelectSaved,
  onClose,
}: TemplateGalleryProps) {
  const { t, tTemplateName, tTemplateDesc, tTemplateBadge } = useI18n();
  const [modalityTab, setModalityTab] = useState<ModalityBucket>('all');
  const [familyFilter, setFamilyFilter] = useState<string>('All');
  const [searchQuery, setSearchQuery] = useState('');
  const [savedWorkflows, setSavedWorkflows] = useState<SavedWorkflowItem[]>([]);
  const [confirmDeleteSaved, setConfirmDeleteSaved] = useState<string | null>(null);

  const fetchSavedWorkflows = useCallback(() => {
    fetch('/api/workflows/saved')
      .then((r) => (r.ok ? r.json() : []))
      .then((list) => {
        if (Array.isArray(list)) setSavedWorkflows(list);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (open) {
      setConfirmDeleteSaved(null);
      fetchSavedWorkflows();
    }
  }, [open, fetchSavedWorkflows]);

  const getFamily = (t: WorkflowTemplateDef) => t.model_family || t.family || 'Other';

  const modalityCounts = useMemo(() => {
    const counts: Record<ModalityBucket, number> = {
      all: templates.length,
      saved: savedWorkflows.length,
      image: 0,
      video: 0,
      audio: 0,
      other: 0,
    };
    for (const t of templates) {
      const b = classifyModality(t);
      counts[b] += 1;
      // Video + Audio templates (e.g., FL2VA / Ref2VA) also surface when browsing Audio
      if (b === 'video' && (t.name.toLowerCase().includes('va') || (t.description || '').toLowerCase().includes('audio'))) {
        counts.audio += 1;
      }
    }
    return counts;
  }, [templates, savedWorkflows.length]);

  const filteredSaved = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return savedWorkflows;
    return savedWorkflows.filter(
      (w) =>
        w.name.toLowerCase().includes(q) ||
        w.description.toLowerCase().includes(q) ||
        w.modality.toLowerCase().includes(q)
    );
  }, [savedWorkflows, searchQuery]);

  const families = useMemo(
    () => ['All', ...Array.from(new Set(templates.map(getFamily)))],
    [templates],
  );

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return templates.filter((t) => {
      const bucket = classifyModality(t);
      if (modalityTab === 'audio') {
        const hasAudio =
          bucket === 'audio' ||
          (bucket === 'video' &&
            (t.name.toLowerCase().includes('va') || (t.description || '').toLowerCase().includes('audio')));
        if (!hasAudio) return false;
      } else if (modalityTab !== 'all' && bucket !== modalityTab) {
        return false;
      }
      if (familyFilter !== 'All' && getFamily(t) !== familyFilter) return false;
      if (q) {
        const locName = tTemplateName(t.id, t.name);
        const locDesc = tTemplateDesc(t.id, t.description || t.tagline || '');
        const locBadge = t.badge ? tTemplateBadge(t.id, t.badge) : '';
        const hay = `${t.name} ${locName} ${t.description || ''} ${locDesc} ${t.tagline || ''} ${getFamily(t)} ${t.badge || ''} ${locBadge} ${(t.tags || []).join(' ')} ${t.nodes.map((n) => n.type).join(' ')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [templates, modalityTab, familyFilter, searchQuery, tTemplateName, tTemplateDesc, tTemplateBadge]);

  if (!open) return null;

  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-md flex items-center justify-center p-3 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-label={t('tpl.hub_title')}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-5xl max-h-[88vh] rounded-3xl bg-[#0b0f1a]/98 border border-slate-700/60 shadow-[0_24px_80px_rgba(0,0,0,0.85)] flex flex-col overflow-hidden"
      >
        {/* Header */}
        <div className="px-5 sm:px-6 py-4 border-b border-slate-800/80 flex items-center justify-between gap-3 bg-gradient-to-r from-indigo-950/40 via-[#0b0f1a] to-cyan-950/30">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-2xl bg-gradient-to-br from-indigo-500/30 to-cyan-500/20 border border-indigo-400/30 flex items-center justify-center text-indigo-300 shadow-inner shrink-0">
              <Sparkles className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold tracking-tight text-white truncate">{t('templates.title')}</h2>
              <p className="text-xs text-slate-400 truncate">
                {t('templates.subtitle')}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-xl text-slate-400 hover:text-white hover:bg-slate-800/80 transition-colors cursor-pointer shrink-0"
            aria-label={t('tpl.close')}
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Search + Modality Tabs + Family Filter */}
        <div className="px-5 sm:px-6 py-3 border-b border-slate-800/70 space-y-2.5 bg-slate-950/50">
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2.5">
            {/* Search Input */}
            <div className="relative flex-1">
              <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder={t('templates.search')}
                className="w-full pl-9 pr-8 py-1.5 rounded-xl bg-slate-900 border border-slate-800 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-400/70"
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => setSearchQuery('')}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>

            {/* Modality Category Tabs */}
            <div className="flex items-center gap-1 p-1 rounded-xl bg-slate-900/90 border border-slate-800 overflow-x-auto shrink-0">
              {(
                [
                  { id: 'all', label: t('templates.mod.all'), icon: Sparkles },
                  { id: 'saved', label: t('tpl.my_saved'), icon: Bookmark },
                  { id: 'image', label: t('templates.mod.image'), icon: ImageIcon },
                  { id: 'video', label: t('templates.mod.video'), icon: Film },
                  { id: 'audio', label: t('templates.mod.audio'), icon: Music },
                  { id: 'other', label: t('templates.mod.other'), icon: Layers },
                ] as const
              ).map((tab) => {
                const Icon = tab.icon;
                const active = modalityTab === tab.id;
                const count = modalityCounts[tab.id];
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setModalityTab(tab.id)}
                    className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-semibold whitespace-nowrap transition-all cursor-pointer ${
                      active
                        ? tab.id === 'saved'
                          ? 'bg-emerald-600 text-white shadow-sm'
                          : 'bg-indigo-600 text-white shadow-sm'
                        : tab.id === 'saved'
                          ? 'text-emerald-300 hover:text-emerald-100 hover:bg-emerald-500/15'
                          : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/70'
                    }`}
                  >
                    <Icon className="w-3 h-3 shrink-0" />
                    <span>{tab.label}</span>
                    <span
                      className={`text-[10px] font-mono px-1 rounded ${
                        active ? 'bg-white/20 text-white' : 'bg-slate-800 text-slate-400'
                      }`}
                    >
                      {count}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Model Family Pills */}
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 mr-1">
              {t('templates.family')}
            </span>
            {families.map((fam) => {
              const active = familyFilter === fam;
              const dot = FAMILY_ACCENTS[fam];
              return (
                <button
                  key={fam}
                  type="button"
                  onClick={() => setFamilyFilter(fam)}
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-medium whitespace-nowrap transition-all cursor-pointer ${
                    active
                      ? 'bg-indigo-600/25 text-indigo-100 border border-indigo-400/50'
                      : 'bg-slate-900/80 text-slate-400 hover:text-slate-100 border border-slate-800 hover:border-slate-700'
                  }`}
                >
                  {dot && (
                    <span
                      className="w-1.5 h-1.5 rounded-full shrink-0"
                      style={{ backgroundColor: active ? '#ffffff' : dot }}
                    />
                  )}
                  <span>{fam === 'All' ? t('tpl.family_all') : fam}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Cards Grid */}
        <div className="flex-1 min-h-0 overflow-y-auto p-5 sm:p-6">
          {modalityTab === 'saved' ? (
            filteredSaved.length === 0 ? (
              <div className="py-16 text-center space-y-2">
                <Bookmark className="w-8 h-8 text-emerald-400/50 mx-auto" />
                <div className="text-sm font-semibold text-slate-300">
                  {savedWorkflows.length === 0
                    ? t('tpl.no_saved')
                    : t('fm.no_match').replace('{query}', searchQuery)}
                </div>
                <p className="text-xs text-slate-500">
                  Press <strong className="text-slate-300">Ctrl+S</strong> or click the green <strong className="text-emerald-300">Save</strong> icon in the top bar to save any workflow with a custom name.
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 auto-rows-max">
                {filteredSaved.map((wf) => (
                  <div
                    key={wf.id}
                    className="group p-4 rounded-2xl border border-emerald-500/30 bg-slate-900/75 hover:bg-slate-800/80 transition-all flex flex-col justify-between gap-3"
                  >
                    <div className="space-y-1.5">
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0">
                          <Bookmark className="w-4 h-4 text-emerald-400 shrink-0" />
                          <h3 className="text-sm font-bold text-white truncate">{wf.name}</h3>
                        </div>
                        <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/35 text-[10px] font-mono uppercase text-emerald-300 shrink-0">
                          {wf.modality}
                        </span>
                      </div>
                      {wf.description && (
                        <TemplateDescription text={wf.description} compact />
                      )}
                      <div className="text-[10.5px] font-mono text-slate-500">
                        {wf.node_count} nodes · {wf.edge_count} links · {wf.filename}
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2 pt-2 border-t border-slate-800/80">
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            onSelectSaved?.(wf, false);
                            onClose();
                          }}
                          className="inline-flex items-center gap-1 px-3 py-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white cursor-pointer"
                        >
                          <span>{t('saved.open')}</span>
                          <ArrowRight className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            onSelectSaved?.(wf, true);
                            onClose();
                          }}
                          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-slate-200 cursor-pointer"
                        >
                          <Plus className="w-3.5 h-3.5" />
                          <span>{t('saved.new_tab')}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => exportSavedWorkflow(wf)}
                          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-cyan-200 cursor-pointer"
                          title={t('saved.export_tip')}
                        >
                          <Download className="w-3.5 h-3.5" />
                          <span>{t('saved.export')}</span>
                        </button>
                      </div>
                      {confirmDeleteSaved === wf.id ? (
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={async () => {
                              await fetch(`/api/workflows/saved/${encodeURIComponent(wf.id)}`, { method: 'DELETE' });
                              setConfirmDeleteSaved(null);
                              fetchSavedWorkflows();
                            }}
                            className="px-2 py-1 rounded-lg bg-rose-600 hover:bg-rose-500 text-[11px] font-semibold text-white cursor-pointer"
                          >
                            {t('fm.delete')}
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteSaved(null)}
                            className="px-2 py-1 rounded-lg bg-slate-800 text-[11px] text-slate-300 cursor-pointer"
                          >
                            {t('fm.no')}
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteSaved(wf.id)}
                          className="p-1.5 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                          title={t('tpl.delete_saved')}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )
          ) : filtered.length === 0 ? (
            <div className="py-16 text-center space-y-2">
              <div className="text-sm font-semibold text-slate-300">{t('templates.empty')}</div>
              <button
                type="button"
                onClick={() => {
                  setSearchQuery('');
                  setModalityTab('all');
                  setFamilyFilter('All');
                }}
                className="mt-2 px-3 py-1.5 rounded-lg bg-indigo-600/25 hover:bg-indigo-600/40 border border-indigo-500/40 text-xs font-semibold text-indigo-200 cursor-pointer"
              >
                {t('templates.reset')}
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 auto-rows-max">
              {filtered.map((tpl) => {
                const isActive = tpl.id === activeTemplateId;
                const fam = getFamily(tpl);
                const accent = FAMILY_ACCENTS[fam] || '#818cf8';
                const modBucket = classifyModality(tpl);
                const modMeta = MODALITY_META[modBucket];
                const ModIcon = modMeta.icon;
                const modLabel = t(`tpl.mod_${modBucket}`);
                const locName = tTemplateName(tpl.id, tpl.name);
                const desc = tTemplateDesc(tpl.id, tpl.description || tpl.tagline || '');
                const locBadge = tpl.badge ? tTemplateBadge(tpl.id, tpl.badge) : '';
                const cardTags =
                  tpl.tags && tpl.tags.length > 0
                    ? tpl.tags
                    : [fam, ...(tpl.vram ? [tpl.vram.split('(')[0].trim()] : [])];
                return (
                  <div
                    key={tpl.id}
                    onClick={() => {
                      onSelect(tpl);
                      onClose();
                    }}
                    className={`group relative rounded-2xl border transition-all duration-200 cursor-pointer flex flex-col justify-between overflow-hidden min-h-[162px] ${
                      isActive
                        ? 'bg-[#12182b] border-indigo-400/70 shadow-lg shadow-indigo-500/10'
                        : 'bg-[#0f1422]/90 border-slate-800/90 hover:border-slate-600/90 hover:bg-[#131a2c] hover:-translate-y-0.5'
                    }`}
                  >
                    {/* Top Accent Glow Strip */}
                    <div
                      className="h-1 w-full opacity-80 group-hover:opacity-100 transition-opacity"
                      style={{
                        background: `linear-gradient(90deg, ${modMeta.color} 0%, ${accent}55 100%)`,
                      }}
                    />

                    <div className="p-4 flex-1 flex flex-col justify-between gap-3">
                      <div className="space-y-2">
                        {/* title and state share the first line; what the workflow is for sits on its own line below */}
                        <div className="flex items-start justify-between gap-2.5">
                          <div className="flex items-start gap-2.5 min-w-0">
                            <div
                              className="w-7 h-7 rounded-xl flex items-center justify-center shrink-0 border"
                              style={{
                                backgroundColor: modMeta.bg,
                                borderColor: modMeta.border,
                                color: modMeta.color,
                              }}
                            >
                              <ModIcon className="w-3.5 h-3.5" />
                            </div>
                            <h3 className="min-h-7 flex items-center text-[13px] font-semibold text-slate-100 group-hover:text-white leading-snug">
                              {locName}
                            </h3>
                          </div>
                          <div className="h-7 flex items-center shrink-0">
                            <AvailabilityBadge availability={tpl.availability} />
                          </div>
                        </div>

                        <div className="lf-card-meta flex flex-wrap items-center gap-1.5">
                          <span
                            className={`${CHIP} font-mono font-bold uppercase`}
                            style={{ backgroundColor: modMeta.bg, borderColor: modMeta.border, color: modMeta.color }}
                          >
                            {modLabel}
                          </span>
                          {(tpl.model_tags ?? []).map((model) => (
                            <span key={model} title={t('tpl.base_model_hint')} className={`lf-model-tag ${CHIP} font-mono font-bold bg-white/10 border-white/25 text-white`}>
                              {model}
                            </span>
                          ))}
                          {locBadge && !(tpl.model_tags ?? []).some((model) => squash(model) === squash(tpl.badge ?? '')) && (
                            <span
                              className={`${CHIP} font-semibold`}
                              style={{ backgroundColor: `${accent}18`, borderColor: `${accent}45`, color: accent }}
                            >
                              {locBadge}
                            </span>
                          )}
                        </div>

                        {desc && <TemplateDescription text={desc} />}
                      </div>

                      <div className="flex items-center justify-between gap-2 pt-2 border-t border-slate-800/70">
                        <div className="flex flex-wrap gap-1.5 min-w-0">
                          {cardTags.filter((tag) => !repeats(tag, [...(tpl.model_tags ?? []), tpl.badge ?? ''])).slice(0, 3).map((tag) => (
                            <span
                              key={tag}
                              className="text-[10px] px-2 py-0.5 rounded-md bg-slate-900/90 border border-slate-800 text-slate-400 truncate max-w-[130px]"
                            >
                              {tag}
                            </span>
                          ))}
                        </div>
                        <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-indigo-300 group-hover:text-indigo-200 shrink-0">
                          <span>{tpl.nodes.length} {t('templates.nodes')}</span>
                          <ArrowRight className="w-3 h-3 group-hover:translate-x-0.5 transition-transform" />
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
