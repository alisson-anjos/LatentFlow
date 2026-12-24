import { Handle, NodeResizer, Position, useReactFlow, useStore, useUpdateNodeInternals, type NodeProps } from '@xyflow/react';
import PreviewGallery, { type GalleryEntry } from './PreviewGallery';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Loader2,
  ShieldCheck,
  SlidersHorizontal,
  XCircle,
} from 'lucide-react';
import { useEffect, useState, type CSSProperties } from 'react';
import { DatasetPreview } from './DatasetPreview';
import type { FlowNodeData } from '../types/graph';
import { useI18n } from '../i18n';
import { NodeArtwork } from './NodeArtwork';
import { PortTooltip } from './PortTooltip';
import { ReactiveNodeCanvas } from './ReactiveNodeCanvas';
import { NoiseDistributionPlot } from './NoiseDistributionPlot';

const EQUIPMENT_IMAGES: Record<string, string> = {
  dataset_loader: '/assets/nodes/dataset_loader.jpg',
  dit_model: '/assets/nodes/dit_model.jpg',
  lora_adapter: '/assets/nodes/lora_adapter.jpg',
  optimizer: '/assets/nodes/optimizer.jpg',
  trainer_engine: '/assets/nodes/trainer_engine.jpg',
  vlm_critic: '/assets/nodes/vlm_critic.jpg',
};

function MiniSparkline({ values, color }: { values: number[]; color: string }) {
  if (values.length < 2) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1e-6);
  const w = 210;
  const h = 38;
  const points = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = h - ((v - min) / span) * (h - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-10 rounded-lg bg-slate-950/80 border border-slate-800/80">
      <polyline
        fill="none"
        stroke={color}
        strokeWidth="2"
        strokeLinejoin="round"
        strokeLinecap="round"
        points={points}
      />
    </svg>
  );
}

export function CustomNode({ id, data, selected }: NodeProps) {
  const updateNodeInternals = useUpdateNodeInternals();
  const nodeData = data as FlowNodeData;
  const {
    spec,
    params,
    customTitle,
    customSize,
    customColor,
    collapsed,
    bypassed,
    isRunning,
    isPulsing,
    draggingPort,
    nodeMetric,
    validation,
    latestLoss,
    lossHistory,
    previewImage,
    targetImage,
    onValidateNode,
    onDismissError,
    onUpdateNodeMeta,
  } = nodeData;

  const [renaming, setRenaming] = useState(false);
  const [pairView, setPairView] = useState('side_by_side');
  // a node that hands media on shows its own output; these draw their picture themselves
  const showsOwnOutput = !['dataset_loader', 'load_image', 'data_preview', 'vae_decoder', 'sample_generator'].includes(spec.type)
    && spec.outputs.some((port) => port.id === 'media');
  const [manualWidth, setManualWidth] = useState<number | null>(null);
  const accent = customColor || spec.accent;
  const { locale, t, tNodeTitle, tPortLabel, tParamLabel, tCategory } = useI18n();
  const samplerBackbone = useStore((state) => {
    if (spec.type !== 'dit_model') return false;
    const outgoing = state.edges.filter((edge) => edge.source === id);
    return outgoing.length > 0 && outgoing.every((edge) =>
      edge.sourceHandle === 'model' && edge.targetHandle === 'model' &&
      (state.nodeLookup.get(edge.target)?.data as FlowNodeData | undefined)?.spec?.type === 'sample_generator');
  });
  // translated labels can wrap, which moves the handles: React Flow has to measure them again
  useEffect(() => {
    updateNodeInternals(id);
  }, [locale, id, updateNodeInternals]);
  // inputs with a cable plugged in, as one string so the node re-renders only when that set changes
  const pluggedInputs = useStore((state) =>
    state.edges.filter((edge) => edge.target === id).map((edge) => edge.targetHandle || '').sort().join('\n'));
  const { deleteElements, getEdges } = useReactFlow();
  const unplug = (handle: string) => {
    void deleteElements({ edges: getEdges().filter((edge) => edge.target === id && (edge.targetHandle || '') === handle) });
  };
  const requiresSamplerVae = useStore((state) => {
    if (spec.type !== 'sample_generator') return false;
    const wire = state.edges.find((edge) => edge.target === id && edge.targetHandle === 'model');
    const source = wire && state.nodeLookup.get(wire.source)?.data as FlowNodeData | undefined;
    if (source?.spec?.type !== 'dit_model' || source.params.model_source !== 'local_safetensors_or_folder'
      || !/\.safetensors$/i.test(String(source.params.local_model_path || '').trim())) return false;
    return !state.nodes.some((node) => {
      const trainer = node.data as FlowNodeData;
      return trainer.spec?.type === 'trainer_engine' && !trainer.bypassed;
    });
  });
  const probeEntries = spec.type === 'data_preview' && Array.isArray(nodeMetric?.details?.gallery)
    ? nodeMetric.details.gallery as GalleryEntry[]
    : spec.type === 'data_preview' && nodeMetric?.details?.kind === 'media' && nodeMetric.preview_image
      ? [{ name: String(nodeMetric.details.shape || ''), src: nodeMetric.preview_image, kind: 'image' }]
      : [];
  const probeTotal = Number(nodeMetric?.details?.total || probeEntries.length);
  const displayTitle = customTitle?.trim() || tNodeTitle(spec.type, spec.title);
  const equipmentImg = EQUIPMENT_IMAGES[spec.type];

  // Ultra-compact Reroute junction pill (ComfyUI / Blender style)
  if (spec.type === 'reroute') {
    const isInCompat = draggingPort?.handleType === 'source';
    const isOutCompat = draggingPort?.handleType === 'target';
    return (
      <div
        style={{
          '--node-accent': accent,
          borderColor: selected ? '#818cf8' : `${accent}99`,
          boxShadow: isPulsing ? `0 0 18px 2px ${accent}` : '0 4px 14px rgba(0,0,0,0.6)',
        } as CSSProperties}
        className={`relative w-[62px] h-[28px] rounded-full bg-[#0e131e]/95 border-2 flex items-center justify-center transition-all ${
          selected ? 'ring-2 ring-indigo-500/40' : ''
        }`}
        title={displayTitle}
      >
        <PortTooltip port={spec.inputs[0]} direction="input" dragging={Boolean(draggingPort)}>
          <Handle
            type="target"
            position={Position.Left}
            id="in"
            style={{
              background: accent,
              border: isInCompat ? '2.5px solid #ffffff' : '2px solid #090b10',
              width: 14,
              height: 14,
              left: -8,
              boxShadow: isInCompat ? `0 0 14px 3px ${accent}` : 'none',
            }}
          />
        </PortTooltip>
        <span
          className={`w-2 h-2 rounded-full ${isRunning ? 'animate-pulse' : ''}`}
          style={{ backgroundColor: accent }}
        />
        <PortTooltip port={spec.outputs[0]} direction="output" dragging={Boolean(draggingPort)}>
          <Handle
            type="source"
            position={Position.Right}
            id="out"
            style={{
              background: accent,
              border: isOutCompat ? '2.5px solid #ffffff' : '2px solid #090b10',
              width: 14,
              height: 14,
              right: -8,
              boxShadow: isOutCompat ? `0 0 14px 3px ${accent}` : 'none',
            }}
          />
        </PortTooltip>
      </div>
    );
  }

  const summaryPills = spec.params
    .filter((p) => {
      if (p.visible_when) {
        return Object.entries(p.visible_when).every(([k, allowed]) =>
          allowed.includes(params[k] ?? spec.params.find((x) => x.name === k)?.default)
        );
      }
      return true;
    })
    .filter((p) => p.kind !== 'code' && p.kind !== 'boolean')
    .slice(0, 3);

  const canValidate = ['dataset_loader', 'custom_loss', 'dit_model', 'gpu_device'].includes(spec.type);

  return (
    <div
      style={
        {
          '--node-accent': accent,
          width: collapsed ? 244 : (manualWidth ?? customSize?.width ?? 276),
        } as CSSProperties
      }
      className={`min-h-full h-auto flex flex-col rounded-2xl bg-[#0e131e]/95 backdrop-blur-xl border transition-all duration-200 shadow-2xl overflow-visible relative ${
        bypassed
          ? 'opacity-45 border-dashed border-fuchsia-400/75 saturate-50'
          : validation?.status === 'error'
          ? 'border-rose-500 ring-2 ring-rose-500/50 shadow-rose-500/25'
          : validation?.status === 'warning'
            ? 'border-amber-400 ring-2 ring-amber-400/35'
            : isPulsing
              ? 'node-active-glow border-white/50 scale-[1.015]'
              : selected
                ? 'border-indigo-400/90 ring-2 ring-indigo-500/35'
                : 'border-slate-700/60 hover:border-slate-500/80'
      }`}
    >
      <NodeResizer
        isVisible={Boolean(selected && !collapsed)}
        minWidth={268}
        maxWidth={640}
        minHeight={240}
        onResize={(_evt, p) => {
          setManualWidth(Math.round(p.width));
          updateNodeInternals(id);
        }}
        onResizeEnd={(_evt, p) => {
          onUpdateNodeMeta?.(id, { customSize: { width: Math.round(p.width), height: Math.round(p.height) } });
          setManualWidth(null);
          updateNodeInternals(id);
        }}
        lineStyle={{ borderColor: `${accent}88`, borderWidth: 1 }}
        handleStyle={{
          width: 9,
          height: 9,
          borderRadius: 3,
          backgroundColor: accent,
          border: '1.5px solid #090b10',
        }}
      />
      {/* Top Status Bar (Rename + Minimize + Validation LED) */}
      <div
        className="flex items-center justify-between gap-1.5 px-3 py-2 border-b border-slate-800/80 rounded-t-2xl"
        style={{
          background: `linear-gradient(135deg, ${accent}22 0%, rgba(10,14,24,0.85) 100%)`,
        }}
      >
        <div className="flex items-center gap-2 min-w-0 flex-1">
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${isRunning && !bypassed ? 'animate-pulse' : ''}`}
            style={{ backgroundColor: bypassed ? '#e879f9' : accent, boxShadow: `0 0 8px ${bypassed ? '#e879f9' : accent}` }}
          />
          {bypassed && (
            <span className="px-1 py-0.5 rounded bg-fuchsia-500/25 border border-fuchsia-400/50 text-[8.5px] font-mono font-bold uppercase tracking-wider text-fuchsia-200 shrink-0">
              Bypass
            </span>
          )}
          {renaming ? (
            <input
              autoFocus
              type="text"
              defaultValue={displayTitle}
              onBlur={(e) => {
                onUpdateNodeMeta?.(id, { customTitle: e.target.value.trim() });
                setRenaming(false);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  onUpdateNodeMeta?.(id, { customTitle: (e.target as HTMLInputElement).value.trim() });
                  setRenaming(false);
                } else if (e.key === 'Escape') {
                  setRenaming(false);
                }
              }}
              className="nodrag w-full bg-slate-950 border border-indigo-400 rounded px-1.5 py-0.5 text-xs font-semibold text-white focus:outline-none"
            />
          ) : (
            <span
              onDoubleClick={(e) => {
                e.stopPropagation();
                setRenaming(true);
              }}
              className="text-xs font-semibold text-slate-100 truncate cursor-text"
              title="Double-click to rename"
            >
              {displayTitle}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 shrink-0 nodrag">
          {validation?.status === 'valid' && (
            <span title={validation.message} className="text-emerald-400">
              <CheckCircle2 className="w-3.5 h-3.5" />
            </span>
          )}
          {validation?.status === 'warning' && (
            <span title={validation.message} className="text-amber-400">
              <AlertTriangle className="w-3.5 h-3.5" />
            </span>
          )}
          {validation?.status === 'error' && (
            <span title={validation.message} className="text-rose-400">
              <XCircle className="w-3.5 h-3.5" />
            </span>
          )}
          {validation?.status === 'checking' && (
            <Loader2 className="w-3.5 h-3.5 text-sky-400 animate-spin" />
          )}

          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onUpdateNodeMeta?.(id, { collapsed: !collapsed });
            }}
            className="p-0.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800/80 transition-colors cursor-pointer"
            title={collapsed ? 'Expand equipment view' : 'Minimize node'}
          >
            {collapsed ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {validation?.status === 'error' && !canValidate && !collapsed && (
        <div role="alert" title={validation.message}
          className="flex items-start gap-1.5 px-3 py-2 text-[11px] leading-snug text-rose-200 bg-rose-950/60 break-words">
          <span className="min-w-0 flex-1 line-clamp-3">{validation.message}</span>
          {onDismissError && (
            <button
              type="button"
              aria-label="Dismiss error"
              title="Dismiss error"
              onClick={(e) => {
                e.stopPropagation();
                onDismissError(id);
              }}
              className="nodrag shrink-0 -mr-1 -mt-0.5 rounded px-1 text-rose-300/80 hover:text-white hover:bg-rose-900/70 transition-colors cursor-pointer leading-none"
            >
              ×
            </button>
          )}
        </div>
      )}

      {/* Equipment Visual Showcase (Hidden when minimized) */}
      {!collapsed && (
        <div
          className={`lf-node-artwork relative h-28 shrink-0 bg-[#0b0f19] overflow-hidden flex items-center justify-center border-b border-slate-800/80 ${
            !equipmentImg && nodeMetric && spec.type !== 'data_preview' ? 'pb-5' : ''
          }`}
        >
          {(data as FlowNodeData & { nodeVisualMode?: string }).nodeVisualMode === 'reactive_3d' ? (
            <ReactiveNodeCanvas
              nodeType={spec.type}
              accent={accent}
              isCore={Boolean(equipmentImg)}
              isPulsing={Boolean(isPulsing)}
              isRunning={Boolean(isRunning)}
            />
          ) : equipmentImg ? (
            <img
              src={equipmentImg}
              alt={displayTitle}
              draggable={false}
              className={`w-full h-full object-cover select-none pointer-events-none transition-transform duration-500 ${
                isRunning ? 'scale-105 brightness-110' : 'opacity-90'
              }`}
            />
          ) : (
            <NodeArtwork
              type={spec.type}
              accent={accent}
              active={Boolean(isRunning)}
              size={nodeMetric && spec.type !== 'data_preview' ? 50 : 60}
            />
          )}

          {isRunning && (
            <div
              className="equipment-scan pointer-events-none absolute inset-x-0 top-0 h-10"
              style={{
                background: `linear-gradient(180deg, transparent 0%, ${accent}44 50%, transparent 100%)`,
              }}
            />
          )}

          {nodeMetric && spec.type !== 'data_preview' && (
            <div
              className="absolute bottom-1.5 right-2 max-w-[calc(100%-16px)] truncate px-2 py-0.5 rounded-lg bg-slate-950/92 border border-slate-700/80 backdrop-blur-md text-[10px] font-mono shadow-lg"
              title={`${nodeMetric.primary_label}: ${nodeMetric.primary_value}`}
            >
              <span className="text-slate-400 mr-1">{nodeMetric.primary_label}:</span>
              <span style={{ color: accent }} className="font-semibold">
                {nodeMetric.primary_value}
              </span>
            </div>
          )}

          <div className="absolute top-2 left-2 px-1.5 py-0.5 rounded-md bg-slate-950/75 border border-slate-800/80 text-[9px] text-slate-400 flex items-center gap-1">
            <SlidersHorizontal className="w-2.5 h-2.5" />
            <span>{t('node.click_to_configure')}</span>
          </div>
        </div>
      )}

      {/* Typed Ports Row (Always visible even when minimized!) */}
      {(spec.inputs.length > 0 || spec.outputs.length > 0) && (
        <div className="flex justify-between gap-4 px-3 py-2 border-b border-slate-800/70 bg-slate-950/40">
          <div className="lf-ports flex flex-col gap-2 flex-auto min-w-0">
            {spec.inputs.map((port) => {
              const isNoisyLatent = spec.type === 'dit_model' && port.id === 'latent';
              const isVaeWeights = spec.type === 'sample_generator' && port.id === 'vae_weights';
              const required = (port.required && !(isNoisyLatent && samplerBackbone)) || (isVaeWeights && requiresSamplerVae);
              const TENSOR_TYPES = new Set(['TENSOR', 'LATENT', 'CONDITIONING', 'PREDICTION', 'MEDIA_BATCH', 'GUIDE_BATCH']);
              const isCompatible =
                draggingPort?.handleType === 'source' &&
                (draggingPort.portType === port.port_type ||
                  port.port_type === 'ANY' ||
                  draggingPort.portType === 'ANY' ||
                  (port.port_type === 'TENSOR' && TENSOR_TYPES.has(draggingPort.portType)) ||
                  (draggingPort.portType === 'TENSOR' && TENSOR_TYPES.has(port.port_type)));
              const isDimmed = Boolean(draggingPort) && !isCompatible;
              return (
                <PortTooltip
                  key={port.id}
                  port={port}
                  direction="input"
                  required={required}
                  dragging={Boolean(draggingPort)}
                  className={`relative flex items-center gap-1.5 min-h-5 max-w-full transition-opacity duration-150 ${
                    isDimmed ? 'opacity-25' : 'opacity-100'
                  }`}
                >
                  <Handle
                    type="target"
                    position={Position.Left}
                    id={port.id}
                    style={{
                      background: required ? port.color : '#0b0f19',
                      border: isCompatible
                        ? '2.5px solid #ffffff'
                        : required
                          ? '2px solid #090b10'
                          : `2px solid ${port.color}`,
                      borderRadius: required ? '3px' : '9999px',
                      width: required ? 11 : 12,
                      height: required ? 11 : 12,
                      left: -13,
                      boxShadow: isCompatible
                        ? `0 0 0 4px ${port.color}55, 0 0 16px 4px ${port.color}`
                        : required
                          ? `0 0 7px 0 ${port.color}66`
                          : 'none',
                    }}
                    className={required ? 'lf-handle-required' : undefined}
                  />
                  <span
                    className={`min-w-0 break-words text-[11px] leading-[13px] ${
                      isCompatible
                        ? 'text-white font-semibold'
                        : required
                          ? 'text-slate-100 font-medium'
                          : 'text-slate-400 font-normal'
                    }`}
                  >
                    {tPortLabel(port.label)}
                  </span>
                  {pluggedInputs.split('\n').includes(port.id) && (
                    <button
                      type="button"
                      className="nodrag nopan lf-unplug ml-auto shrink-0 rounded px-1 text-[11px] leading-[13px] text-slate-500 hover:text-rose-300 hover:bg-rose-500/15"
                      title={t('canvas.disconnect_input')}
                      aria-label={t('canvas.disconnect_input')}
                      onClick={(event) => {
                        event.stopPropagation();
                        unplug(port.id);
                      }}
                    >
                      ×
                    </button>
                  )}
                </PortTooltip>
              );
            })}
          </div>

          <div className="lf-ports flex flex-col gap-2 flex-auto min-w-0 items-end">
            {spec.outputs.map((port) => {
              const TENSOR_TYPES = new Set(['TENSOR', 'LATENT', 'CONDITIONING', 'PREDICTION', 'MEDIA_BATCH', 'GUIDE_BATCH']);
              const isCompatible =
                draggingPort?.handleType === 'target' &&
                (draggingPort.portType === port.port_type ||
                  port.port_type === 'ANY' ||
                  draggingPort.portType === 'ANY' ||
                  (port.port_type === 'TENSOR' && TENSOR_TYPES.has(draggingPort.portType)) ||
                  (draggingPort.portType === 'TENSOR' && TENSOR_TYPES.has(port.port_type)));
              const isDimmed = Boolean(draggingPort) && !isCompatible;
              return (
                <PortTooltip
                  key={port.id}
                  port={port}
                  direction="output"
                  dragging={Boolean(draggingPort)}
                  className={`relative flex items-center gap-1.5 min-h-5 max-w-full transition-opacity duration-150 ${
                    isDimmed ? 'opacity-25' : 'opacity-100'
                  }`}
                >
                  <span
                    className={`min-w-0 break-words text-right text-[11px] leading-[13px] font-medium ${
                      isCompatible ? 'text-white font-semibold' : 'text-slate-300'
                    }`}
                  >
                    {tPortLabel(port.label)}
                  </span>
                  <Handle
                    type="source"
                    position={Position.Right}
                    id={port.id}
                    style={{
                      background: port.color,
                      border: isCompatible ? '2.5px solid #ffffff' : '2px solid #090b10',
                      width: 12,
                      height: 12,
                      right: -13,
                      boxShadow: isCompatible
                        ? `0 0 0 4px ${port.color}55, 0 0 16px 4px ${port.color}`
                        : `0 0 6px 0 ${port.color}55`,
                    }}
                  />
                </PortTooltip>
              );
            })}
          </div>
        </div>
      )}

      {/* Minimized Essential Strip */}
      {collapsed ? (
        <div className="px-3 py-1.5 flex items-center justify-between gap-2 text-[10px] font-mono text-slate-400 overflow-hidden min-w-0">
          <span className="truncate min-w-0">
            {summaryPills[0]
              ? String(params[summaryPills[0].name] ?? summaryPills[0].default ?? '').replace(/_/g, ' ')
              : tCategory(spec.category)}
          </span>
          {probeEntries.length > 0 && <PreviewGallery entries={probeEntries} total={probeTotal} expandable compact />}
          {nodeMetric && (
            <span
              style={{ color: accent }}
              className="font-semibold truncate max-w-[115px] shrink-0"
              title={String(nodeMetric.primary_value || '')}
            >
              {nodeMetric.primary_value}
            </span>
          )}
        </div>
      ) : (
        /* Expanded Compact Summary + Quick Validate */
        <div className="p-2.5 space-y-2">
          <div className="flex flex-wrap gap-1.5">
            {summaryPills.map((p) => {
              const v = String(params[p.name] ?? p.default ?? '').replace(/_/g, ' ');
              if (!v) return null;
              const pLabel = tParamLabel(p.label);
              return (
                <div
                  key={p.name}
                  className="px-2 py-0.5 rounded-md bg-slate-900/90 border border-slate-800 text-[10px] text-slate-300 max-w-full truncate"
                  title={`${pLabel}: ${v}`}
                >
                  <span className="text-slate-500 mr-1">{pLabel.split(' ')[0]}:</span>
                  <span className="font-mono text-slate-200">{v}</span>
                </div>
              );
            })}
          </div>

          {spec.type === 'custom_loss' && Boolean(params.formula) && (
            <div className="px-2 py-1 rounded-lg bg-rose-950/40 border border-rose-500/25 font-mono text-[10px] text-rose-200 truncate">
              {String(params.formula)}
            </div>
          )}

          {spec.type === 'noise_scheduler' && <NoiseDistributionPlot params={params} compact />}

          {canValidate && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onValidateNode?.(id);
              }}
              className={`nodrag w-full flex items-start justify-center gap-1.5 px-2.5 py-1.5 rounded-lg text-[10px] leading-snug font-medium border transition-colors cursor-pointer text-left ${
                validation?.status === 'valid'
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300 hover:bg-emerald-500/20'
                  : validation?.status === 'error'
                    ? 'bg-rose-500/10 border-rose-500/30 text-rose-300 hover:bg-rose-500/20'
                    : 'bg-slate-900 hover:bg-slate-800 border-slate-700/80 text-slate-300'
              }`}
              title={validation?.message || t('inspector.validate_now')}
            >
              <ShieldCheck className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span className="break-words min-w-0">
                {validation?.status === 'checking'
                  ? t('node.validating')
                  : validation?.message
                    ? validation.message
                    : t('inspector.validate_now')}
              </span>
            </button>
          )}

          {spec.type === 'dataset_loader' && (
            <DatasetPreview metric={nodeMetric} target={nodeMetric?.preview_image || targetImage}
              mode={String(params.preview_mode || 'side_by_side')}
              onModeChange={(mode) => nodeData.onParamChange?.(id, 'preview_mode', mode)} />
          )}

          {showsOwnOutput && nodeMetric?.preview_image && (
            <DatasetPreview metric={nodeMetric} target={nodeMetric.preview_image} mode={pairView} onModeChange={setPairView} />
          )}

          {spec.type === 'load_image' && (() => {
            const rawImg = String(params.image_path || '').trim();
            if (!rawImg) return null;
            let rel = rawImg;
            for (const prefix of ['./workspace/', 'workspace/', '/workspace/LatentFlow/workspace/']) {
              if (rel.startsWith(prefix)) {
                rel = rel.slice(prefix.length);
                break;
              }
            }
            const src = nodeMetric?.preview_image || `/api/fs/preview?path=${encodeURIComponent(rel)}`;
            return (
              <div className="space-y-1">
                <div className="text-[10px] font-mono text-sky-300 truncate">
                  {rawImg.split('/').pop()}
                </div>
                <div className="rounded-lg bg-[#070a12] border border-sky-500/35 p-1 flex items-center justify-center overflow-hidden">
                  <img
                    src={src}
                    alt={rawImg}
                    draggable={false}
                    className="w-full max-h-32 object-contain rounded select-none pointer-events-none"
                  />
                </div>
              </div>
            );
          })()}

          {spec.type === 'load_text' && Boolean(String(params.text_content || '').trim()) && (
            <div className="rounded-lg bg-slate-950/90 border border-violet-500/30 px-2.5 py-1.5 text-[10px] font-mono text-violet-200 line-clamp-3 whitespace-pre-wrap">
              {String(params.text_content).trim()}
            </div>
          )}

          {(() => {
            if (spec.type === 'vae_decoder' && Array.isArray(nodeMetric?.details?.gallery)) {
              return <PreviewGallery entries={nodeMetric.details.gallery as GalleryEntry[]} total={Number(nodeMetric.details.total || 0)} />;
            }
            const nodeImg =
              spec.type === 'vae_decoder'
                ? nodeMetric?.preview_image || previewImage
                : spec.type === 'sample_generator'
                  ? nodeMetric?.preview_image || null
                  : null;
            if (!nodeImg) return null;
            return (
              <div className="space-y-1">
                <div className="text-[10px] font-medium" style={{ color: accent }}>
                  {spec.type === 'vae_decoder' ? 'Live Step VAE Decode' : 'Latest Validation Sample'}
                </div>
                <div className="rounded-lg bg-[#070a12] border border-indigo-500/35 p-1 flex items-center justify-center overflow-hidden">
                  <img
                    src={nodeImg}
                    alt={spec.type === 'vae_decoder' ? 'Live decoded sample' : 'Validation sample'}
                    draggable={false}
                    className="w-full max-h-36 object-contain rounded select-none pointer-events-none"
                  />
                </div>
              </div>
            );
          })()}

          {/* Universal Type-Aware Data Preview / Probe Renderer */}
          {spec.type === 'data_preview' && (
            <div className="rounded-xl bg-slate-950/90 border border-slate-700/80 p-2 space-y-1.5 font-mono text-[10px]">
              {!nodeMetric ? (
                <div className="text-slate-500 text-center py-2">
                  Plug ANY port &amp; press Train to inspect live data
                </div>
              ) : (
                <>
                  <div className="flex items-center justify-between gap-2 text-[9px] uppercase tracking-wider">
                    <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 shrink-0">
                      {String(nodeMetric.details?.detected_type || 'ANY')}
                    </span>
                    <span className="text-slate-500 truncate min-w-0">
                      from {String(nodeMetric.details?.source || '—')}
                    </span>
                  </div>

                  {probeEntries.length > 0 && (
                    <PreviewGallery entries={probeEntries} total={probeTotal} expandable />
                  )}

                  {nodeMetric.details?.kind === 'tensor' && (
                    <div className="space-y-1">
                      <div className="text-indigo-300 font-semibold">{String(nodeMetric.details.shape || '')}</div>
                      <div className="text-slate-400 text-[9px] break-all">{String(nodeMetric.details.stats || '')}</div>
                    </div>
                  )}

                  {nodeMetric.details?.kind === 'text' && (
                    <div className="nowheel max-h-48 overflow-y-auto whitespace-pre-wrap p-1.5 rounded bg-slate-900 text-violet-200 text-[10px] leading-snug break-words">
                      {String(nodeMetric.details.text || '')}
                    </div>
                  )}

                  {nodeMetric.details?.kind === 'scalar' && (
                    <div className="text-base font-bold text-emerald-300 text-center py-1">
                      {String(nodeMetric.details.value || '')}
                    </div>
                  )}

                  {nodeMetric.details?.kind === 'json' && (
                    <pre className="p-1.5 rounded bg-slate-900 text-slate-300 text-[9px] overflow-x-auto whitespace-pre-wrap">
                      {String(nodeMetric.details.text || '')}
                    </pre>
                  )}
                </>
              )}
            </div>
          )}

          {spec.type === 'metrics_monitor' && (lossHistory?.length || previewImage) && (
            <div className="space-y-1.5">
              {latestLoss !== undefined && (
                <div className="flex justify-between text-[10px] font-mono">
                  <span className="text-slate-400">Live Loss</span>
                  <span className="text-teal-300 font-semibold">{latestLoss.toFixed(5)}</span>
                </div>
              )}
              {lossHistory && lossHistory.length > 1 && (
                <MiniSparkline values={lossHistory} color="#2dd4bf" />
              )}
              {previewImage && (
                <img
                  src={previewImage}
                  alt="Live sample"
                  className="w-full h-14 object-contain rounded-lg bg-slate-950 border border-teal-500/30"
                />
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
