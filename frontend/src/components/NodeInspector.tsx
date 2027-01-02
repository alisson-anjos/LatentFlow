import { CaptureInterval } from './atlas/Sampling';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Clock,
  Cpu,
  ExternalLink,
  FolderOpen,
  Gauge,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  X,
  XCircle,
} from 'lucide-react';
import FamilyFilter from './FamilyFilter';
import { useEffect, useRef, useState } from 'react';
import { useI18n } from '../i18n';
import { beginTransfer } from '../lib/transfers';
import { DATASET_LAYOUT_FIELDS, DatasetLayout, type DatasetCalibration } from './DatasetLayout';
import { uploadFile } from '../lib/upload';
import type { StreamAddition } from '../lib/streamAdditions';
import { NodeHistory } from './NodeHistory';
import type { FlowNodeData, NodeMetricSnapshot, NodeValidationState } from '../types/graph';
import { CustomSelect } from './CustomSelect';
import { ListField } from './ListFields';
import { NodeArtwork } from './NodeArtwork';

const HEX_COLOR_RE = /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/;

function isColorParam(name: string, defaultVal: unknown, currentVal: unknown): boolean {
  const def = typeof defaultVal === 'string' ? defaultVal.trim() : '';
  if (HEX_COLOR_RE.test(def)) return true;
  const val = typeof currentVal === 'string' ? currentVal.trim() : '';
  if (HEX_COLOR_RE.test(val)) return true;
  return /(?:^|_)(?:color|colour)(?:_|$)/i.test(name);
}

function toPickerHex(raw: string, fallback = '#000000'): string {
  const s = raw.trim();
  if (/^#[0-9a-fA-F]{6}$/.test(s)) return s.toLowerCase();
  if (/^#[0-9a-fA-F]{8}$/.test(s)) return s.slice(0, 7).toLowerCase();
  if (/^#[0-9a-fA-F]{3}$/.test(s)) {
    return `#${s[1]}${s[1]}${s[2]}${s[2]}${s[3]}${s[3]}`.toLowerCase();
  }
  return fallback;
}
import { NoiseDistributionPlot } from './NoiseDistributionPlot';
import { WorkspaceFilePickerModal, type PickerMode } from './WorkspaceFilePickerModal';
import { ParamTooltip } from './ParamTooltip';
import { ErrorFix } from './ErrorFix';

const IMAGE_PICK_EXTS = ['.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp'];
const VIDEO_PICK_EXTS = ['.mp4', '.webm', '.mov', '.mkv', '.avi'];
const TEXT_PICK_EXTS = ['.txt', '.json', '.jsonl', '.md', '.yaml', '.yml', '.csv'];
const WEIGHT_PICK_EXTS = ['.safetensors', '.pt', '.pth', '.ckpt', '.bin', '.gguf'];

function getPathFieldConfig(
  nodeType: string,
  paramName: string,
  params: Record<string, unknown>,
): { mode: PickerMode; initialDir: string; acceptExts?: string[] } | null {
  const n = paramName.toLowerCase();
  if (nodeType === 'arch_compile' && n === 'warm_start_path') return { mode: 'file', initialDir: 'models', acceptExts: ['.safetensors'] };
  if (nodeType === 'llm_dataset_loader' && n === 'path') return { mode: 'file', initialDir: 'datasets', acceptExts: ['.txt', '.jsonl', '.md', '.parquet'] };
  if (nodeType === 'neural_control' && n === 'path') return { mode: 'file', initialDir: 'models', acceptExts: ['.onnx'] };
  if (nodeType === 'text_embeddings' && n === 'path') return { mode: 'folder', initialDir: 'datasets' };
  if (nodeType === 'prompt_set' && n === 'path') return { mode: 'file', initialDir: 'datasets', acceptExts: ['.txt', '.jsonl'] };
  if (nodeType === 'llm_model' && n === 'path') return { mode: 'folder', initialDir: 'models' };
  if (nodeType === 'video_audio_ops' && n === 'audio') return { mode: 'file', initialDir: 'datasets', acceptExts: ['.wav', '.mp3', '.flac', '.m4a', '.ogg'] };
  if (n === 'hf_path_prefix') return null;

  if ((nodeType === 'model_file' && n === 'path') || (nodeType === 'model_save' && n === 'output_path')) {
    return { mode: 'file', initialDir: 'models', acceptExts: ['.safetensors'] };
  }

  if (n === 'model_name' && (params.provider === 'local_native' || params.provider === 'local_transformers')) {
    return { mode: 'folder', initialDir: 'models' };
  }
  if (n === 'source_uri') {
    if (params.source_type === 'zip_archive') {
      return { mode: 'file', initialDir: 'datasets', acceptExts: ['.zip'] };
    }
    return !params.source_type || params.source_type === 'local_folder'
      ? { mode: 'folder', initialDir: 'datasets' }
      : null;
  }
  if (n === 'caption_json_file') {
    const initialDir = !params.source_type || params.source_type === 'local_folder'
      ? String(params.source_uri || 'datasets')
      : 'datasets';
    return { mode: 'file', initialDir, acceptExts: ['.json', '.jsonl'] };
  }
  if (n === 'image_path') {
    return { mode: 'file', initialDir: 'datasets', acceptExts: IMAGE_PICK_EXTS };
  }
  if (['vision_base_key_path', 'text_base_key_path', 'text_warm_start_key'].includes(n)) {
    return { mode: 'file', initialDir: 'platos_keys', acceptExts: ['.safetensors'] };
  }
  if (n === 'video_path') {
    return { mode: 'file', initialDir: 'datasets', acceptExts: VIDEO_PICK_EXTS };
  }
  if (n === 'file_path') {
    return { mode: 'file', initialDir: 'datasets', acceptExts: TEXT_PICK_EXTS };
  }
  if (
    n === 'vision_dataset_path' ||
    n.includes('folder') ||
    n.endsWith('_dir') ||
    n === 'output_dir' ||
    n === 'cache_dir' ||
    n === 'local_backup_dir'
  ) {
    const initialDir = n.includes('cache')
      ? 'cache'
      : n.includes('output') || n.includes('backup') || n.includes('log')
        ? 'runs'
        : 'datasets';
    return { mode: 'folder', initialDir };
  }
  if (n === 'inference_lora_path') {
    return { mode: 'file', initialDir: 'runs', acceptExts: ['.safetensors'] };
  }
  if (n === 'distillation_adapter_path') {
    return { mode: 'file', initialDir: 'models', acceptExts: WEIGHT_PICK_EXTS };
  }
  if (
    n.includes('checkpoint') ||
    n.includes('lora_path') ||
    n.includes('platos_key') ||
    n.includes('output_path')
  ) {
    return {
      mode: 'file',
      initialDir: n.includes('plato') || n === 'output_path' ? 'platos_keys' : 'runs',
      acceptExts: n.includes('plato') || n === 'output_path' ? ['.safetensors'] : WEIGHT_PICK_EXTS,
    };
  }
  if (n.includes('model_path') || n.includes('repo_or_path') || n.endsWith('_path')) {
    return { mode: 'any', initialDir: 'models', acceptExts: WEIGHT_PICK_EXTS };
  }
  return null;
}

/** Long paths: show their end (the folder that matters) while the field is not being edited. */
function showPathEnd(input: HTMLInputElement | null) {
  if (input && document.activeElement !== input) requestAnimationFrame(() => (input.scrollLeft = input.scrollWidth));
}

interface NodeInspectorProps {
  modal?: boolean;
  workflowNotice?: React.ReactNode;
  onHistoryDeleted: (runId?: string) => void;
  nodeId: string;
  nodeData: FlowNodeData;
  metric?: NodeMetricSnapshot;
  validation?: NodeValidationState;
  history: number[];
  tabId: string;
  /** changes when a run starts or ends, so the stored history is read again */
  historyKey: unknown;
  onParamChange: (nodeId: string, paramName: string, value: unknown) => void;
  onUpdateNodeMeta: (
    nodeId: string,
    patch: { customTitle?: string; customColor?: string; collapsed?: boolean }
  ) => void;
  onValidateNode: (nodeId: string) => void;
  onRunUpToNode: (nodeId: string) => void;
  onClose: () => void;
  activeDatasetPath?: string;
  /** Model family of the backbone in this graph. */
  graphFamily?: string;
  /** nodes further on that attach a guide or reference to this dataset */
  streamAdditions?: StreamAddition[];
  onSelectNode?: (id: string) => void;
  hasSamplerModel?: boolean;
  samplerNeedsVae?: boolean;
  hasTrainer?: boolean;
  datasetCalibration?: DatasetCalibration;
  onOpenFileManager?: (initialPath?: string) => void;
}

const NODE_COLOR_SWATCHES = [
  '#38bdf8',
  '#818cf8',
  '#a78bfa',
  '#ec4899',
  '#f43f5e',
  '#fb923c',
  '#fbbf24',
  '#10b981',
];

const FALLBACK_TOOLTIPS: Record<string, string> = {
  source_type: 'Choose where your training dataset lives: local folder, Hugging Face Hub, zip archive, or Google Drive.',
  source_uri: 'Folder path on disk, Hugging Face dataset repo (org/name), zip file path, or Google Drive URL.',
  hf_split: 'Dataset split to load from Hugging Face (usually "train").',
  modality: 'Select Image, Video, or Mixed (Image + Video) if your dataset contains both.',
  resolution: 'Target spatial resolution for bucketing and resizing samples.',
  num_frames: 'Number of temporal frames extracted per video clip (typically 4n+1, e.g. 49 or 81).',
  target_fps: 'Target frames-per-second when resampling raw video clips.',
  caption_mode: 'How captions are stored: sidecar .txt with same filename, metadata.json/jsonl, folder trigger word, or generated by a VLM.',
  batch_size: 'Number of samples processed per GPU per micro-step.',
  architecture: 'Generative model adapter (H3 Image MoE, Qwen-Image-2.1, FLUX.2 Klein, LTX-2.5, etc.).',
  model_id: 'Hugging Face model repo ID or local checkpoint directory.',
  quantization: 'Weight precision for VRAM savings (FP8/NF4 dramatically reduces VRAM on 24–32GB GPUs).',
  block_swap_layers: 'Number of transformer blocks offloaded to system RAM between steps (MusubiTuner-style VRAM saver).',
  is_edit_training: 'Enables multi-reference / image-to-image edit conditioning mode.',
  gradient_checkpointing: 'Recomputes activations during backward pass to cut VRAM usage by ~50%.',
  optimizer_type: 'Optimization algorithm (Automagic adapts LR per parameter; Muon orthogonalizes 2D updates; Prodigy auto-scales LR).',
  learning_rate: 'Base step size for weight updates (e.g. 1e-4 for LoRA).',
  min_lr: 'Lower bound for Automagic adaptive per-parameter learning rate.',
  max_lr: 'Upper bound for Automagic adaptive per-parameter learning rate.',
  lr_bump: 'Increment step size used by Automagic when gradients agree in sign.',
  ns_steps: 'Number of Newton-Schulz orthogonalization iterations used by Muon.',
  aux_adam_lr: 'Learning rate for 1D parameters/biases handled by auxiliary AdamW inside Muon.',
  d_coef: 'Prodigy adaptation coefficient controlling how aggressively effective LR grows.',
  weight_decay: 'L2 regularization strength to prevent overfitting.',
  grad_clip: 'Maximum gradient norm threshold for gradient clipping stability.',
  objective: 'Diffusion/Flow target formulation (Flow Matching velocity is standard for H3, Flux, Qwen, LTX-2.5).',
  formula: 'Custom mathematical loss expression compiled safely into PyTorch ops (mse, l1, huber, cosine, charbonnier).',
  snr_gamma: 'Min-SNR loss weighting gamma (5.0 balances noisy vs clean timesteps).',
  max_steps: 'Total number of optimizer steps to run.',
  precision: 'Mixed precision training dtype (bf16 is recommended on RTX 30/40/50 & H100 GPUs).',
  distributed_strategy: 'Single GPU or Multi-GPU parallelism strategy (DDP, FSDP2, DeepSpeed ZeRO-2).',
  num_gpus: 'Number of GPUs allocated to this training job.',
  grad_accum: 'Accumulate gradients over N micro-steps to simulate a larger effective batch size.',
  sample_every: 'Generate and stream a live visual preview every N steps.',
  log_backend: 'Where to send metrics & sample images: Local UI, Weights & Biases (W&B), TensorBoard, or SwanLab.',
  rank: 'LoRA bottleneck rank (higher = more capacity & VRAM; 16–64 is typical).',
  alpha: 'LoRA scaling factor (usually equal to rank or half of rank).',
  target_modules: 'Comma-separated linear layer names where LoRA adapters are injected.',
  export_format: 'Target weight key format when saving the final .safetensors LoRA.',
  role: 'Use VLM before training to score/caption datasets, or after generation as an RL Reward Judge.',
  provider: 'Local AI server (Ollama / LM Studio / vLLM) or Cloud API (OpenAI / Claude / Gemini).',
  algorithm: 'Reinforcement Learning policy optimization method (GRPO, DPO, ReFL, DDPO).',
  kl_beta: 'KL-divergence penalty keeping the RL-tuned policy close to the base model.',
};

function AreaChart({ values, color }: { values: number[]; color: string }) {
  if (values.length < 2) {
    return (
      <div className="h-28 rounded-xl bg-slate-950/70 border border-slate-800/80 flex items-center justify-center text-[11px] text-slate-600">
        Start training to stream live module chart
      </div>
    );
  }
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1e-6);
  const w = 260;
  const h = 100;
  const pts = values.map((v, i) => {
    const x = (i / (values.length - 1)) * w;
    const y = h - ((v - min) / span) * (h - 14) - 7;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const area = `0,${h} ${pts.join(' ')} ${w},${h}`;

  return (
    <div className="rounded-xl bg-slate-950/80 border border-slate-800/80 p-2">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-24">
        <defs>
          <linearGradient id="inspectorGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.38" />
            <stop offset="100%" stopColor={color} stopOpacity="0.02" />
          </linearGradient>
        </defs>
        <polygon points={area} fill="url(#inspectorGrad)" />
        <polyline
          fill="none"
          stroke={color}
          strokeWidth="2.2"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={pts.join(' ')}
        />
      </svg>
      <div className="flex justify-between text-[10px] font-mono text-slate-500 mt-1">
        <span>min {min.toFixed(3)}</span>
        <span>latest {values[values.length - 1].toFixed(3)}</span>
        <span>max {max.toFixed(3)}</span>
      </div>
    </div>
  );
}

let _cachedArchCatalog: Record<string, Record<string, Record<string, unknown>>> | null = null;

export function NodeInspector({
  modal = false,
  workflowNotice,
  onHistoryDeleted,
  nodeId,
  nodeData,
  metric,
  validation,
  history,
  tabId,
  historyKey,
  onParamChange,
  onUpdateNodeMeta,
  onValidateNode,
  onRunUpToNode,
  onClose,
  graphFamily,
  streamAdditions,
  onSelectNode,
  hasSamplerModel,
  samplerNeedsVae,
  hasTrainer,
  datasetCalibration,
  activeDatasetPath = '',
  onOpenFileManager: openManager,
}: NodeInspectorProps) {
  const onOpenFileManager = openManager && ((path?: string) => {
    if (modal) onClose();
    openManager(path);
  });
  const [tab, setTab] = useState<'config' | 'metrics'>('config');
  const [showFormulaDocs, setShowFormulaDocs] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [uploadName, setUploadName] = useState('my_dataset');
  const [cursorInfo, setCursorInfo] = useState<{ cursor: number; total: number } | null>(null);
  const [resettingCursor, setResettingCursor] = useState(false);
  const [archCatalog, setArchCatalog] = useState<Record<string, Record<string, Record<string, unknown>>> | null>(
    _cachedArchCatalog
  );
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    if (!modal || !element) return;
    element.showModal();
    return () => element.close();
  }, [modal]);
  const uploadInputRef = useRef<HTMLInputElement>(null);
  const { spec, params, customTitle, customColor, isPulsing } = nodeData;
  const activeAccent = customColor || spec.accent;

  useEffect(() => {
    if (_cachedArchCatalog) return;
    fetch('/api/architectures')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) {
          _cachedArchCatalog = data;
          setArchCatalog(data);
        }
      })
      .catch(() => {});
  }, []);

  const { t, locale, tNodeTitle, tNodeDesc, tParamLabel, tParamTooltip } = useI18n();
  const [storedValues, setStoredValues] = useState<number[]>([]);
  useEffect(() => setStoredValues([]), [tabId, nodeId]);
  const [fsPicker, setFsPicker] = useState<{
    paramName: string;
    label: string;
    mode: PickerMode;
    initialPath: string;
    acceptExts?: string[];
    referenceSelection?: boolean;
    /** the setting names a file or folder that is written (a read-only model location cannot be picked) */
    forOutput?: boolean;
    /** when set, the chosen path goes here instead of into a setting */
    onPicked?: (path: string) => void;
  } | null>(null);
  const [promptPickerOpen, setPromptPickerOpen] = useState(false);
  const [showLayoutFields, setShowLayoutFields] = useState(false);
  const [loadingPrompts, setLoadingPrompts] = useState(false);
  const [datasetPrompts, setDatasetPrompts] = useState<
    Array<{ name: string; rel_path: string; image_rel_path: string | null; caption: string }>
  >([]);
  const [addedPromptRel, setAddedPromptRel] = useState<string | null>(null);

  const loadDatasetPrompts = async () => {
    const targetPath = activeDatasetPath.trim() || 'datasets';
    setLoadingPrompts(true);
    try {
      const res = await fetch(`/api/fs/dataset-prompts?path=${encodeURIComponent(targetPath)}`);
      if (res.ok) {
        const j = await res.json();
        setDatasetPrompts(Array.isArray(j.items) ? j.items : []);
      }
    } catch {
      setDatasetPrompts([]);
    } finally {
      setLoadingPrompts(false);
    }
  };

  const activeArchInfo = (() => {
    if (!archCatalog) return null;
    if (spec.type === 'vae_encoder' || spec.type === 'vae_decoder') {
      const raw = String(params.vae_type ?? '');
      const aliasMap = (archCatalog.vae_aliases as unknown as Record<string, string>) || {};
      const key = aliasMap[raw] || raw;
      return (archCatalog.vae?.[key] as Record<string, unknown>) || null;
    }
    if (spec.type === 'text_encoder') {
      const raw = String(params.encoder_arch ?? '');
      const aliasMap = (archCatalog.text_encoder_aliases as unknown as Record<string, string>) || {};
      const key = aliasMap[raw] || raw;
      return (archCatalog.text_encoder?.[key] as Record<string, unknown>) || null;
    }
    if (spec.type === 'dit_model') {
      const raw = String(params.architecture ?? '');
      const dict = archCatalog.dit_model || {};
      if (dict[raw]) return dict[raw];
      const low = raw.toLowerCase();
      for (const [k, v] of Object.entries(dict)) {
        if (k.toLowerCase().includes(low) || low.includes(k.toLowerCase())) return v;
      }
      return null;
    }
    if (spec.type === 'perceptual_loss') {
      const raw = String(params.backbone ?? '');
      return (archCatalog.perceptual_loss?.[raw] as Record<string, unknown>) || null;
    }
    return null;
  })();

  useEffect(() => {
    if (spec.type !== 'dataset_loader') {
      setCursorInfo(null);
      return;
    }
    fetch(`/api/dataset/cursor/${encodeURIComponent(nodeId)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && typeof d.cursor === 'number') setCursorInfo({ cursor: d.cursor, total: d.total || 0 });
      })
      .catch(() => {});
  }, [nodeId, spec.type, metric?.primary_value]);

  const handleResetCursor = async () => {
    setResettingCursor(true);
    try {
      const res = await fetch(`/api/dataset/reset-cursor/${encodeURIComponent(nodeId)}`, { method: 'POST' });
      if (res.ok) {
        setCursorInfo({ cursor: 0, total: cursorInfo?.total || 0 });
        onParamChange(nodeId, 'start_index', 0);
      }
    } finally {
      setResettingCursor(false);
    }
  };

  const handleDatasetUpload = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    const name = (uploadName.trim() || 'my_dataset').replace(/[^a-zA-Z0-9_-]+/g, '_');
    const transfer = beginTransfer(
      files.length === 1 ? files[0].name : t('upload.files', { count: files.length }),
      files.reduce((sum, f) => sum + f.size, 0),
    );
    setUploading(true);
    setUploadStatus(null);
    let extracted = 0;
    try {
      for (const file of files) {
        await uploadFile(file, `datasets/${name}`, {
          extractZip: true,
          onBytes: transfer.advance,
          onServerWork: () => /\.zip$/i.test(file.name) && transfer.extracting(),
          onDone: (result) => (extracted += result.extracted),
        });
      }
      const path = `./workspace/datasets/${name}`;
      onParamChange(nodeId, 'source_type', 'local_folder');
      onParamChange(nodeId, 'source_uri', path);
      setUploadStatus(extracted ? t('upload.done_zip', { count: extracted, path }) : t('upload.done', { count: files.length, path }));
      setTimeout(() => onValidateNode(nodeId), 150);
    } catch (error) {
      setUploadStatus((error as Error).message || t('upload.failed'));
    } finally {
      transfer.end();
      setUploading(false);
    }
  };

  // Dynamically evaluate visible_when conditions (and hide raw prompt/ref textareas replaced by Visual Builder)
  // the Target and references editor fills these for a local folder; they stay reachable under "Show as settings"
  const layoutManaged = spec.type === 'dataset_loader' && !showLayoutFields;
  const backbone = spec.type === 'dit_model';
  const referenceBackbone = backbone && [
    'MiniMax-H3-Image', 'MiniMax-H3-Video-Ref2VA', 'MiniMax-H3-Video-FL2VA',
    'FLUX.2-Klein-4B', 'FLUX.2-Klein-9B', 'Qwen-Image-2.1',
  ].includes(String(params.architecture));
  const visibleParams = spec.params.filter((p) => {
    if (backbone && p.name === 'control_latent_only') return params.architecture === 'MiniMax-H3-Video-Ref2VA';
    if (backbone && (p.name === 'is_edit_training' || p.name === 'reference_phase_scale'
      || p.visible_when?.is_edit_training)) return false;
    if ((['sample_generator', 'checkpoint_grid', 'arch_sample'].includes(spec.type)) && (p.name === 'test_prompts' || p.name === 'control_input_paths')) {
      return false;
    }
    if (layoutManaged && DATASET_LAYOUT_FIELDS.includes(p.name)) return false;
    if (!p.visible_when) return true;
    return Object.entries(p.visible_when).every(([depKey, allowedValues]) => {
      const depSpec = spec.params.find((x) => x.name === depKey);
      const currentVal = params[depKey] ?? depSpec?.default;
      return allowedValues.includes(currentVal);
    });
  });

  const [dismissed, setDismissed] = useState<NodeValidationState>();
  const validationNotice = validation && validation.status !== 'idle' && (
    <div role={validation.status === 'error' || validation.status === 'warning' ? 'alert' : 'status'}
      className={`flex items-start gap-2 text-[11px] p-2 rounded-lg border ${
        validation.status === 'valid'
          ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-200'
          : validation.status === 'warning'
            ? 'bg-amber-500/10 border-amber-500/30 text-amber-200'
            : validation.status === 'error'
              ? 'bg-rose-500/10 border-rose-500/30 text-rose-200'
              : 'bg-slate-950 border-slate-800 text-slate-400'
      }`}
    >
      {validation.status === 'valid' && <CheckCircle2 className="w-3.5 h-3.5 shrink-0 mt-0.5" />}
      {validation.status === 'warning' && <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />}
      {validation.status === 'error' && <XCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />}
      <span className="min-w-0 flex-1 break-words">{validation.message}<ErrorFix message={validation.message ?? ''} /></span>
      {modal && validation.status !== 'checking' && (
        <button type="button" aria-label={t('diagnostics.dismiss')} onClick={() => setDismissed(validation)}><X className="size-4" /></button>
      )}
    </div>
  );
  const inspector = (
    <aside className={modal
      ? "h-full flex flex-col overflow-hidden bg-[#0d111a] rounded-2xl border border-slate-700"
      : "fixed md:static right-0 top-14 bottom-0 md:top-auto md:bottom-auto w-[min(22rem,92vw)] md:w-72 lg:w-88 shrink-0 bg-[#0d111a]/98 border-l border-slate-800/80 flex flex-col overflow-hidden z-30 md:z-20 shadow-2xl md:shadow-none"}>
      {/* Header */}
      <div className="px-4 py-3 border-b border-slate-800/80 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <NodeArtwork type={spec.type} accent={spec.accent} active={isPulsing} size={34} />
          <div className="min-w-0">
            <div className="text-xs font-semibold text-white truncate">{tNodeTitle(spec.type, spec.title)}</div>
            <div className="text-[10px] font-mono text-slate-500 truncate">{nodeId}</div>
          </div>
        </div>
        <button
          aria-label={t('common.close')}
          onClick={onClose}
          className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Tabs: Configure | Live Metrics */}
      <div className="px-4 pt-2 border-b border-slate-800/80 flex gap-2">
        <button
          onClick={() => setTab('config')}
          className={`flex items-center gap-1.5 px-3 py-2 text-xs font-medium border-b-2 transition-colors cursor-pointer ${
            tab === 'config'
              ? 'border-indigo-400 text-white'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <SlidersHorizontal className="w-3.5 h-3.5" />
          <span>{t('inspector.configure')}</span>
        </button>
        <button
          onClick={() => setTab('metrics')}
          className={`flex items-center gap-1.5 px-3 py-2 text-xs font-medium border-b-2 transition-colors cursor-pointer ${
            tab === 'metrics'
              ? 'border-indigo-400 text-white'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <BarChart3 className="w-3.5 h-3.5" />
          <span>{t('inspector.metrics')}</span>
        </button>
      </div>

      {modal && (workflowNotice || (validationNotice && validation !== dismissed)) && (
        <div className="shrink-0 max-h-[28dvh] overflow-y-auto space-y-2 px-4 py-2 bg-slate-950 shadow-lg">
          {validation !== dismissed && validationNotice}
          {workflowNotice}
        </div>
      )}
      {/* Tab Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {tab === 'config' ? (
          <>
            <p className="text-[11px] leading-relaxed text-slate-400">{tNodeDesc(spec.type, spec.description)}</p>

            {/* Appearance: Rename & Custom Accent Color */}
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2.5">
              <div className="space-y-1">
                <label className="text-[10px] uppercase tracking-wider font-semibold text-slate-400">
                  {t('inspector.node_name')}
                </label>
                <input
                  type="text"
                  value={customTitle ?? spec.title}
                  onChange={(e) => onUpdateNodeMeta(nodeId, { customTitle: e.target.value })}
                  placeholder={spec.title}
                  className="w-full rounded-lg bg-slate-950 border border-slate-700/80 px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-indigo-400"
                />
              </div>

              <div className="flex items-center justify-between">
                <span className="text-[10px] uppercase tracking-wider font-semibold text-slate-400">
                  {t('inspector.accent_color')}
                </span>
                <div className="flex items-center gap-1.5">
                  {NODE_COLOR_SWATCHES.map((hex) => (
                    <button
                      key={hex}
                      type="button"
                      onClick={() => onUpdateNodeMeta(nodeId, { customColor: hex })}
                      className={`w-4 h-4 rounded-full cursor-pointer transition-transform ${
                        activeAccent === hex ? 'scale-125 ring-2 ring-white' : 'opacity-75 hover:opacity-100'
                      }`}
                      style={{ backgroundColor: hex }}
                    />
                  ))}
                  {customColor && (
                    <button
                      type="button"
                      onClick={() => onUpdateNodeMeta(nodeId, { customColor: '' })}
                      className="text-[10px] text-slate-400 hover:text-white ml-1 cursor-pointer"
                      title="Reset to default color"
                    >
                      reset
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Validate & Partial Execution Card */}
            <div className="p-3 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-slate-200">{t('inspector.module_actions')}</span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={validation?.status === 'checking'}
                    onClick={() => onValidateNode(nodeId)}
                    className="flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-medium text-sky-300 cursor-pointer"
                  >
                    {validation?.status === 'checking' ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <ShieldCheck className="w-3 h-3" />
                    )}
                    <span>{t('inspector.validate_now')}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onRunUpToNode(nodeId)}
                    className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/35 border border-emerald-500/40 text-[11px] font-semibold text-emerald-300 cursor-pointer"
                    title="Execute only upstream nodes leading into this block"
                  >
                    <Play className="w-3 h-3 fill-current" />
                    <span>{t('inspector.run_up_to')}</span>
                  </button>
                </div>
              </div>

              {!modal && validationNotice}
            </div>

            {/* Live Noise / Timestep Distribution Plot + One-Click Presets */}
            {spec.type === 'noise_scheduler' && (
              <div className="space-y-2">
                <NoiseDistributionPlot params={params} />
                <div className="flex flex-wrap gap-1">
                  {[
                    { label: 'Balanced', patch: { distribution: 'logit_normal', logit_mean: 0, logit_std: 1, flow_shift: 1, min_t: 0, max_t: 1 } },
                    { label: 'High Noise (0–0.5)', patch: { distribution: 'high_noise_focus', logit_mean: -1, logit_std: 0.7, flow_shift: 1, min_t: 0, max_t: 0.5 } },
                    { label: 'Low Noise (0.5–1)', patch: { distribution: 'low_noise_focus', logit_mean: 1, logit_std: 0.7, flow_shift: 1, min_t: 0.5, max_t: 1 } },
                    { label: 'Uniform', patch: { distribution: 'uniform', flow_shift: 1, min_t: 0, max_t: 1 } },
                    {
                      label: 'Custom Bimodal',
                      patch: {
                        distribution: 'custom_formula',
                        custom_pdf_formula: 'exp(-((t - 0.30)**2) / 0.03) + 0.7 * exp(-((t - 0.80)**2) / 0.025)',
                        min_t: 0,
                        max_t: 1,
                      },
                    },
                  ].map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => {
                        for (const [k, v] of Object.entries(preset.patch)) {
                          onParamChange(nodeId, k, v);
                        }
                      }}
                      className="px-2 py-0.5 rounded-md bg-cyan-500/15 hover:bg-cyan-500/30 border border-cyan-500/35 text-[10px] font-medium text-cyan-200 cursor-pointer"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
                <div className="flex flex-wrap gap-1 pt-0.5">
                  {[
                    { label: '2-Step', patch: { distribution: 'sigma_grid', sigma_values: '1.0, 0.5', sigma_grid_ratio: 1.0, min_t: 0, max_t: 1 } },
                    { label: '4-Step', patch: { distribution: 'sigma_grid', sigma_values: '1.0, 0.75, 0.50, 0.25', sigma_grid_ratio: 0.75, min_t: 0, max_t: 1 } },
                    { label: '6-Step', patch: { distribution: 'sigma_grid', sigma_values: '1.0, 0.833, 0.667, 0.50, 0.333, 0.167', sigma_grid_ratio: 0.75, min_t: 0, max_t: 1 } },
                    { label: '4+6 Reflow', patch: { distribution: 'sigma_grid', sigma_values: '1.0, 0.833, 0.75, 0.667, 0.50, 0.333, 0.25, 0.167', sigma_grid_ratio: 0.6, min_t: 0, max_t: 1 } },
                    { label: '8-Step', patch: { distribution: 'sigma_grid', sigma_values: '1.0, 0.875, 0.75, 0.625, 0.50, 0.375, 0.25, 0.125', sigma_grid_ratio: 0.75, min_t: 0, max_t: 1 } },
                  ].map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => {
                        for (const [k, v] of Object.entries(preset.patch)) {
                          onParamChange(nodeId, k, v);
                        }
                      }}
                      className="px-2 py-0.5 rounded-md bg-amber-500/15 hover:bg-amber-500/30 border border-amber-500/35 text-[10px] font-medium text-amber-200 cursor-pointer"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {spec.type === 'sample_generator' && !hasTrainer && (
              <p className="rounded-lg border border-sky-500/25 bg-sky-950/25 p-2.5 text-[11px] leading-relaxed text-sky-100">
                {t(!hasSamplerModel ? 'sampler.inference_connect' : samplerNeedsVae ? 'sampler.inference_vae_required' : 'sampler.inference_connected')}
              </p>
            )}
            {/* Visual Validation Samples & Multi-Ref Uploader for ValidationSampler & ArchSample */}
            {(['sample_generator', 'checkpoint_grid', 'arch_sample'].includes(spec.type)) && (() => {
              type ValSample = { prompt: string; refs: string[] };
              const parseInitial = (): ValSample[] => {
                if (Array.isArray(params.validation_samples) && params.validation_samples.length > 0) {
                  return (params.validation_samples as ValSample[]).map((s) => ({
                    prompt: String(s.prompt || ''),
                    refs: Array.isArray(s.refs) ? s.refs.map(String) : [],
                  }));
                }
                const pLines = String(params.test_prompts || '')
                  .split('\n')
                  .map((x) => x.trim())
                  .filter(Boolean);
                const rLines = String(params.control_input_paths || '')
                  .split('\n')
                  .map((x) => x.trim())
                  .filter(Boolean);
                const count = Math.max(pLines.length, rLines.length, 1);
                return Array.from({ length: count }, (_, i) => ({
                  prompt: pLines[i] || '',
                  refs: rLines[i] ? rLines[i].split('|').map((x) => x.trim()).filter(Boolean) : [],
                }));
              };
              const valSamples = parseInitial();
              const commitSamples = (next: ValSample[]) => {
                onParamChange(nodeId, 'validation_samples', next);
                onParamChange(nodeId, 'test_prompts', next.map((s) => s.prompt).join('\n'));
                onParamChange(nodeId, 'control_input_paths', next.map((s) => s.refs.join(' | ')).join('\n'));
              };
              return (
                <div className="p-3 rounded-xl bg-slate-900/80 border border-sky-500/30 space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <div className="text-[11px] font-semibold text-sky-200">
                        Validation Samples ({valSamples.length})
                      </div>
                      <div className="text-[10px] text-slate-400">
                        {t('references.validation_help')}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => commitSamples([...valSamples, { prompt: '', refs: [] }])}
                      className="px-2 py-1 rounded-lg bg-sky-500/20 hover:bg-sky-500/35 border border-sky-400/40 text-[10px] font-semibold text-sky-200 cursor-pointer shrink-0"
                    >
                      + Add Sample
                    </button>
                  </div>

                  <div className="space-y-2.5">
                    {valSamples.map((s, sIdx) => (
                      <div
                        key={sIdx}
                        className="p-2.5 rounded-xl bg-slate-950/90 border border-slate-800 space-y-2"
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-[10px] font-mono uppercase tracking-wider text-sky-300 font-semibold">
                            Sample #{sIdx + 1} · {s.refs.length} ref{s.refs.length === 1 ? '' : 's'}
                          </span>
                          {valSamples.length > 1 && (
                            <button
                              type="button"
                              onClick={() => commitSamples(valSamples.filter((_, idx) => idx !== sIdx))}
                              className="text-[10px] text-slate-500 hover:text-rose-400 cursor-pointer"
                            >
                              Remove
                            </button>
                          )}
                        </div>

                        <textarea
                          rows={2}
                          value={s.prompt}
                          placeholder="Validation prompt for this sample..."
                          onChange={(e) => {
                            const next = valSamples.map((item, idx) =>
                              idx === sIdx ? { ...item, prompt: e.target.value } : item
                            );
                            commitSamples(next);
                          }}
                          className="w-full rounded-lg bg-slate-900 border border-slate-700/80 px-2.5 py-1.5 text-[11px] text-slate-100 placeholder:text-slate-600 focus:outline-none focus:border-sky-400 resize-none"
                        />

                        {/* Multi-Reference Thumbnails + Upload Button */}
                        <div className="space-y-1.5">
                          <div className="flex items-center justify-between">
                            <span className="text-[9.5px] font-mono text-slate-400">
                              {t('references.validation')}
                            </span>
                            <div className="flex items-center gap-1.5">
                              <button
                                type="button"
                                title={t('fp.title')}
                                aria-label={t('fp.title')}
                                className="p-1 rounded-md bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-500/40 text-cyan-200 cursor-pointer"
                                onClick={() => setFsPicker({
                                  paramName: '',
                                  label: t('references.validation'),
                                  referenceSelection: true,
                                  mode: 'file',
                                  initialPath: activeDatasetPath || 'datasets',
                                  acceptExts: [...IMAGE_PICK_EXTS, ...VIDEO_PICK_EXTS, '.wav', '.mp3', '.flac', '.ogg', '.m4a'],
                                  onPicked: (path) => commitSamples(valSamples.map((sample, index) =>
                                    index === sIdx ? { ...sample, refs: [...new Set([...sample.refs, path])] } : sample)),
                                })}
                              >
                                <FolderOpen className="w-3.5 h-3.5" />
                              </button>
                              <label className="px-2 py-0.5 rounded-md bg-indigo-500/20 hover:bg-indigo-500/35 border border-indigo-400/40 text-[10px] font-medium text-indigo-200 cursor-pointer">
                                + Upload Ref(s)
                                <input
                                  type="file"
                                  multiple
                                  accept="image/*,video/*,audio/*"
                                  className="hidden"
                                  onChange={async (e) => {
                                    const files = Array.from(e.target.files || []);
                                    if (files.length === 0) return;
                                    const uploaded: string[] = [];
                                    for (const file of files) {
                                      const fd = new FormData();
                                      fd.append('file', file);
                                      try {
                                        const res = await fetch('/api/validation/upload-ref', { method: 'POST', body: fd });
                                        if (res.ok) {
                                          const data = await res.json();
                                          if (data.path) uploaded.push(String(data.path));
                                        }
                                      } catch {
                                        // ignore single failed upload
                                      }
                                    }
                                    if (uploaded.length > 0) {
                                      const next = valSamples.map((item, idx) =>
                                        idx === sIdx ? { ...item, refs: [...item.refs, ...uploaded] } : item
                                      );
                                      commitSamples(next);
                                    }
                                    e.target.value = '';
                                  }}
                                />
                              </label>
                            </div>
                          </div>

                          {s.refs.length > 0 && (
                            <div className="flex items-center gap-1.5 flex-wrap">
                              {s.refs.map((refPath, rIdx) => {
                                const isImg = /\.(png|jpe?g|webp|bmp)$/i.test(refPath);
                                const isVid = /\.(mp4|mov|webm)$/i.test(refPath);
                                const fname = refPath.split('/').pop() || refPath;
                                return (
                                  <div
                                    key={`${refPath}-${rIdx}`}
                                    className="relative group w-14 h-14 rounded-lg bg-slate-900 border border-slate-700/80 overflow-hidden flex items-center justify-center"
                                    title={refPath}
                                  >
                                    <span className="absolute top-0.5 left-0.5 px-1 rounded bg-black/75 text-[7.5px] font-mono text-sky-300 z-10">
                                      R{rIdx + 1}
                                    </span>
                                    <button
                                      type="button"
                                      onClick={() => {
                                        const next = valSamples.map((item, idx) =>
                                          idx === sIdx
                                            ? { ...item, refs: item.refs.filter((_, j) => j !== rIdx) }
                                            : item
                                        );
                                        commitSamples(next);
                                      }}
                                      className="absolute top-0.5 right-0.5 w-4 h-4 rounded-full bg-black/80 text-slate-300 hover:text-rose-400 text-[9px] flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity cursor-pointer z-10"
                                      title="Remove reference"
                                    >
                                      ×
                                    </button>
                                    {isImg ? (
                                      <img
                                        src={`/api/dataset/image?path=${encodeURIComponent(refPath)}&max_size=160`}
                                        alt={fname}
                                        onError={(e) => {
                                          const img = e.currentTarget;
                                          img.style.display = 'none';
                                          const fallback = img.nextElementSibling as HTMLElement | null;
                                          if (fallback) fallback.style.display = 'flex';
                                        }}
                                        className="w-full h-full object-cover"
                                      />
                                    ) : null}
                                    <span
                                      style={{ display: isImg ? 'none' : 'flex' }}
                                      className="w-full h-full items-center justify-center text-[8px] font-mono text-slate-400 px-1 text-center break-all"
                                    >
                                      {isImg ? fname : isVid ? '🎬 VID' : '🎵 AUD'}
                                    </span>
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })()}

            {spec.type === 'dataset_loader' && (
              <DatasetLayout
                family={graphFamily}
                additions={streamAdditions}
                onOpenNode={onSelectNode}
                calibration={datasetCalibration}
                upload={{
                  name: uploadName,
                  setName: setUploadName,
                  start: () => uploadInputRef.current?.click(),
                  busy: uploading,
                  status: uploadStatus,
                }}
                showingFields={showLayoutFields}
                onToggleFields={() => setShowLayoutFields((v) => !v)}
                params={params}
                onChange={(key, value) => onParamChange(nodeId, key, value)}
                pickFolder={(initialPath, onPicked, mode = 'folder') =>
                  setFsPicker({ paramName: '', label: t('layout.title'), mode, initialPath, onPicked })
                }
              />
            )}

            {/* the upload lives in the Training data panel; this input is what its button opens */}
            {spec.type === 'dataset_loader' && (
              <input
                ref={uploadInputRef}
                type="file"
                multiple
                accept=".zip,.png,.jpg,.jpeg,.webp,.mp4,.webm,.mov,.wav,.mp3,.flac,.txt,.json,.jsonl"
                className="hidden"
                onChange={(e) => {
                  handleDatasetUpload(e.target.files);
                  e.target.value = '';
                }}
              />
            )}

            {/* the loop cursor only matters when the loader remembers where it stopped */}
            {spec.type === 'dataset_loader' && (params.iteration_mode === 'continuous_loop' || Boolean(params.resume_cursor)) && (
              <div className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl border border-slate-800 bg-slate-900/60">
                <div className="text-[10.5px] font-mono text-slate-300">
                  {t('layout.cursor')}{' '}
                  <span className="text-violet-300 font-semibold">
                    {cursorInfo ? `${cursorInfo.cursor}${cursorInfo.total > 0 ? ` / ${cursorInfo.total}` : ''}` : '0'}
                  </span>
                </div>
                <button
                  type="button"
                  disabled={resettingCursor}
                  onClick={handleResetCursor}
                  className="flex items-center gap-1 px-2 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-[10px] font-medium text-amber-300 cursor-pointer disabled:opacity-50"
                  title={t('layout.cursor_reset_hint')}
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>{t('layout.cursor_reset')}</span>
                </button>
              </div>
            )}

            {/* Architecture & Tensor Compatibility Contract Card */}
            {activeArchInfo && (
              <div className="p-3 rounded-xl bg-indigo-500/8 border border-indigo-500/30 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold text-indigo-300">
                    <Layers className="w-3.5 h-3.5" />
                    <span>Architecture &amp; Tensor Contract</span>
                  </div>
                  {Boolean(activeArchInfo.params) && (
                    <span className="px-1.5 py-0.5 rounded bg-indigo-500/20 text-[10px] font-mono text-indigo-200">
                      {String(activeArchInfo.params)}
                    </span>
                  )}
                </div>

                <div className="grid grid-cols-2 gap-1.5 text-[10px]">
                  {Boolean(activeArchInfo.layers) && (
                    <div className="col-span-2 p-1.5 rounded-lg bg-slate-950/80 border border-slate-800/80">
                      <span className="text-slate-500 block text-[9px] uppercase">Layers / Structure</span>
                      <span className="font-mono text-slate-200">{String(activeArchInfo.layers)}</span>
                    </div>
                  )}
                  {Boolean(activeArchInfo.output_shape || activeArchInfo.input_latent_shape || activeArchInfo.input_shape) && (
                    <div className="col-span-2 p-1.5 rounded-lg bg-slate-950/80 border border-slate-800/80">
                      <span className="text-slate-500 block text-[9px] uppercase">Tensor Shape</span>
                      <span className="font-mono text-cyan-300">
                        {String(
                          activeArchInfo.output_shape ||
                            activeArchInfo.input_latent_shape ||
                            activeArchInfo.input_shape
                        )}
                      </span>
                    </div>
                  )}
                  {activeArchInfo.latent_channels != null && (
                    <div className="p-1.5 rounded-lg bg-slate-950/80 border border-slate-800/80">
                      <span className="text-slate-500 block text-[9px] uppercase">Latent Channels</span>
                      <span className="font-mono text-emerald-300 font-semibold">
                        {String(activeArchInfo.latent_channels)}ch
                      </span>
                    </div>
                  )}
                  {Boolean(activeArchInfo.spatial_compression) && (
                    <div className="p-1.5 rounded-lg bg-slate-950/80 border border-slate-800/80">
                      <span className="text-slate-500 block text-[9px] uppercase">Compression</span>
                      <span className="font-mono text-slate-200">
                        {String(activeArchInfo.spatial_compression)}
                        {activeArchInfo.temporal_compression ? ` / ${String(activeArchInfo.temporal_compression)}` : ''}
                      </span>
                    </div>
                  )}
                  {activeArchInfo.hidden_dim != null && Number(activeArchInfo.hidden_dim) > 0 && (
                    <div className="p-1.5 rounded-lg bg-slate-950/80 border border-slate-800/80">
                      <span className="text-slate-500 block text-[9px] uppercase">Hidden Dim</span>
                      <span className="font-mono text-violet-300 font-semibold">
                        {String(activeArchInfo.hidden_dim)}d
                      </span>
                    </div>
                  )}
                  {Boolean(activeArchInfo.patch_size) && (
                    <div className="p-1.5 rounded-lg bg-slate-950/80 border border-slate-800/80">
                      <span className="text-slate-500 block text-[9px] uppercase">Patch / RoPE</span>
                      <span className="font-mono text-slate-200">
                        {String(activeArchInfo.patch_size)}
                        {activeArchInfo.rope ? ` · ${String(activeArchInfo.rope)}` : ''}
                      </span>
                    </div>
                  )}
                  {activeArchInfo.expected_vae_channels != null && (
                    <div className="p-1.5 rounded-lg bg-slate-950/80 border border-slate-800/80">
                      <span className="text-slate-500 block text-[9px] uppercase">Expects VAE</span>
                      <span className="font-mono text-emerald-300 font-semibold">
                        {String(activeArchInfo.expected_vae_channels)}ch
                      </span>
                    </div>
                  )}
                  {activeArchInfo.expected_text_dim != null && (
                    <div className="p-1.5 rounded-lg bg-slate-950/80 border border-slate-800/80">
                      <span className="text-slate-500 block text-[9px] uppercase">Expects Text</span>
                      <span className="font-mono text-violet-300 font-semibold">
                        {String(activeArchInfo.expected_text_dim)}d
                      </span>
                    </div>
                  )}
                </div>

                {Array.isArray(activeArchInfo.compatible_with) && activeArchInfo.compatible_with.length > 0 && (
                  <div className="pt-1 flex flex-wrap items-center gap-1">
                    <span className="text-[9px] uppercase tracking-wider text-slate-500 mr-1">Matches:</span>
                    {(activeArchInfo.compatible_with as string[]).map((target) => (
                      <span
                        key={target}
                        className="px-1.5 py-0.5 rounded-md bg-emerald-500/15 border border-emerald-500/30 text-[10px] font-mono text-emerald-300"
                      >
                        {target}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Dynamic Parameters List with Tooltips */}
            {referenceBackbone && (
              <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-2 text-[11px] text-slate-400">
                <div className="font-semibold text-slate-200">{t('references.training')}</div>
                <p>{t('references.training_help')}</p>
              </div>
            )}
            <div className="space-y-3">
              {visibleParams.map((p) => {
                const val = params[p.name] ?? p.default;
                const sampling = p.name === 'atlas_trace_every';
                const localizedLabel = sampling ? t('atlas.interval') : tParamLabel(p.label);
                const rawTooltip = p.description || FALLBACK_TOOLTIPS[p.name] || '';
                const choiceHelp = p.option_help?.[String(val)];
                const tooltipText = rawTooltip
                  ? [tParamTooltip(rawTooltip), choiceHelp && (tParamTooltip(choiceHelp) !== choiceHelp || locale === 'en') ? tParamTooltip(choiceHelp) : ''].filter(Boolean).join(' ')
                  : `${localizedLabel} (${tNodeTitle(spec.type, spec.title)})`;
                return (
                  <div key={p.name} className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <label className="text-[11px] font-medium text-slate-300">
                          {localizedLabel}
                        </label>
                        <ParamTooltip text={sampling ? t('atlas.resourceHelp') : tooltipText} />
                      </div>
                      {p.kind === 'boolean' && (
                        <button
                          type="button"
                          onClick={() => onParamChange(nodeId, p.name, !Boolean(val))}
                          className={`w-9 h-5 rounded-full transition-colors p-0.5 cursor-pointer ${
                            Boolean(val) ? 'bg-indigo-500' : 'bg-slate-700'
                          }`}
                        >
                          <div
                            className={`w-4 h-4 rounded-full bg-white transition-transform ${
                              Boolean(val) ? 'translate-x-4' : 'translate-x-0'
                            }`}
                          />
                        </button>
                      )}
                    </div>

                    {p.kind === 'select' && !p.option_groups && (
                      <CustomSelect
                        value={String(val ?? '')}
                        options={p.options || []}
                        accent={spec.accent}
                        onChange={(newVal) => onParamChange(nodeId, p.name, newVal)}
                      />
                    )}
                    {p.kind === 'select' && p.option_groups && (
                      <FamilyFilter
                        options={p.options || []}
                        groups={p.option_groups}
                        value={String(val ?? '')}
                        preferred={graphFamily}
                      >
                        {(visible) => (
                          <CustomSelect
                            value={String(val ?? '')}
                            options={visible}
                            accent={spec.accent}
                            onChange={(newVal) => onParamChange(nodeId, p.name, newVal)}
                          />
                        )}
                      </FamilyFilter>
                    )}

                    {p.editor && (
                      <ListField param={p} params={params} value={String(val ?? '')} onChange={(next) => onParamChange(nodeId, p.name, next)} />
                    )}

                    {!p.editor && p.kind === 'string' && (() => {
                      const pathCfg = getPathFieldConfig(spec.type, p.name, params);
                      if (!pathCfg && isColorParam(p.name, p.default, val)) {
                        const rawStr = String(val ?? '');
                        const pickerHex = toPickerHex(rawStr, toPickerHex(String(p.default ?? '#000000')));
                        const alphaSuffix = /^#[0-9a-fA-F]{8}$/.test(rawStr.trim()) ? rawStr.trim().slice(7) : '';
                        return (
                          <div className="flex items-center gap-2">
                            <input
                              type="text"
                              value={rawStr}
                              placeholder={p.placeholder || '#000000'}
                              title={rawStr}
                              onChange={(e) => onParamChange(nodeId, p.name, e.target.value)}
                              className="flex-1 min-w-0 rounded-xl bg-slate-900/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-600 focus:outline-none focus:border-indigo-400 font-mono"
                            />
                            <label
                              className="relative flex items-center justify-center w-9 h-9 shrink-0 rounded-xl border border-slate-700/80 bg-slate-900/90 cursor-pointer overflow-hidden hover:border-indigo-400 transition-colors"
                              title={pickerHex}
                            >
                              <span
                                className="w-6 h-6 rounded-md border border-white/15 shadow-inner"
                                style={{ backgroundColor: pickerHex }}
                              />
                              <input
                                type="color"
                                value={pickerHex}
                                onChange={(e) => onParamChange(nodeId, p.name, `${e.target.value}${alphaSuffix}`)}
                                className="absolute inset-0 opacity-0 cursor-pointer w-full h-full"
                              />
                            </label>
                          </div>
                        );
                      }
                      if (!pathCfg) {
                        return (
                          <input
                            type="text"
                            value={String(val ?? '')}
                            placeholder={p.placeholder}
                            ref={showPathEnd}
                            onBlur={(e) => showPathEnd(e.currentTarget)}
                            title={String(val ?? '')}
                            onChange={(e) => onParamChange(nodeId, p.name, e.target.value)}
                            className="w-full rounded-xl bg-slate-900/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-600 focus:outline-none focus:border-indigo-400 font-mono"
                          />
                        );
                      }
                      const currentPath = String(val || '').trim();
                      const multipleFolders = p.name === 'guide_folder' && params.guide_mode === 'multi_control_folders';
                      const folders = multipleFolders ? currentPath.split(',').map((path) => path.trim()).filter(Boolean) : [];
                      const datasetRelative = p.name === 'caption_json_file' && !/^(?:\.\/workspace\/|\/|[A-Za-z]:[\\/]|\\\\)/.test(currentPath);
                      const initialPath = (datasetRelative ? '' : multipleFolders ? folders[folders.length - 1] : currentPath) || pathCfg.initialDir;
                      return (
                        <div className="flex items-center gap-1.5">
                          <input
                            type="text"
                            value={String(val ?? '')}
                            placeholder={p.placeholder}
                            onChange={(e) => onParamChange(nodeId, p.name, e.target.value)}
                            className="flex-1 min-w-0 rounded-xl bg-slate-900/90 border border-slate-700/80 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-600 focus:outline-none focus:border-indigo-400 font-mono"
                          />
                          <button
                            type="button"
                            onClick={() =>
                              setFsPicker({
                                paramName: p.name,
                                label: localizedLabel,
                                mode: pathCfg.mode,
                                initialPath,
                                acceptExts: pathCfg.acceptExts,
                                forOutput: spec.type === 'model_save' || /output|backup|save|cache_dir|log_dir/i.test(p.name),
                                onPicked: multipleFolders
                                  ? (path) => onParamChange(nodeId, p.name, [...new Set([...folders, path])].join(', '))
                                  : undefined,
                              })
                            }
                            className="shrink-0 p-2 rounded-xl bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-500/40 text-cyan-200 cursor-pointer transition-colors"
                            title={t('fp.title')}
                            aria-label={`Browse or upload for ${p.label}`}
                          >
                            <FolderOpen className="w-3.5 h-3.5" />
                          </button>
                          {onOpenFileManager && (
                            <button
                              type="button"
                              onClick={() =>
                                onOpenFileManager(initialPath)
                              }
                              className="shrink-0 p-2 rounded-xl bg-amber-600/20 hover:bg-amber-600/35 border border-amber-500/40 text-amber-200 cursor-pointer transition-colors"
                              title="Open this folder in full Workspace File Manager (view images, copy/edit captions & manage files)"
                              aria-label={`Open ${p.label} in File Manager`}
                            >
                              <ExternalLink className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      );
                    })()}

                    {!p.editor && p.kind === 'code' && (
                      <div className="space-y-2">
                        <textarea
                          rows={3}
                          value={String(val ?? '')}
                          placeholder={p.placeholder}
                          onChange={(e) => onParamChange(nodeId, p.name, e.target.value)}
                          className="w-full rounded-xl bg-slate-950 border border-rose-500/35 px-3 py-2 font-mono text-xs text-rose-200 focus:outline-none focus:border-rose-400 resize-none"
                        />

                        {p.name === 'test_prompts' && (
                          <div className="space-y-2">
                            <div className="flex items-center gap-1.5 flex-wrap">
                              <button
                                type="button"
                                onClick={() => {
                                  const next = !promptPickerOpen;
                                  setPromptPickerOpen(next);
                                  if (next) void loadDatasetPrompts();
                                }}
                                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-indigo-500/20 hover:bg-indigo-500/35 border border-indigo-400/40 text-[11px] font-medium text-indigo-200 cursor-pointer transition-colors"
                              >
                                <Sparkles className="w-3 h-3 text-indigo-300" />
                                <span>{promptPickerOpen ? 'Hide Dataset Prompts' : 'Pick Prompt from Dataset'}</span>
                              </button>
                              {onOpenFileManager && (
                                <button
                                  type="button"
                                  onClick={() => onOpenFileManager(activeDatasetPath || 'datasets')}
                                  className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-amber-500/15 hover:bg-amber-500/30 border border-amber-400/35 text-[11px] font-medium text-amber-200 cursor-pointer transition-colors"
                                  title="Open dataset folder in full File Manager"
                                >
                                  <ExternalLink className="w-3 h-3" />
                                  <span>Open Dataset</span>
                                </button>
                              )}
                            </div>

                            {promptPickerOpen && (
                              <div className="rounded-xl bg-slate-950 border border-slate-800 p-2 space-y-1.5 max-h-60 overflow-y-auto">
                                <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 px-1">
                                  <span className="truncate">
                                    Dataset: {activeDatasetPath || './workspace/datasets'}
                                  </span>
                                  <span>{datasetPrompts.length} caption(s)</span>
                                </div>
                                {loadingPrompts ? (
                                  <div className="py-4 flex items-center justify-center gap-1.5 text-[11px] text-slate-400">
                                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                    <span>Scanning captions...</span>
                                  </div>
                                ) : datasetPrompts.length === 0 ? (
                                  <div className="py-3 text-center text-[11px] text-slate-500">
                                    No .txt captions found in this dataset folder. Click <strong>Open Dataset</strong> to browse other folders.
                                  </div>
                                ) : (
                                  datasetPrompts.map((item) => {
                                    const justAdded = addedPromptRel === item.rel_path;
                                    return (
                                      <div
                                        key={item.rel_path}
                                        className="p-1.5 rounded-lg bg-slate-900/90 hover:bg-slate-800/90 border border-slate-800 flex items-start gap-2 transition-colors"
                                      >
                                        {item.image_rel_path && (
                                          <img
                                            src={`/api/fs/preview?path=${encodeURIComponent(item.image_rel_path)}`}
                                            alt={item.name}
                                            loading="lazy"
                                            className="w-10 h-10 rounded-md object-cover border border-slate-700 shrink-0 bg-slate-950"
                                          />
                                        )}
                                        <div className="min-w-0 flex-1 space-y-0.5">
                                          <div className="text-[10px] font-mono text-slate-400 truncate">
                                            {item.name}
                                          </div>
                                          <p className="text-[11px] text-slate-200 line-clamp-2 leading-snug">
                                            {item.caption}
                                          </p>
                                        </div>
                                        <button
                                          type="button"
                                          onClick={() => {
                                            const cur = String(val ?? '').trim();
                                            const singleLine = item.caption.replace(/\s*\n+\s*/g, ' ').trim();
                                            const nextVal = cur ? `${cur}\n${singleLine}` : singleLine;
                                            onParamChange(nodeId, p.name, nextVal);
                                            setAddedPromptRel(item.rel_path);
                                            setTimeout(() => setAddedPromptRel((prev) => (prev === item.rel_path ? null : prev)), 1400);
                                          }}
                                          className={`shrink-0 px-2 py-1 rounded-md text-[10px] font-semibold cursor-pointer transition-colors ${
                                            justAdded
                                              ? 'bg-emerald-500/25 border border-emerald-400/50 text-emerald-200'
                                              : 'bg-indigo-600/30 hover:bg-indigo-600/50 border border-indigo-400/40 text-indigo-100'
                                          }`}
                                        >
                                          {justAdded ? 'Added ✓' : '+ Add'}
                                        </button>
                                      </div>
                                    );
                                  })
                                )}
                              </div>
                            )}
                          </div>
                        )}

                        {spec.type === 'custom_loss' && p.name === 'formula' && (
                          <div className="p-2.5 rounded-xl bg-slate-950/90 border border-slate-800 space-y-2">
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-[10px] uppercase tracking-wider font-semibold text-rose-300">
                                Formula Builder &amp; Ops
                              </span>
                              <button
                                type="button"
                                onClick={() => setShowFormulaDocs((v) => !v)}
                                className="text-[10px] font-medium text-sky-300 hover:text-sky-200 underline cursor-pointer"
                              >
                                {showFormulaDocs ? 'Hide Docs' : 'Docs & Parameters'}
                              </button>
                            </div>

                            {/* One-click presets */}
                            <div className="space-y-1">
                              <div className="text-[9px] text-slate-500 uppercase">Presets (click to apply)</div>
                              <div className="flex flex-wrap gap-1">
                                {[
                                  { label: 'MSE', formula: 'mse(pred, target)' },
                                  { label: 'MSE + Charbonnier', formula: '0.85 * mse(pred, target) + 0.15 * charbonnier(pred, target)' },
                                  { label: 'Huber + L1', formula: '0.75 * huber(pred, target) + 0.25 * l1(pred, target)' },
                                  { label: 'MSE + Cosine', formula: '0.80 * mse(pred, target) + 0.20 * cosine(pred, target)' },
                                  { label: 'Weighted Smooth L1', formula: 'weight * smooth_l1(pred, target)' },
                                ].map((preset) => (
                                  <button
                                    key={preset.label}
                                    type="button"
                                    onClick={() => onParamChange(nodeId, p.name, preset.formula)}
                                    className="px-2 py-0.5 rounded-md bg-rose-500/15 hover:bg-rose-500/30 border border-rose-500/30 text-[10px] font-medium text-rose-200 cursor-pointer transition-colors"
                                    title={preset.formula}
                                  >
                                    {preset.label}
                                  </button>
                                ))}
                              </div>
                            </div>

                            {/* Clickable math functions */}
                            <div className="space-y-1">
                              <div className="text-[9px] text-slate-500 uppercase">Functions (click to append)</div>
                              <div className="flex flex-wrap gap-1">
                                {[
                                  { fn: 'mse(pred, target)', name: 'mse', sig: 'mse(a, b)', doc: 'Mean Squared Error (L2). Standard loss for Flow Matching & diffusion.' },
                                  { fn: 'l1(pred, target)', name: 'l1', sig: 'l1(a, b)', doc: 'Mean Absolute Error. Preserves sharper edges and resists outlier captions.' },
                                  { fn: 'charbonnier(pred, target)', name: 'charbonnier', sig: 'charbonnier(a, b, eps=1e-3)', doc: 'Smooth differentiable L1: sqrt((a-b)² + eps²). Sharper textures than MSE without L1 gradient jitter.' },
                                  { fn: 'huber(pred, target)', name: 'huber', sig: 'huber(a, b, delta=1.0)', doc: 'Quadratic for |err| < delta, linear above. Stabilizes noisy samples/outliers.' },
                                  { fn: 'smooth_l1(pred, target)', name: 'smooth_l1', sig: 'smooth_l1(a, b)', doc: 'Smooth L1 loss — balanced outlier robustness.' },
                                  { fn: 'cosine(pred, target)', name: 'cosine', sig: 'cosine(a, b)', doc: '1 - cosine_similarity(a, b). Aligns direction of latent/feature vectors.' },
                                  { fn: 'mean(abs(pred - target))', name: 'mean/abs', sig: 'mean(x), abs(x)', doc: 'Tensor mean reduction & elementwise absolute value.' },
                                  { fn: 'sqrt(mse(pred, target))', name: 'sqrt', sig: 'sqrt(x)', doc: 'Elementwise square root (e.g. RMSE).' },
                                  { fn: 'clamp(pred, -1, 1)', name: 'clamp', sig: 'clamp(x, min_val, max_val)', doc: 'Clamps tensor values into [min_val, max_val].' },
                                ].map((item) => (
                                  <button
                                    key={item.name}
                                    type="button"
                                    onClick={() => {
                                      const cur = String(val ?? '').trim();
                                      const next = cur ? `${cur} + 0.1 * ${item.fn}` : item.fn;
                                      onParamChange(nodeId, p.name, next);
                                    }}
                                    className="px-1.5 py-0.5 rounded bg-slate-900 hover:bg-indigo-500/25 border border-slate-700/80 hover:border-indigo-400/50 text-[10px] font-mono text-indigo-200 cursor-pointer transition-colors"
                                    title={`${item.sig} — ${item.doc}`}
                                  >
                                    {item.name}
                                  </button>
                                ))}
                              </div>
                            </div>

                            {/* Expandable Inline Docs & Expected Parameters Reference */}
                            {showFormulaDocs && (
                              <div className="pt-2 border-t border-slate-800 space-y-1.5 max-h-56 overflow-y-auto pr-1">
                                {[
                                  { sig: 'mse(a, b)', fn: 'mse(pred, target)', doc: 'Mean Squared Error (L2). Standard loss for Flow Matching & diffusion.' },
                                  { sig: 'l1(a, b)', fn: 'l1(pred, target)', doc: 'Mean Absolute Error. Preserves sharper edges and resists outlier captions.' },
                                  { sig: 'charbonnier(a, b, eps=1e-3)', fn: 'charbonnier(pred, target)', doc: 'Differentiable smooth L1: sqrt((a-b)² + eps²). Sharper textures than MSE without L1 gradient jitter.' },
                                  { sig: 'huber(a, b, delta=1.0)', fn: 'huber(pred, target, 1.0)', doc: 'Quadratic for |err| < delta, linear for large errors. Stabilizes noisy datasets.' },
                                  { sig: 'smooth_l1(a, b)', fn: 'smooth_l1(pred, target)', doc: 'Balanced Smooth L1 between L2 and L1.' },
                                  { sig: 'cosine(a, b)', fn: 'cosine(pred, target)', doc: '1 - cosine_similarity(a, b). Enforces directional alignment of latent vectors.' },
                                  { sig: 'clamp(x, min, max)', fn: 'clamp(pred, -1, 1)', doc: 'Clamps tensor values into [min, max].' },
                                  { sig: 'mean(x) / abs(x) / sqrt(x) / log(x) / exp(x)', fn: 'sqrt(mse(pred, target))', doc: 'Elementwise math ops and tensor reductions for custom expressions.' },
                                ].map((row) => (
                                  <div
                                    key={row.sig}
                                    className="p-1.5 rounded-lg bg-slate-900/90 border border-slate-800/80 space-y-0.5"
                                  >
                                    <div className="flex items-center justify-between gap-2">
                                      <code className="text-[10px] font-mono text-sky-300 font-semibold">{row.sig}</code>
                                      <button
                                        type="button"
                                        onClick={() => {
                                          const cur = String(val ?? '').trim();
                                          onParamChange(nodeId, p.name, cur ? `${cur} + 0.1 * ${row.fn}` : row.fn);
                                        }}
                                        className="text-[9px] px-1.5 py-0.5 rounded bg-indigo-500/20 hover:bg-indigo-500/35 text-indigo-200 cursor-pointer shrink-0"
                                      >
                                        + Insert
                                      </button>
                                    </div>
                                    <div className="text-[10px] text-slate-400 leading-snug">{row.doc}</div>
                                  </div>
                                ))}
                              </div>
                            )}

                            {/* Clickable variables */}
                            <div className="space-y-1">
                              <div className="text-[9px] text-slate-500 uppercase">Variables (available tensors)</div>
                              <div className="flex flex-wrap gap-1">
                                {[
                                  { v: 'pred', doc: 'Model prediction (velocity / x0 / noise)' },
                                  { v: 'target', doc: 'Ground-truth target tensor' },
                                  { v: 'noise', doc: 'Sampled Gaussian noise tensor' },
                                  { v: 'latent', doc: 'Clean VAE latent tensor' },
                                  { v: 'guide', doc: 'Guide / control reference latent' },
                                  { v: 'weight', doc: 'Timestep / SNR weighting scalar' },
                                  { v: 'step', doc: 'Current training step integer' },
                                ].map((item) => (
                                  <button
                                    key={item.v}
                                    type="button"
                                    onClick={() => {
                                      const cur = String(val ?? '');
                                      onParamChange(nodeId, p.name, cur ? `${cur} ${item.v}` : item.v);
                                    }}
                                    className="px-1.5 py-0.5 rounded bg-slate-900 hover:bg-emerald-500/20 border border-slate-800 hover:border-emerald-500/40 text-[10px] font-mono text-emerald-300 cursor-pointer"
                                    title={item.doc}
                                  >
                                    {item.v}
                                  </button>
                                ))}
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {sampling && <CaptureInterval value={Number(val ?? 0)} change={n=>onParamChange(nodeId,p.name,n)} />}
                    {!sampling && (p.kind === 'integer' || p.kind === 'number') && (
                      <input
                        type="number"
                        value={Number(val ?? 0)}
                        min={p.min}
                        max={p.max}
                        step={p.step ?? (p.kind === 'integer' ? 1 : 0.0001)}
                        onChange={(e) =>
                          onParamChange(
                            nodeId,
                            p.name,
                            p.kind === 'integer'
                              ? parseInt(e.target.value, 10) || 0
                              : parseFloat(e.target.value) || 0
                          )
                        }
                        className="w-full rounded-xl bg-slate-900/90 border border-slate-700/80 px-3 py-2 text-xs font-mono text-slate-100 focus:outline-none focus:border-indigo-400"
                      />
                    )}
                  </div>
                );
              })}
            </div>
          </>
        ) : (
          <>
            {/* Live Module KPIs */}
            <div className="grid grid-cols-2 gap-2">
              <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="flex items-center gap-1.5 text-[10px] text-slate-400">
                  <Clock className="w-3 h-3 text-sky-400" />
                  <span>Load Time</span>
                </div>
                <div className="text-sm font-mono font-semibold text-white mt-1">
                  {metric && typeof metric.load_ms === 'number' ? `${metric.load_ms} ms` : '—'}
                </div>
              </div>

              <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="flex items-center gap-1.5 text-[10px] text-slate-400">
                  <Gauge className="w-3 h-3 text-emerald-400" />
                  <span>Step Time</span>
                </div>
                <div className="text-sm font-mono font-semibold text-white mt-1">
                  {metric && typeof metric.step_ms === 'number' ? `${metric.step_ms} ms` : '—'}
                </div>
              </div>

              <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="flex items-center gap-1.5 text-[10px] text-slate-400">
                  <Cpu className="w-3 h-3 text-amber-400" />
                  <span>Module VRAM</span>
                </div>
                <div className="text-sm font-mono font-semibold text-white mt-1">
                  {metric && typeof metric.vram_mb === 'number' ? `${metric.vram_mb} MB` : '—'}
                </div>
              </div>

              <div className="p-2.5 rounded-xl bg-slate-900/80 border border-slate-800">
                <div className="text-[10px] text-slate-400 truncate">
                  {metric?.primary_label || 'Primary Metric'}
                </div>
                <div className="text-sm font-mono font-semibold mt-1" style={{ color: spec.accent }}>
                  {metric?.primary_value || '—'}
                </div>
              </div>
            </div>

            {/* Module-specific Live Chart */}
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-[10px] uppercase tracking-wider font-semibold text-slate-400">
                  Module Metric Chart
                </span>
                {metric?.chart_key && (
                  <span className="text-[10px] font-mono text-slate-500">{metric.chart_key}</span>
                )}
              </div>
              <AreaChart values={history.length ? history : storedValues} color={spec.accent} />
            </div>

            <NodeHistory key={JSON.stringify([tabId, nodeId])} onDeleted={onHistoryDeleted} tabId={tabId} nodeId={nodeId} color={spec.accent} refresh={historyKey} onLatest={setStoredValues} />

            {/* Module Details Breakdown */}
            <div>
              <div className="text-[10px] uppercase tracking-wider font-semibold text-slate-400 mb-1.5">
                Live Module Telemetry
              </div>
              <div className="rounded-xl bg-slate-950/70 border border-slate-800/80 divide-y divide-slate-800/60">
                {metric?.details && Object.keys(metric.details).length > 0 ? (
                  Object.entries(metric.details).map(([k, v]) => (
                    <div key={k} className="px-3 py-2 flex items-center justify-between gap-2 text-[11px]">
                      <span className="text-slate-400 font-mono">{k}</span>
                      <span className="text-slate-200 font-mono truncate max-w-[150px]" title={String(v)}>
                        {String(v)}
                      </span>
                    </div>
                  ))
                ) : (
                  <div className="px-3 py-3 text-[11px] text-slate-600 text-center">
                    {t('inspector.no_telemetry')}
                  </div>
                )}
              </div>
            </div>
          </>
        )}
      </div>

      {fsPicker && (
        <WorkspaceFilePickerModal
          open={true}
          title={`${fsPicker.label} — Browse / Upload`}
          mode={fsPicker.mode}
          initialPath={fsPicker.initialPath}
          acceptExts={fsPicker.acceptExts}
          referenceSelection={fsPicker.referenceSelection}
          forOutput={fsPicker.forOutput}
          allowCachedWeights={spec.type === 'model_file' && fsPicker.paramName === 'path'}
          onSelect={(selectedPath) => (fsPicker.onPicked ? fsPicker.onPicked(selectedPath) : onParamChange(nodeId, fsPicker.paramName, selectedPath))}
          onClose={() => setFsPicker(null)}
        />
      )}
    </aside>
  );
  if (!modal) return inspector;
  return (
    <dialog ref={dialog} aria-modal="true" aria-label={customTitle || tNodeTitle(spec.type, spec.title)}
      className="m-auto w-[min(36rem,94vw)] h-[min(48rem,90dvh)] bg-transparent rounded-2xl shadow-2xl backdrop:bg-black/60"
      onKeyDown={event => event.stopPropagation()}
      onCancel={event => {
        event.preventDefault();
        if (fsPicker) setFsPicker(null);
        else onClose();
      }}
      onClick={event => {
        if (event.target === event.currentTarget && !fsPicker) onClose();
      }}>
      {inspector}
    </dialog>
  );
}
