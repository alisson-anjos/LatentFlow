export interface PortSpec {
  id: string;
  label: string;
  port_type: string;
  required: boolean;
  color: string;
  description?: string;
}

export interface ParamSpec {
  name: string;
  label: string;
  kind: 'string' | 'number' | 'integer' | 'boolean' | 'select' | 'code' | 'mapping';
  default: unknown;
  options?: string[];
  option_help?: Record<string, string>;
  option_groups?: Record<string, string>;
  editor?: '' | 'clips' | 'numbers' | 'ranges' | 'words' | 'levels' | 'weights';
  suggestions?: string[];
  min?: number;
  max?: number;
  step?: number;
  placeholder?: string;
  description?: string;
  visible_when?: Record<string, unknown[]>;
  group?: string;
}

export interface NodeValidationState {
  fromGraph?: boolean;
  status: 'idle' | 'checking' | 'valid' | 'warning' | 'error';
  message?: string;
  stats?: Record<string, number>;
}

export interface NodeSpec {
  type: string;
  /** what the node attaches to every item of the stream */
  adds?: '' | 'guide' | 'reference';
  title: string;
  category:
    | 'Data'
    | 'Image · Dimension'
    | 'Image · Adjust'
    | 'Image · Filter'
    | 'Image · Channels'
    | 'Image · Compose'
    | 'Dataset'
    | 'Captions'
    | 'AI Loop'
    | 'Encoders'
    | 'Models'
    | 'Model Architect'
    | 'Model Tools'
    | 'Compute'
    | 'Training'
    | 'Observability';
  icon: string;
  accent: string;
  description: string;
  inputs: PortSpec[];
  outputs: PortSpec[];
  params: ParamSpec[];
}

export interface LiveGpuStat {
  index: number;
  name: string;
  util_pct: number;
  vram_used_mb: number;
  vram_total_mb: number;
  vram_pct: number;
  temp_c: number;
  power_w: number;
  power_limit_w: number;
  /** memory held by live tensors of the Studio's own process (absent when it has not used this GPU) */
  studio_allocated_mb?: number;
  /** memory PyTorch keeps reserved for the Studio (allocated + cached blocks) */
  studio_reserved_mb?: number;
}

export interface LiveSystemStats {
  gpus: LiveGpuStat[];
  ram: { used_gb: number; total_gb: number; pct: number };
  cpu: { cores: number; load_1m: number; pct: number };
  /** a run is active: its models are in use and memory cannot be freed */
  studio_busy?: boolean;
}

export interface WorkflowTemplateDef {
  /** base models of the workflow, derived by the server from its backbones */
  model_tags?: string[];
  availability?: { runnable: boolean; missing: string[]; needs: string[] };
  id: string;
  name: string;
  model_family?: string;
  family?: string;
  modality: 'image' | 'video' | 'mixed' | 'text' | 'vlm_image_text';
  badge?: string;
  vram?: string;
  tags?: string[];
  description?: string;
  tagline?: string;
  nodes: {
    id: string;
    type: string;
    position: { x: number; y: number };
    params: Record<string, unknown>;
  }[];
  edges: {
    id: string;
    source: string;
    sourceHandle: string;
    target: string;
    targetHandle: string;
  }[];
}

export interface HardwareInfo {
  gpu_count: number;
  gpus: {
    index: number;
    name: string;
    vram_total_mb: number;
    compute_capability: string;
  }[];
  torch_available: boolean;
  torch_version: string | null;
  cuda_available: boolean;
  multi_gpu_ready: boolean;
}

export interface NodeMetricSnapshot {
  load_ms: number;
  step_ms: number;
  elapsed_s?: number | null;
  vram_mb: number;
  primary_label: string;
  primary_value: string;
  secondary_label?: string;
  secondary_value?: string;
  chart_key: string;
  chart_value: number;
  preview_image?: string | null;
  guide_image?: string | null;
  guide_items?: {
    label: string;
    kind: 'image' | 'video' | 'audio';
    src?: string | null;
    duration?: string;
    filename?: string;
    folder?: string;
  }[];
  detail?: string;
  details: Record<string, unknown>;
}

export interface LossTermSnapshot {
  label: string;
  color: string;
  raw: number;
  weight: number;
  weighted: number;
}

export interface AlignmentPoint {
  label: string;
  tx: number;
  ty: number;
  tz?: number;
  bx: number;
  by: number;
  bz?: number;
  dx: number;
  dy: number;
  dz?: number;
  cos: number;
  top1?: boolean;
}

export interface StepSampleMedia {
  name: string;
  path: string;
  kind: 'image' | 'video' | 'audio' | 'text' | 'other';
  folder?: string;
}

export interface StepSampleRef extends StepSampleMedia {
  caption?: string;
  references?: StepSampleMedia[];
}

export interface StepMetric {
  step_samples?: StepSampleRef[] | null;
  step: number;
  max_steps: number;
  loss: number;
  grad_norm: number;
  lr: number;
  psnr: number;
  vram_mb: number;
  step_ms: number;
  elapsed_s?: number | null;
  sample_name?: string | null;
  sample_path?: string | null;
  gpu_temp?: number | null;
  gpu_power?: number | null;
  block_grads?: number[] | null;
  atlas_step?: number;
  alignment_points?: AlignmentPoint[] | null;
  created_at?: number | null;
  loss_breakdown?: Record<string, LossTermSnapshot>;
  per_node?: Record<string, NodeMetricSnapshot>;
}

export interface SamplePreview {
  step: number;
  image: string;
  video_url?: string | null;
  preview_kind?: 'predicted_x0' | null;
  noisy_image?: string | null;
  input_image?: string | null;
  ref_images?: string[] | null;
  target_image?: string | null;
  loss?: number | null;
  timestep?: number | null;
  prompt?: string | null;
  sample_name?: string | null;
  sample_path?: string | null;
}

export interface LogEntry {
  id: string;
  level: 'info' | 'warn' | 'error';
  message: string;
  ts: string;
}

export interface ValidationIssue {
  level: 'error' | 'warning';
  message: string;
  /** lets the interface show the message in its own language */
  code?: string | null;
  args?: Record<string, string>;
  node_id?: string | null;
  edge_id?: string | null;
}

export interface DraggingPortInfo {
  portType: string;
  handleType: 'source' | 'target';
  color: string;
}

export interface FlowNodeData extends Record<string, unknown> {
  spec: NodeSpec;
  params: Record<string, unknown>;
  customTitle?: string;
  customSize?: { width: number; height: number };
  customColor?: string;
  collapsed?: boolean;
  bypassed?: boolean;
  isRunning?: boolean;
  isPulsing?: boolean;
  draggingPort?: DraggingPortInfo | null;
  nodeMetric?: NodeMetricSnapshot;
  validation?: NodeValidationState;
  latestLoss?: number;
  lossHistory?: number[];
  previewImage?: string;
  targetImage?: string;
  onParamChange?: (nodeId: string, paramName: string, value: unknown) => void;
  onValidateNode?: (nodeId: string) => void;
  onDismissError?: (nodeId: string) => void;
  onUpdateNodeMeta?: (
    nodeId: string,
    patch: Pick<FlowNodeData, 'customTitle' | 'customColor' | 'collapsed' | 'customSize'>
  ) => void;
}

export interface NoteNodeData extends Record<string, unknown> {
  title: string;
  content: string;
  color: string;
  collapsed?: boolean;
  onUpdateNote?: (nodeId: string, patch: { title?: string; content?: string; color?: string; collapsed?: boolean }) => void;
}
