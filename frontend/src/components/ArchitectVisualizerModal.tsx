import {
  Activity,
  AlertTriangle,
  ArrowDown,
  BookOpen,
  CheckCircle2,
  Cpu,
  FileCode2,
  Folder,
  FolderOpen,
  GitCompare,
  GraduationCap,
  Layers,
  Sparkles,
  X,
  Zap,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { useI18n } from '../i18n';
import { NeuralXRayCanvas, type XRayArchId } from './NeuralXRayCanvas';

interface StackSpec {
  name: string;
  block_type: string;
  num_layers: number;
  hidden_size: number;
  num_heads: number;
  num_kv_heads: number;
  attention_type: string;
  ffn_type: string;
  num_experts: number;
  top_k: number;
  shared_expert: boolean;
  norm_type: string;
  qk_norm: boolean;
  modulation: string;
  hybrid_full_every: number;
  frozen?: boolean;
  zero_init_residual?: boolean;
}

interface BlueprintData {
  name: string;
  source_preset: string;
  modality: string;
  stem: {
    stem_type: string;
    vocab_size: number;
    sensors: string;
    in_channels: number;
    guide_channels?: number;
    audio_channels?: number;
    hidden_size: number;
    pos_encoding: string;
    cond_dim: number;
    frozen?: boolean;
  };
  stacks: StackSpec[];
  head: {
    head_type: string;
    vocab_size: number;
    out_channels: number;
    objective: string;
    frozen?: boolean;
  };
}

interface SummaryData {
  name: string;
  modality: string;
  total_layers: number;
  total_params: number;
  exact_count?: boolean;
  total_params_m: number;
  trainable_params_m?: number;
  frozen_params_m?: number;
  active_params_m: number;
  est_vram_train_gb: number;
  est_vram_infer_gb: number;
  shape_trace: string[];
}

export interface StructureNode {
  name: string;
  path: string;
  params: number;
  kind?: string;
  repeat?: number;
  tensors?: Record<string, number[]>;
  children?: StructureNode[];
  truncated?: boolean;
}

export interface CheckpointStructureData {
  tree: StructureNode;
  total_params: number;
  tensors: number;
  modules: number;
  layer_kinds: Record<string, number>;
  dtypes: Record<string, number>;
  truncated: boolean;
}

export interface ArchitectureSourceFile {
  file: string;
  tensors: number;
  params_m: number;
  exact: boolean;
  edited?: boolean;
  structure?: CheckpointStructureData;
}

function formatParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

function StructureRow({ node, depth, total }: { node: StructureNode; depth: number; total: number }) {
  const [open, setOpen] = useState(depth < 2);
  const hasChildren = Boolean(node.children && node.children.length);
  const shapes = node.tensors
    ? Object.entries(node.tensors).map(([k, v]) => `${k} [${v.join(', ')}]`).join('\n')
    : '';
  const share = total > 0 ? (node.params * (node.repeat || 1)) / total : 0;
  return (
    <div>
      <button
        type="button"
        onClick={() => hasChildren && setOpen(!open)}
        title={shapes || node.path}
        className={`w-full flex items-center gap-2 py-0.5 pr-2 text-left font-mono text-[11px] rounded hover:bg-slate-800/60 ${
          hasChildren ? 'cursor-pointer' : 'cursor-default'
        }`}
        style={{ paddingLeft: depth * 14 + 4 }}
      >
        <span className="w-3 text-slate-500 shrink-0">{hasChildren ? (open ? '▾' : '▸') : '·'}</span>
        <span className="text-slate-200 truncate">{node.name}</span>
        {node.repeat && node.repeat > 1 && <span className="text-pink-300 shrink-0">×{node.repeat}</span>}
        {node.kind && <span className="px-1.5 rounded bg-slate-800 text-sky-300 shrink-0">{node.kind}</span>}
        {node.tensors && !hasChildren && (
          <span className="text-slate-500 truncate">{Object.values(node.tensors)[0]?.join('×')}</span>
        )}
        <span className="ml-auto flex items-center gap-2 shrink-0">
          <span className="h-1.5 w-16 rounded bg-slate-800 overflow-hidden">
            <span className="block h-full bg-pink-500/70" style={{ width: `${Math.min(100, share * 100)}%` }} />
          </span>
          <span className="w-16 text-right text-slate-400">
            {formatParams(node.params)}
            {node.repeat && node.repeat > 1 ? ' ea' : ''}
          </span>
        </span>
      </button>
      {open && hasChildren && (
        <div>
          {node.children!.map((child) => (
            <StructureRow key={child.path + child.name} node={child} depth={depth + 1} total={total} />
          ))}
          {node.truncated && <div className="pl-8 text-[11px] text-slate-500">…</div>}
        </div>
      )}
    </div>
  );
}

/** The exact module tree read from the checkpoint header: what the file really holds, layer by layer. */
function CheckpointStructure({
  structure,
  t,
}: {
  structure: CheckpointStructureData;
  t: (key: string, vars?: Record<string, string | number>) => string;
}) {
  const [shown, setShown] = useState(true);
  return (
    <div className="mb-4 rounded-xl border border-slate-700/70 bg-slate-950/60">
      <button
        type="button"
        onClick={() => setShown(!shown)}
        className="w-full flex flex-wrap items-center gap-2 px-3.5 py-2 text-left cursor-pointer"
      >
        <span className="text-[11px] font-semibold text-slate-100">{shown ? '▾' : '▸'} {t('arch.structure_title')}</span>
        <span className="text-[11px] text-slate-400">
          {t('arch.structure_counts', {
            modules: structure.modules,
            tensors: structure.tensors,
            params: formatParams(structure.total_params),
          })}
        </span>
        <span className="ml-auto flex flex-wrap gap-1">
          {Object.entries(structure.layer_kinds).map(([kind, count]) => (
            <span key={kind} className="px-1.5 py-0.5 rounded bg-slate-800 text-[10px] font-mono text-sky-300">
              {count}× {kind}
            </span>
          ))}
        </span>
      </button>
      {shown && (
        <div className="max-h-80 overflow-y-auto border-t border-slate-800 px-1.5 py-1.5">
          <StructureRow node={structure.tree} depth={0} total={structure.total_params} />
          <p className="px-2 pt-1.5 text-[10px] text-slate-500">
            {t('arch.structure_hint')}
            {structure.truncated ? ` ${t('arch.structure_truncated')}` : ''}
          </p>
        </div>
      )}
    </div>
  );
}

export interface InspectedArchitecture {
  parts?: Record<string, string>;
  node_id?: string;
  preset?: string;
  blueprint: BlueprintData;
  summary: SummaryData;
  source_file?: ArchitectureSourceFile;
}

export interface ArchitectureIssue {
  node_id: string;
  message: string;
}

/** Where an architecture inferred from a .safetensors file comes from, and how close the diagram is to it. */
function SourceFileNotice({
  source,
  diagramParamsM,
  t,
}: {
  source: ArchitectureSourceFile;
  diagramParamsM: number;
  t: (key: string, vars?: Record<string, string | number>) => string;
}) {
  return (
    <div
      className={`mb-4 rounded-xl border px-3.5 py-2.5 text-[11px] leading-relaxed ${
        source.exact ? 'border-sky-500/35 bg-sky-500/10 text-sky-100' : 'border-amber-500/35 bg-amber-500/10 text-amber-100'
      }`}
    >
      <div className="font-semibold">
        {t('arch.source_file', { file: source.file, tensors: source.tensors, params: source.params_m })}
      </div>
      <div className="text-slate-300">
        {source.exact ? t('arch.source_exact') : t('arch.source_inferred', { diagram: diagramParamsM, params: source.params_m })}
        {source.edited ? ` ${t('arch.source_edited')}` : ''}
      </div>
    </div>
  );
}

interface Props {
  open: boolean;
  onClose: () => void;
  architectures: InspectedArchitecture[];
  focusedId?: string;
  focusedPart?: string;
  issues?: ArchitectureIssue[];
  onExpandToCanvas?: (arch: InspectedArchitecture, warmStartPath?: string) => void;
}

interface ConceptInfo {
  title: string;
  tagline: string;
  howItWorks: string;
  usedBy: string;
  tip: string;
}

const CONCEPTS: Record<string, ConceptInfo> = {
  patch_embed_2d: {
    title: 'PatchEmbed 2D',
    tagline: 'Turns a 2D image or VAE latent grid into a sequence of tokens.',
    howItWorks:
      'A strided Conv2D chops [C, H, W] into non-overlapping P×P patches and projects each patch into a hidden vector of size d. Smaller patches keep finer detail but increase token count quadratically.',
    usedBy: 'FLUX.1 / FLUX.2, Z-Image, DiT, SD3, ViT',
    tip: 'Use patch_size=2 on 16ch or 32ch VAE latents for the best speed/quality balance.',
  },
  patch_embed_3d: {
    title: 'PatchEmbed 3D (Spatio-Temporal)',
    tagline: 'Chops video [C, T, H, W] into 3D space-time cubes.',
    howItWorks:
      'A 3D convolution merges temporal and spatial neighborhoods into tokens so every Transformer layer can attend across both space and time simultaneously.',
    usedBy: 'MiniMax-H3, Wan 2.2, Sora, LTX-2',
    tip: 'Pair with RoPE 3D so the model understands frame order as well as X/Y layout.',
  },
  patch_embed_1d: {
    title: 'PatchEmbed 1D (Audio Sequence)',
    tagline: 'Compresses 1D audio latents [C, L] into temporal audio tokens.',
    howItWorks:
      'A strided Conv1D groups adjacent audio frames into tokens. Combined with Flow Matching, this generates clean speech, music, and foley.',
    usedBy: 'MiniMax-H3 Audio, Stable Audio, AudioLDM',
    tip: 'Set audio_patch_size=2 for fast training while keeping crisp transients.',
  },
  omni_av_dit: {
    title: 'Omni Audio + Video Joint DiT',
    tagline: 'Video 3D tokens + Audio 1D tokens attending to each other natively.',
    howItWorks:
      'Two parallel stems encode video and audio separately, add learned modality embeddings, and concatenate both streams into one shared Transformer backbone. Every attention layer synchronizes lip motion, impacts, and sound automatically.',
    usedBy: 'MiniMax-H3 Ref2VA / FL2VA',
    tip: 'This is how modern unified video+audio models achieve native lip-sync without a separate dubbing stage!',
  },
  guide_channels: {
    title: 'Guide / Reference Channels (Head Swap & Edit)',
    tagline: 'Concatenates clean reference latents alongside noisy target latents.',
    howItWorks:
      'Instead of generating from pure noise alone, the input stem takes [noisy_target, clean_guide] along the channel dimension. Every patch immediately sees the exact pixels/identity/pose it must preserve or swap.',
    usedBy: 'FLUX-Fill, InstructPix2Pix, Head-Swap / Character-Swap DiTs',
    tip: 'Set guide_channels = in_channels (e.g. 16 + 16) for image-to-image editing and Head Swap!',
  },
  mmdit_block: {
    title: 'MMDiT Dual-Stream Block',
    tagline: 'Separate weights for Image and Text streams joined inside attention.',
    howItWorks:
      'Image tokens and text tokens each have their own Norm, AdaLN modulation, and FFN, but concatenate inside Joint Attention so text and visual features mix bidirectionally at every layer.',
    usedBy: 'FLUX.1, FLUX.2, Stable Diffusion 3',
    tip: 'Classic recipe: put 4–8 Dual-Stream MMDiT blocks first, then 8–16 Single-Stream DiT blocks for efficiency.',
  },
  dit_block: {
    title: 'DiT Single-Stream Block (AdaLN-Zero)',
    tagline: 'Timestep-modulated Transformer block initialized near identity.',
    howItWorks:
      'AdaLN-Zero predicts 6 scale/shift/gate vectors from the diffusion timestep. The gates start at 0 so the network begins as a clean residual pass-through, making deep models dramatically easier to train from scratch.',
    usedBy: 'Z-Image, Lumina2, Wan 2.2, MiniMax-H3, FLUX Single Blocks',
    tip: 'Always keep QK-Norm ON with bf16 to avoid attention logit spikes.',
  },
  hybrid_block: {
    title: 'Hybrid Linear + Full Attention Block',
    tagline: 'Alternates O(N) Linear Attention with Full GQA every N layers.',
    howItWorks:
      'Most layers run fast linear-time gated attention for long-context efficiency, while every 4th layer runs full Softmax GQA for sharp global recall.',
    usedBy: 'Qwen4-35B-A3B, Qwen3.5, Jamba, MiniMax-01',
    tip: 'Ideal when scaling to long token sequences or high-resolution video grids.',
  },
  moe: {
    title: 'Sparse Top-K Mixture-of-Experts (MoE)',
    tagline: 'Big model capacity at small model compute cost.',
    howItWorks:
      'A lightweight router picks only the top-K experts for each token (plus an optional always-on shared expert). Total parameters grow 4–8× while per-token FLOPs stay small.',
    usedBy: 'Qwen4-35B-A3B, DeepSeek-V3, Mixtral',
    tip: 'Keep Shared Expert ON so common features are always handled smoothly while routed experts specialize.',
  },
  flow_matching: {
    title: 'Rectified Flow Matching',
    tagline: 'Learns straight velocity paths from noise to data (v = noise − x₀).',
    howItWorks:
      'Interpolates linearly x_t = (1−t)·x₀ + t·noise and trains the model to predict the constant velocity. Straight paths let Euler sampling generate clean results in just 8–20 steps.',
    usedBy: 'FLUX.1/2, Z-Image, Wan 2.2, MiniMax-H3, SD3',
    tip: 'Best default objective for nearly all modern image, video, and audio generative models.',
  },
};

const CONCEPTS_PT: Record<string, ConceptInfo> = {
  patch_embed_2d: {
    title: 'PatchEmbed 2D',
    tagline: 'Transforma uma imagem 2D ou grade latente de VAE em uma sequência de tokens.',
    howItWorks:
      'Uma Conv2D com stride recorta [C, H, W] em patches P×P sem sobreposição e projeta cada patch em um vetor oculto de dimensão d. Patches menores preservam mais detalhes, mas aumentam o número de tokens quadraticamente.',
    usedBy: 'FLUX.1 / FLUX.2, Z-Image, DiT, SD3, ViT',
    tip: 'Use patch_size=2 em latents de 16 ou 32 canais para o melhor equilíbrio entre velocidade e nitidez.',
  },
  patch_embed_3d: {
    title: 'PatchEmbed 3D (Espaço-Temporal)',
    tagline: 'Recorta vídeo [C, T, H, W] em cubos 3D de espaço e tempo.',
    howItWorks:
      'Uma convolução 3D agrupa vizinhanças espaciais e temporais em tokens, permitindo que cada camada Transformer faça atenção simultânea entre espaço e tempo.',
    usedBy: 'MiniMax-H3, Wan 2.2, Sora, LTX-2',
    tip: 'Combine com RoPE 3D para o modelo entender tanto a ordem dos frames quanto o layout X/Y.',
  },
  patch_embed_1d: {
    title: 'PatchEmbed 1D (Sequência de Áudio)',
    tagline: 'Comprime latents de áudio 1D [C, L] em tokens temporais de som.',
    howItWorks:
      'Uma Conv1D com stride agrupa frames adjacentes de áudio em tokens. Combinada com Flow Matching, gera fala, música e efeitos sonoros limpos.',
    usedBy: 'MiniMax-H3 Áudio, Stable Audio, AudioLDM',
    tip: 'Use audio_patch_size=2 para treinar rápido mantendo transientes nítidos.',
  },
  omni_av_dit: {
    title: 'Omni DiT Conjunto Vídeo + Áudio',
    tagline: 'Tokens 3D de vídeo e 1D de áudio interagindo nativamente em todas as camadas.',
    howItWorks:
      'Dois stems paralelos codificam vídeo e áudio separadamente, somam embeddings de modalidade e concatenam ambos no mesmo backbone Transformer. Cada camada de atenção sincroniza lábios, impactos e som automaticamente.',
    usedBy: 'MiniMax-H3 Ref2VA / FL2VA',
    tip: 'É assim que modelos unificados modernos conseguem lip-sync nativo sem precisar de dublagem separada!',
  },
  guide_channels: {
    title: 'Canais Guia / Referência (Edição e Controle)',
    tagline: 'Concatena latents limpos de referência junto ao alvo ruidoso na entrada.',
    howItWorks:
      'Em vez de gerar só a partir de ruído, o stem recebe [alvo_ruidoso, guia_limpo] na dimensão de canais. Cada patch enxerga exatamente os pixels, pose ou identidade que deve preservar ou editar.',
    usedBy: 'FLUX-Fill, InstructPix2Pix, DiTs de Edição / Troca de Sujeito',
    tip: 'Configure guide_channels = in_channels (ex: 16 + 16) para modelos de edição ou troca de rosto/sujeito!',
  },
  mmdit_block: {
    title: 'Bloco MMDiT Dual-Stream',
    tagline: 'Pesos separados para Imagem e Texto unidos dentro da atenção conjunta.',
    howItWorks:
      'Tokens de imagem e de texto têm Norm, AdaLN e FFN próprios, mas se concatenam na Atenção Conjunta para misturar semântica e visual bidirecionalmente em toda camada.',
    usedBy: 'FLUX.1, FLUX.2, Stable Diffusion 3',
    tip: 'Receita clássica: coloque 4–8 blocos Dual-Stream MMDiT no início e 8–16 blocos Single-Stream DiT depois.',
  },
  dit_block: {
    title: 'Bloco DiT Single-Stream (AdaLN-Zero)',
    tagline: 'Bloco Transformer modulado por timestep inicializado próximo à identidade.',
    howItWorks:
      'AdaLN-Zero prevê 6 vetores de escala/deslocamento/gate a partir do timestep. Os gates começam em 0, fazendo a rede iniciar como identidade residual — muito mais estável para treinar do zero.',
    usedBy: 'Z-Image, Lumina2, Wan 2.2, MiniMax-H3, FLUX Single Blocks',
    tip: 'Mantenha QK-Norm sempre LIGADO em bf16 para evitar explosões de loss.',
  },
  hybrid_block: {
    title: 'Bloco Híbrido Linear + Full Attention',
    tagline: 'Alterna Atenção Linear O(N) rápida com Full GQA a cada N camadas.',
    howItWorks:
      'A maioria das camadas usa atenção linear com gate para velocidade em sequências longas, enquanto a cada 4 camadas uma Full GQA garante precisão global.',
    usedBy: 'Qwen4-35B-A3B, Qwen3.5, Jamba, MiniMax-01',
    tip: 'Ideal para contextos longos ou grades de vídeo de alta resolução.',
  },
  moe: {
    title: 'Sparse Top-K Mixture-of-Experts (MoE)',
    tagline: 'Capacidade de modelo grande com custo de modelo pequeno.',
    howItWorks:
      'Um roteador leve escolhe apenas os top-K especialistas para cada token (mais um especialista compartilhado opcional). O total de parâmetros cresce 4–8× mantendo poucos FLOPs por token.',
    usedBy: 'Qwen4-35B-A3B, DeepSeek-V3, Mixtral',
    tip: 'Deixe o Shared Expert LIGADO para características comuns enquanto os experts roteados se especializam.',
  },
  flow_matching: {
    title: 'Rectified Flow Matching',
    tagline: 'Aprende trajetórias retas de velocidade do ruído até o dado (v = ruído − x₀).',
    howItWorks:
      'Interpola linearmente x_t = (1−t)·x₀ + t·ruído e treina o modelo para prever a velocidade constante. Trajetórias retas permitem gerar boas amostras com Euler em apenas 8–20 steps.',
    usedBy: 'FLUX.1/2, Z-Image, Wan 2.2, MiniMax-H3, SD3',
    tip: 'Melhor objetivo padrão para quase todo modelo moderno de imagem, vídeo e áudio.',
  },
};

interface CoachTip {
  kind: 'good' | 'tip' | 'warn';
  text: string;
}

function buildCoachTips(
  item: InspectedArchitecture,
  t: (key: string, vars?: Record<string, string | number>) => string,
): CoachTip[] {
  const { blueprint: bp, summary } = item;
  const tips: CoachTip[] = [];

  if (summary.est_vram_train_gb <= 10) {
    tips.push({ kind: 'good', text: t('arch.coach_vram_good', { vram: summary.est_vram_train_gb, params: summary.total_params_m }) });
  } else if (summary.est_vram_train_gb <= 28) {
    tips.push({ kind: 'tip', text: t('arch.coach_vram_med', { vram: summary.est_vram_train_gb }) });
  } else {
    tips.push({ kind: 'warn', text: t('arch.coach_vram_high', { vram: summary.est_vram_train_gb }) });
  }

  const attention = bp.stacks.filter((s) => s.block_type !== 'unet_resblock' && s.attention_type !== 'none');
  const anyNoQk = attention.some((s) => !s.qk_norm);
  if (anyNoQk) {
    tips.push({ kind: 'warn', text: t('arch.coach_qknorm_warn') });
  } else if (attention.some((s) => s.qk_norm)) {
    tips.push({ kind: 'good', text: t('arch.coach_qknorm_good') });
  }

  const moeStack = bp.stacks.find((s) => s.ffn_type === 'moe');
  if (moeStack) {
    const pct = Math.round((summary.active_params_m / Math.max(0.01, summary.total_params_m)) * 100);
    tips.push({ kind: 'good', text: t('arch.coach_moe_good', { experts: moeStack.num_experts, topk: moeStack.top_k, pct }) });
  }

  if ((bp.stem.guide_channels ?? 0) > 0) {
    tips.push({ kind: 'good', text: t('arch.coach_guide_good', { ch: bp.stem.guide_channels ?? 0 }) });
  }

  if (bp.modality === 'omni_av_dit') {
    tips.push({ kind: 'good', text: t('arch.coach_omni_good') });
  }

  return tips;
}

type Translate = ReturnType<typeof useI18n>['t'];

function describeSelection(bp: BlueprintData, selected: string, t: Translate, concepts: Record<string, ConceptInfo>): ConceptInfo {
  const { stem, head } = bp;
  const [part, index] = selected.split(':');
  const st = bp.stacks[Number(index)];
  const base = { usedBy: bp.name, tip: '', howItWorks: '', tagline: '', title: '' };
  if (part === 'guide') return { ...concepts.guide_channels, usedBy: bp.name };
  if (part === 'head') {
    const title = head.head_type + ' · ' + head.objective;
    if (head.head_type === 'lm_head') return {
      ...base, title, tagline: `[B, S, ${bp.stacks[bp.stacks.length - 1]?.hidden_size ?? stem.hidden_size}] → [B, S, ${head.vocab_size}]`,
      howItWorks: t('arch.lm_projection', { vocab: head.vocab_size }),
      tip: head.objective === 'next_token_ce' ? t('arch.shift_targets') : '',
    };
    return { ...base, ...concepts[head.objective], title, usedBy: bp.name,
      tagline: head.objective, howItWorks: concepts[head.objective]?.howItWorks ?? t('arch.head_role', { objective: head.objective }) };
  }
  if (!st) {
    if (stem.stem_type === 'token_embed') return {
      ...base, title: t('arch.input_stem') + ' · token_embed', tagline: `[B, S] → [B, S, ${stem.hidden_size}]`,
      howItWorks: t('arch.token_lookup', { vocab: stem.vocab_size, width: stem.hidden_size }),
      tip: `pos: ${stem.pos_encoding}`,
    };
    const type = bp.modality === 'omni_av_dit' ? bp.modality : stem.stem_type;
    return { ...base, ...concepts[type], title: t('arch.input_stem') + ' · ' + stem.stem_type,
      tagline: `d=${stem.hidden_size} · ${stem.pos_encoding}`, usedBy: bp.name,
      howItWorks: concepts[type]?.howItWorks ?? (stem.stem_type === 'sensor_embed' ? stem.sensors : bp.modality) };
  }
  const title = `${st.num_layers}× ${st.block_type}`;
  const usedBy = `${bp.name} · ${st.name} (#${Number(index) + 1})`;
  if (st.block_type === 'unet_resblock') return { ...base, title, usedBy,
    tagline: `d=${st.hidden_size}`, howItWorks: t('arch.residual_conv') };
  const hybrid = st.block_type === 'hybrid_block';
  const attention = hybrid ? `linear_attn / GQA × ${st.hybrid_full_every}` : st.attention_type;
  const tagline = `d=${st.hidden_size} · ${attention} · ${st.ffn_type} · ${st.norm_type}`;
  const causal = bp.modality === 'llm' && st.block_type !== 'mmdit_block' && (hybrid || st.attention_type !== 'none');
  const description = [
    causal && t('arch.causal_mask'),
    hybrid && t('arch.hybrid_interval', { interval: st.hybrid_full_every }),
    st.block_type === 'mmdit_block' && concepts.mmdit_block.howItWorks,
    st.block_type === 'dit_block' && st.modulation === 'adaln_zero' && concepts.dit_block.howItWorks,
    st.ffn_type === 'moe' && t('arch.routing', { experts: st.num_experts, k: st.top_k }),
  ].filter(Boolean).join(' ');
  return { title, usedBy, tagline, howItWorks: description || t('arch.stack_role', { ffn: st.ffn_type }),
    tip: `modulation: ${st.modulation} · pos: ${stem.pos_encoding}` };
}

interface XRayStep {
  name: string;
  fwd: string;
  bwd: string;
  color: string;
}

function getXRayBlocks(isPt: boolean): Record<string, { title: string; whenToUse: string; steps: XRayStep[] }> {
  return {
    mmdit_block: {
      title: isPt ? 'Bloco MMDiT Dual-Stream (FLUX / SD3 / Qwen-Image)' : 'MMDiT Dual-Stream Block (FLUX / SD3 / Qwen-Image)',
      whenToUse: isPt
        ? 'Use quando quiser máxima aderência a texto ou a uma 2ª imagem de referência (ex: Body Swap, T2I estilo FLUX). Coloque 4–8 camadas no início.'
        : 'Use for maximum text or 2nd-reference-image adherence (e.g. Body Swap, FLUX-style T2I). Place 4–8 layers at the start.',
      steps: [
        {
          name: '1. Dual RMSNorm + AdaLN-Zero (Timestep)',
          fwd: isPt ? 'Normaliza separadamente a trilha de Imagem e a trilha de Texto/Ref e aplica escala/shift do timestep t.' : 'Separately normalizes Image and Text/Ref streams and applies timestep scale/shift.',
          bwd: isPt ? 'Gradientes se dividem entre os pesos da imagem, do texto e o MLP de timestep (estabilizado por gates iniciados em 0).' : 'Gradients split cleanly across image, text, and timestep MLP (stabilized by zero-init gates).',
          color: 'border-cyan-500/50 bg-cyan-950/30 text-cyan-200',
        },
        {
          name: '2. Joint Q/K/V + QK-Norm + 2D Axial RoPE',
          fwd: isPt ? 'Concatena tokens de Imagem (com RoPE 2D X/Y) + Texto/Ref (com RoPE 1D) numa única atenção SDPA bidirecional.' : 'Concatenates Image tokens (2D Axial RoPE) + Text/Ref tokens (1D RoPE) in one bidirectional SDPA.',
          bwd: isPt ? 'QK-Norm limita a magnitude dos gradientes em bf16; RoPE propaga informação espacial exata pra cada patch.' : 'QK-Norm bounds bf16 attention gradients; 2D RoPE propagates exact spatial sensitivity to every patch.',
          color: 'border-pink-500/50 bg-pink-950/30 text-pink-200',
        },
        {
          name: '3. Residual Skip (+) + Dual SwiGLU FFN',
          fwd: isPt ? 'Soma a saída da atenção ao sinal original (evita vanishing gradient) e processa cada trilha no seu próprio SwiGLU.' : 'Adds attention output back via residual skip and refines each stream through its own SwiGLU FFN.',
          bwd: isPt ? 'A conexão residual cria uma "rodovia direta" pro gradiente fluir sem enfraquecer até a camada 0!' : 'The residual skip creates a direct highway so gradients flow unattenuated all the way back to layer 0!',
          color: 'border-emerald-500/50 bg-emerald-950/30 text-emerald-200',
        },
      ],
    },
    dit_block: {
      title: isPt ? 'Bloco DiT Single-Stream (Z-Image / MiniMax-H3 / Wan)' : 'DiT Single-Stream Block (Z-Image / MiniMax-H3 / Wan)',
      whenToUse: isPt
        ? 'Use como backbone principal ou estágio de refinamento após MMDiT. Metade dos parâmetros por camada, rápido e excelente em 1024px+.'
        : 'Use as primary backbone or refinement stage after MMDiT. Half the params per layer, fast and great at 1024px+.',
      steps: [
        {
          name: '1. RMSNorm + AdaLN-Zero (6 vetores do timestep)',
          fwd: isPt ? 'Ajusta a distribuição dos tokens conforme o nível de ruído t (alto ruído = estrutura global, baixo ruído = detalhes finos).' : 'Modulates token distribution based on noise level t (high noise = global layout, low noise = fine details).',
          bwd: isPt ? 'Gradiente passa pelos gates AdaLN-Zero ajustando quanto cada camada contribui em cada timestep.' : 'Gradients flow through AdaLN-Zero gates learning how much each layer contributes at each timestep.',
          color: 'border-cyan-500/50 bg-cyan-950/30 text-cyan-200',
        },
        {
          name: '2. Self-Attention (2D/3D RoPE) + Cross-Attention opcional',
          fwd: isPt ? 'Patches trocam contexto global entre si e, se Cross-Attn estiver ativo, consultam o Text Encoder / Ref Image.' : 'Patches exchange global spatial/temporal context and optionally query Text Encoder / Ref Image via Cross-Attn.',
          bwd: isPt ? 'Os pesos de atenção aprendem quais regiões da imagem e quais palavras/patches de referência são mais relevantes.' : 'Attention weights learn which spatial regions and which prompt/reference tokens matter most.',
          color: 'border-pink-500/50 bg-pink-950/30 text-pink-200',
        },
        {
          name: '3. Residual (+) + SwiGLU / GeGLU FFN',
          fwd: isPt ? 'Aplica transformação não-linear por token (gate SiLU × up_proj → down_proj) e soma no residual.' : 'Applies gated non-linear per-token transform (SiLU gate × up_proj → down_proj) and adds residual.',
          bwd: isPt ? 'Atualiza os filtros de textura, forma e semântica armazenados nas matrizes do FFN.' : 'Updates texture, shape, and semantic filters stored inside the FFN weight matrices.',
          color: 'border-emerald-500/50 bg-emerald-950/30 text-emerald-200',
        },
      ],
    },
    moe: {
      title: isPt ? 'Bloco Sparse Top-K MoE (Estilo Qwen4-35B-A3B)' : 'Sparse Top-K MoE Block (Qwen4-35B-A3B Style)',
      whenToUse: isPt
        ? 'Use quando quiser muita capacidade (conhecimento/estilos) gastando poucos FLOPs por token — ótimo em LLMs e DiTs grandes.'
        : 'Use when you want huge capacity at low per-token FLOPs — ideal for LLMs and large DiTs.',
      steps: [
        {
          name: '1. Router Linear + Softmax Top-K',
          fwd: isPt ? 'Para cada token, o roteador pontua os N experts e escolhe apenas os K melhores (ex: 2 de 8).' : 'For each token, the router scores all N experts and picks only the top K (e.g. 2 of 8).',
          bwd: isPt ? 'Gradiente entra apenas nos K experts escolhidos + atualiza o roteador para especializar cada expert.' : 'Gradients flow only into the chosen K experts and update the router to specialize each expert.',
          color: 'border-amber-500/50 bg-amber-950/30 text-amber-200',
        },
        {
          name: '2. Experts Roteados + Shared Expert (sempre ativo)',
          fwd: isPt ? 'Combina a saída ponderada dos K experts com um Shared Expert que captura padrões comuns a todos os tokens.' : 'Combines weighted outputs of the K routed experts with an always-on Shared Expert for common features.',
          bwd: isPt ? 'Shared Expert estabiliza o gradiente global enquanto os experts roteados aprendem nichos específicos.' : 'Shared Expert stabilizes global gradients while routed experts specialize in distinct patterns.',
          color: 'border-pink-500/50 bg-pink-950/30 text-pink-200',
        },
      ],
    },
    hybrid_block: {
      title: isPt ? 'Bloco Híbrido Linear + Full Attention (Estilo Qwen4)' : 'Hybrid Linear + Full Attention Block (Qwen4 Style)',
      whenToUse: isPt
        ? 'Use em sequências longas (LLMs de contexto longo ou vídeo longo): 3 camadas O(N) rápidas + 1 camada Full GQA a cada 4.'
        : 'Use for long sequences (long-context LLMs or long video): 3 fast O(N) layers + 1 Full GQA layer every 4.',
      steps: [
        {
          name: '1. Gated Linear Attention (Camadas 1, 2, 3)',
          fwd: isPt ? 'Acumula estado em tempo linear O(N) sem matriz N×N, multiplicando pelo gate SiLU (z_gate).' : 'Accumulates state in linear O(N) time without an N×N matrix, gated by SiLU (z_gate).',
          bwd: isPt ? 'Backprop rápido em memória constante com o tamanho da sequência.' : 'Fast backprop with memory scaling linearly with sequence length.',
          color: 'border-indigo-500/50 bg-indigo-950/30 text-indigo-200',
        },
        {
          name: '2. Full GQA Softmax Attention (Camada 4)',
          fwd: isPt ? 'A cada 4 camadas faz atenção completa com menos cabeças KV (GQA) para precisão global exata.' : 'Every 4th layer runs full softmax attention with Grouped-Query KV heads for sharp global recall.',
          bwd: isPt ? 'Reconecta dependências de longa distância no gradiente.' : 'Reconnects long-range dependencies cleanly in the gradient pass.',
          color: 'border-pink-500/50 bg-pink-950/30 text-pink-200',
        },
      ],
    },
  };
}

function ArchitectureCard({
  item,
  title,
  onSelectConcept,
  selectedConcept,
}: {
  item: InspectedArchitecture;
  title: string;
  onSelectConcept?: (key: string) => void;
  selectedConcept?: string;
}) {
  const { t } = useI18n();
  const { blueprint: bp, summary } = item;
  const pick = (k: string) => onSelectConcept?.(k);
  const tokens = bp.stem.stem_type === 'token_embed';
  const sensors = bp.stem.stem_type === 'sensor_embed';
  const vaeLabel = tokens ? `IDs · V=${bp.stem.vocab_size}` : sensors ? bp.stem.sensors : `${bp.stem.stem_type} · ${bp.stem.in_channels}ch`;
  const teLabel = tokens ? bp.head.objective : sensors ? bp.head.head_type : `cond_dim=${bp.stem.cond_dim}`;

  return (
    <div className="flex flex-col gap-3 rounded-2xl border border-slate-700/70 bg-slate-900/85 p-4">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="text-[11px] uppercase tracking-wider text-pink-400 font-semibold">{title}</div>
          <div className="text-base font-bold text-slate-100">{bp.name}</div>
          <div className="text-xs text-slate-400">
            {t('arch.modality')}: <span className="text-slate-200 font-mono">{bp.modality}</span> · {t('arch.origin')}:{' '}
            <span className="text-slate-300">{bp.source_preset}</span>
          </div>
        </div>
        <div className="text-right">
          <div className="text-lg font-bold text-pink-300" title={String(summary.total_params)}>{summary.exact_count ? '' : '≈'}{summary.total_params_m}M</div>
          <div className="text-[11px] text-slate-400">
            {summary.active_params_m !== summary.total_params_m
              ? t('arch.active_moe', { params: summary.active_params_m })
              : t('arch.layers_count', { layers: summary.total_layers })}
          </div>
        </div>
      </div>

      {/* VRAM & Stats Bar */}
      <div className="grid grid-cols-3 gap-2 text-xs">
        <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3 py-2">
          <div className="text-slate-400 text-[10px] uppercase">{t('arch.layers')}</div>
          <div className="text-slate-100 font-bold">{summary.total_layers}L</div>
        </div>
        <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3 py-2">
          <div className="text-slate-400 text-[10px] uppercase">{t('arch.train_vram')}</div>
          <div className="text-amber-300 font-bold">~{summary.est_vram_train_gb} GB</div>
        </div>
        <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3 py-2">
          <div className="text-slate-400 text-[10px] uppercase">{t('arch.infer_vram')}</div>
          <div className="text-emerald-300 font-bold">~{summary.est_vram_infer_gb} GB</div>
        </div>
      </div>

      {/* Interactive Visual Block Diagram */}
      <div className="flex flex-col items-center gap-1.5 py-1">
        {/* External Encoders Row: VAE + Text Encoder / Conditioning */}
        <div className="w-full grid grid-cols-2 gap-2 text-[11px]">
          <div className="rounded-xl border border-indigo-500/40 bg-indigo-950/30 px-2.5 py-1.5">
            <div className="text-[9px] uppercase tracking-wider text-indigo-300 font-bold">{t('arch.input_stem')}</div>
            <div className="text-slate-100 font-mono truncate">{vaeLabel}</div>
          </div>
          <div className="rounded-xl border border-purple-500/40 bg-purple-950/30 px-2.5 py-1.5">
            <div className="text-[9px] uppercase tracking-wider text-purple-300 font-bold">{tokens || sensors ? t('arch.output_head') : 'cond_dim'}</div>
            <div className="text-slate-100 font-mono truncate">{teLabel}</div>
          </div>
        </div>
        <ArrowDown className="w-3 h-3 text-indigo-400/70" />

        {/* Stem */}
        <button
          type="button"
          onClick={() => pick('stem')}
          className={`w-full text-left rounded-xl border px-3 py-2.5 text-xs transition-all cursor-pointer ${
            selectedConcept === 'stem' || selectedConcept === 'guide'
              ? 'border-cyan-400 bg-cyan-950/50 ring-1 ring-cyan-400/50'
              : 'border-cyan-500/40 bg-cyan-950/25 hover:border-cyan-400/80'
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="font-semibold text-cyan-300">
              {t('arch.input_stem')} · {bp.stem.stem_type}
            </span>
            <span className="font-mono text-[11px] text-cyan-200">d={bp.stem.hidden_size}</span>
          </div>
          <div className="text-[11px] text-slate-300 mt-1 flex flex-wrap gap-1.5">
            <span className="px-1.5 py-0.5 rounded bg-slate-900/80">pos: {bp.stem.pos_encoding}</span>
            {!tokens && !sensors && bp.stem.cond_dim > 0 && <span className="px-1.5 py-0.5 rounded bg-slate-900/80">cond: {bp.stem.cond_dim}d</span>}
            {(bp.stem.guide_channels ?? 0) > 0 && (
              <span
                onClick={(e) => {
                  e.stopPropagation();
                  pick('guide');
                }}
                className="px-1.5 py-0.5 rounded bg-pink-900/70 text-pink-200 hover:bg-pink-800"
              >
                +{bp.stem.guide_channels}ch guide (Head Swap / Edit)
              </span>
            )}
            {bp.modality === 'omni_av_dit' && (
              <span className="px-1.5 py-0.5 rounded bg-violet-900/70 text-violet-200">
                +Audio {bp.stem.audio_channels}ch (Joint AV)
              </span>
            )}
          </div>
        </button>

        {/* Stacks */}
        {bp.stacks.map((st, idx) => (
          <div key={`${st.name}-${idx}`} className="w-full flex flex-col items-center gap-1.5">
            <div className="flex items-center gap-1 text-[10px] text-pink-400/70">
              <ArrowDown className="w-3.5 h-3.5 animate-bounce" style={{ animationDuration: '2.2s' }} />
            </div>
            <button
              type="button"
              onClick={() => pick(`stack:${idx}`)}
              className={`w-full text-left rounded-xl border px-3 py-2.5 text-xs transition-all cursor-pointer ${
                selectedConcept === `stack:${idx}`
                  ? 'border-pink-400 bg-pink-950/45 ring-1 ring-pink-400/50'
                  : 'border-pink-500/40 bg-pink-950/20 hover:border-pink-400/80'
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-pink-200 flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-pink-400" />
                  {st.num_layers}× {st.block_type}
                </span>
                <span className="font-mono text-[11px] text-slate-300">
                  d={st.hidden_size} · h={st.num_heads}
                  {st.attention_type === 'gqa' && st.num_kv_heads !== st.num_heads ? ` (kv=${st.num_kv_heads})` : ''}
                </span>
              </div>
              {st.block_type !== 'unet_resblock' && <div className="flex flex-wrap gap-1.5 mt-1.5 text-[10px]">
                <span className="px-1.5 py-0.5 rounded bg-indigo-900/60 text-indigo-200">attn: {st.block_type === 'hybrid_block' ? `linear_attn / GQA × ${st.hybrid_full_every}` : st.attention_type}</span>
                <span
                  onClick={(e) => {
                    if (st.ffn_type === 'moe') {
                      e.stopPropagation();
                      pick(`stack:${idx}`);
                    }
                  }}
                  className="px-1.5 py-0.5 rounded bg-amber-900/60 text-amber-200"
                >
                  ffn: {st.ffn_type}
                  {st.ffn_type === 'moe' ? ` (${st.num_experts}E top-${st.top_k}${st.shared_expert ? '+S' : ''})` : ''}
                </span>
                <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-200">
                  {st.norm_type}
                  {st.attention_type !== 'none' && st.qk_norm ? ' + QK-Norm' : ''}
                </span>
                {st.modulation !== 'none' && (
                  <span className="px-1.5 py-0.5 rounded bg-emerald-900/60 text-emerald-200">{st.modulation}</span>
                )}
                {st.frozen && (
                  <span className="px-1.5 py-0.5 rounded bg-sky-900/80 text-sky-200 border border-sky-400/40 font-bold">
                    ❄ FROZEN
                  </span>
                )}
                {st.zero_init_residual && (
                  <span className="px-1.5 py-0.5 rounded bg-fuchsia-900/80 text-fuchsia-200 border border-fuchsia-400/40 font-bold">
                    ⚡ ZERO-INIT CONTROL
                  </span>
                )}
              </div>}
            </button>
          </div>
        ))}

        {/* Output Head */}
        <ArrowDown className="w-3.5 h-3.5 text-emerald-400/70" />
        <button
          type="button"
          onClick={() => pick('head')}
          className={`w-full text-left rounded-xl border px-3 py-2 text-xs transition-all cursor-pointer ${
            selectedConcept === 'head'
              ? 'border-emerald-400 bg-emerald-950/50 ring-1 ring-emerald-400/50'
              : 'border-emerald-500/40 bg-emerald-950/25 hover:border-emerald-400/80'
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="font-semibold text-emerald-300">
              {t('arch.output_head')} · {bp.head.head_type}
            </span>
            <span className="font-mono text-[11px] text-emerald-200">{bp.head.objective}</span>
          </div>
        </button>
      </div>

      {/* Shape Trace */}
      <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-2.5">
        <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold mb-1">{t('arch.tensor_flow')}</div>
        <div className="flex flex-col gap-0.5 font-mono text-[11px] text-slate-300">
          {summary.shape_trace.map((line, i) => (
            <div key={i} className="truncate">
              {line}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export function ArchitectVisualizerModal({ open, onClose, architectures, focusedId, focusedPart, issues = [], onExpandToCanvas }: Props) {
  const { t, locale } = useI18n();
  const [tab, setTab] = useState<'live' | 'compare' | 'xray'>('live');
  const [xrayBlock, setXrayBlock] = useState<XRayArchId>('live_blueprint');
  const [xrayDir, setXrayDir] = useState<'forward' | 'backward'>('forward');
  const [presets, setPresets] = useState<InspectedArchitecture[]>([]);
  const [comparePreset, setComparePreset] = useState<string>('');
  const [compareScale, setCompareScale] = useState<string>('full');
  const [selectedId, setSelectedId] = useState('');
  const [selection, setSelection] = useState<{ id: string; part: string }>();
  useEffect(() => {
    if (!open) {
      setSelectedId('');
      setSelection(undefined);
      setXrayBlock('live_blueprint');
    }
  }, [open]);

  // File Manager .safetensors comparator state
  const [customRef, setCustomRef] = useState<InspectedArchitecture | null>(null);
  const [customError, setCustomError] = useState<string>('');
  const [customPathInput, setCustomPathInput] = useState<string>('');
  const [browserOpen, setBrowserOpen] = useState<boolean>(false);
  const [browsePath, setBrowsePath] = useState<string>('models');
  const [browseData, setBrowseData] = useState<{
    current_rel?: string;
    parent_rel?: string | null;
    shortcuts?: Array<{ label: string; rel: string }>;
    dirs?: Array<{ name: string; rel_path: string; workspace_path: string }>;
    files?: Array<{ name: string; rel_path: string; workspace_path: string; size_mb?: number }>;
  } | null>(null);

  useEffect(() => {
    if (!browserOpen) return;
    fetch(`/api/fs/browse?path=${encodeURIComponent(browsePath)}`)
      .then((r) => r.json())
      .then((d) => setBrowseData(d))
      .catch(() => {});
  }, [browserOpen, browsePath]);

  const inspectFileForCompare = async (filePath: string) => {
    setCustomError('');
    try {
      const resp = await fetch('/api/architect/inspect-file', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: filePath, scale: compareScale }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        setCustomError(data?.detail || `HTTP ${resp.status}`);
        return;
      }
      setCustomRef(data);
      setBrowserOpen(false);
    } catch (e) {
      setCustomError(String(e));
    }
  };

  useEffect(() => {
    if (!open) return;
    fetch(`/api/architect/presets?scale=${encodeURIComponent(compareScale)}`)
      .then((r) => r.json())
      .then((data: InspectedArchitecture[]) => {
        if (Array.isArray(data)) {
          setPresets(data);
          if (!comparePreset && data.length > 0) {
            setComparePreset(data[0].preset || '');
          }
        }
      })
      .catch(() => {});
  }, [open, compareScale, comparePreset]);

  const current = architectures.find((a) => a.node_id === (selectedId || focusedId)) ?? architectures[0];
  const id = current?.node_id ?? '';
  const part = selection?.id === id ? selection.part : id === focusedId ? focusedPart : undefined;
  const selectedConcept = part && (!part.startsWith('stack:') || current?.blueprint.stacks[Number(part.split(':')[1])])
    && (part !== 'guide' || current?.blueprint.stem.guide_channels) ? part : current?.blueprint.stacks.length ? 'stack:0' : 'stem';
  const reference = customRef || presets.find((p) => p.preset === comparePreset) || presets[0] || null;
  const coachTips = useMemo(() => (current ? buildCoachTips(current, t) : []), [current, t]);
  const conceptMap = locale === 'pt' ? CONCEPTS_PT : CONCEPTS;
  const concept = current && describeSelection(current.blueprint, selectedConcept, t, conceptMap);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4">
      <div className="w-full max-w-6xl max-h-[90vh] flex flex-col rounded-2xl border border-pink-500/35 bg-[#0b0f18] shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 border-b border-slate-800 bg-gradient-to-r from-slate-900/90 via-pink-950/20 to-slate-900/90">
          <div className="flex items-center gap-2.5 min-w-0 flex-1">
            <div className="w-8 h-8 rounded-xl bg-pink-500/20 border border-pink-500/40 flex items-center justify-center shrink-0">
              <Cpu className="w-4 h-4 text-pink-400" />
            </div>
            <div className="min-w-0">
              <h2 className="text-sm font-bold text-slate-100 truncate">{t('arch.modal_title')}</h2>
              <p className="text-[11px] text-slate-400 truncate">{t('arch.modal_subtitle')}</p>
            </div>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <div className="inline-flex items-center gap-1 rounded-xl bg-slate-950/80 border border-slate-800 p-1">
              <button
                type="button"
                onClick={() => setTab('live')}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-all ${
                  tab === 'live'
                    ? 'bg-pink-500/25 text-pink-100 border border-pink-500/50 shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                <Sparkles className="w-3.5 h-3.5 shrink-0" /> {t('arch.tab_live')}
              </button>
              <button
                type="button"
                onClick={() => setTab('compare')}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-all ${
                  tab === 'compare'
                    ? 'bg-pink-500/25 text-pink-100 border border-pink-500/50 shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                <GitCompare className="w-3.5 h-3.5 shrink-0" /> {t('arch.tab_compare')}
              </button>
              <button
                type="button"
                onClick={() => setTab('xray')}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-all ${
                  tab === 'xray'
                    ? 'bg-pink-500/25 text-pink-100 border border-pink-500/50 shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                <Activity className="w-3.5 h-3.5 shrink-0" /> {locale === 'pt' ? 'Raio-X & Fluxo' : 'X-Ray & Flow'}
              </button>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer shrink-0"
              aria-label="Close"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="p-5 overflow-y-auto flex-1">
          {architectures.length > 1 && (
            <select className="mb-3 rounded-lg bg-slate-900 p-2 text-sm text-white" value={id}
              aria-label={t('arch.card_yours_click')} onChange={(e) => { setSelectedId(e.target.value); setXrayBlock('live_blueprint'); }}>
              {architectures.map((a) => <option key={a.node_id} value={a.node_id}>{a.blueprint.name} · {a.node_id}</option>)}
            </select>
          )}
          {issues.map((issue) => (
            <div
              key={issue.node_id}
              className="mb-4 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-[11px] leading-relaxed text-rose-100"
            >
              {issue.message}
            </div>
          ))}
          {current?.source_file && (
            <SourceFileNotice source={current.source_file} diagramParamsM={current.summary.total_params_m} t={t} />
          )}
          {current?.source_file?.structure && <CheckpointStructure structure={current.source_file.structure} t={t} />}
          {!current || !concept ? (
            <div className="text-center py-12 text-slate-400 text-sm">{t('arch.empty_hint')}</div>
          ) : tab === 'live' ? (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              {/* Left: Interactive Live Architecture Diagram */}
              <div className="lg:col-span-7">
                <ArchitectureCard
                  item={current}
                  title={t('arch.card_yours_click')}
                  onSelectConcept={(part) => setSelection({ id, part })}
                  selectedConcept={selectedConcept}
                />
              </div>

              {/* Right: Live Architecture Coach + Interactive Learning Card */}
              <div className="lg:col-span-5 flex flex-col gap-4">
                {/* Coach Panel */}
                <div className="rounded-2xl border border-slate-700/70 bg-slate-900/80 p-4">
                  <div className="flex items-center gap-2 text-xs font-bold text-slate-100 mb-2.5">
                    <GraduationCap className="w-4 h-4 text-amber-400" />
                    <span>{t('arch.coach_title')}</span>
                  </div>
                  <div className="flex flex-col gap-2">
                    {coachTips.map((tip, i) => (
                      <div
                        key={i}
                        className={`flex items-start gap-2 rounded-xl px-3 py-2 text-xs border ${
                          tip.kind === 'good'
                            ? 'bg-emerald-950/30 border-emerald-500/30 text-emerald-200'
                            : tip.kind === 'warn'
                              ? 'bg-amber-950/35 border-amber-500/40 text-amber-200'
                              : 'bg-sky-950/30 border-sky-500/30 text-sky-200'
                        }`}
                      >
                        {tip.kind === 'good' ? (
                          <CheckCircle2 className="w-3.5 h-3.5 shrink-0 mt-0.5 text-emerald-400" />
                        ) : tip.kind === 'warn' ? (
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-400" />
                        ) : (
                          <Zap className="w-3.5 h-3.5 shrink-0 mt-0.5 text-sky-400" />
                        )}
                        <span>{tip.text}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Interactive Learn How It Works Card */}
                <div className="rounded-2xl border border-pink-500/30 bg-gradient-to-b from-pink-950/20 to-slate-900/90 p-4 flex-1">
                  <div className="flex items-center gap-2 text-xs font-bold text-pink-300 mb-1">
                    <BookOpen className="w-4 h-4" />
                    <span>{t('arch.guide_title')}</span>
                  </div>
                  <div className="text-base font-bold text-white mt-1">{concept.title}</div>
                  <div className="text-xs text-pink-200/90 mt-0.5">{concept.tagline}</div>
                  <p className="text-xs text-slate-300 leading-relaxed mt-3">{concept.howItWorks}</p>

                  <div className="mt-3 pt-3 border-t border-slate-800 flex flex-col gap-2 text-xs">
                    <div>
                      <span className="text-slate-400 font-semibold">{t('arch.used_in')} </span>
                      <span className="text-slate-200">{concept.usedBy}</span>
                    </div>
                    {concept.tip && <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3 py-2 text-amber-200/95">
                      <span className="font-bold text-amber-400">{t('arch.pro_tip')} </span>
                      {concept.tip}
                    </div>}
                  </div>
                </div>
              </div>
            </div>
          ) : tab === 'compare' ? (
            <div className="flex flex-col gap-4">
              <div className="flex flex-wrap items-center gap-3 rounded-xl bg-slate-900/70 border border-slate-800 px-3.5 py-2.5 text-xs">
                <span className="text-slate-400 font-semibold">{t('arch.compare_against')}</span>
                <select
                  value={comparePreset}
                  onChange={(e) => {
                    setCustomRef(null);
                    setComparePreset(e.target.value);
                  }}
                  className="bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100 text-xs"
                >
                  {presets.map((p) => (
                    <option key={p.preset} value={p.preset}>
                      {p.preset}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => setBrowserOpen((v) => !v)}
                  className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-pink-500/20 hover:bg-pink-500/30 border border-pink-400/50 text-pink-200 text-xs font-semibold cursor-pointer"
                  title={locale === 'pt' ? 'Abrir File Manager para escolher qualquer .safetensors' : 'Open File Manager to pick any .safetensors'}
                >
                  <FolderOpen className="w-3.5 h-3.5" />
                  {locale === 'pt' ? 'Abrir File Manager (.safetensors)' : 'Browse .safetensors'}
                </button>
                {customRef && (
                  <button
                    type="button"
                    onClick={() => setCustomRef(null)}
                    className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-[11px] text-slate-300 cursor-pointer"
                  >
                    {locale === 'pt' ? 'Voltar aos Presets' : 'Back to Presets'}
                  </button>
                )}
                <span className="text-slate-400 font-semibold">{t('arch.scale')}</span>
                <select
                  value={compareScale}
                  onChange={(e) => setCompareScale(e.target.value)}
                  className="bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100 text-xs"
                >
                  <option value="full">full</option>
                  <option value="medium (~300M)">medium (~300M)</option>
                  <option value="small (~100M)">small (~100M)</option>
                  <option value="micro (~25M)">micro (~25M)</option>
                  <option value="nano (~5M)">nano (~5M)</option>
                </select>
                {reference && (
                  <span className="ml-auto text-[11px] font-mono text-pink-300">
                    {t('arch.size_ratio', {
                      pct: ((current.summary.total_params / Math.max(1, reference.summary.total_params)) * 100).toFixed(1),
                    })}
                  </span>
                )}
              </div>

              {/* Inline File Manager Drawer for picking ANY .safetensors checkpoint */}
              {browserOpen && (
                <div className="rounded-xl border border-pink-500/40 bg-slate-950/90 p-3.5 flex flex-col gap-2.5 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-bold text-pink-300">
                      {t('arch.pick_safetensors')}
                    </span>
                    <input
                      type="text"
                      value={customPathInput}
                      onChange={(e) => setCustomPathInput(e.target.value)}
                      placeholder={t('arch.path_placeholder')}
                      className="flex-1 min-w-[220px] bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1 text-slate-100 font-mono text-[11px]"
                    />
                    <button
                      type="button"
                      onClick={() => customPathInput.trim() && inspectFileForCompare(customPathInput.trim())}
                      className="px-3 py-1 rounded-lg bg-pink-600 hover:bg-pink-500 text-white font-semibold cursor-pointer"
                    >
                      {t('arch.inspect')}
                    </button>
                  </div>
                  {customError && <div className="text-rose-400 text-[11px]">{customError}</div>}

                  {/* Shortcuts */}
                  {browseData?.shortcuts && (
                    <div className="flex flex-wrap gap-1.5">
                      {browseData.shortcuts.map((sc) => (
                        <button
                          key={`${sc.label}-${sc.rel}`}
                          type="button"
                          onClick={() => setBrowsePath(sc.rel)}
                          className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] cursor-pointer"
                        >
                          {sc.label}
                        </button>
                      ))}
                      {browseData.parent_rel !== null && browseData.parent_rel !== undefined && (
                        <button
                          type="button"
                          onClick={() => setBrowsePath(browseData.parent_rel || '')}
                          className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-amber-300 text-[11px] cursor-pointer"
                        >
                          ↑ ..
                        </button>
                      )}
                    </div>
                  )}

                  {/* Folders & .safetensors files */}
                  <div className="max-h-44 overflow-y-auto grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                    {(browseData?.dirs || []).map((d) => (
                      <button
                        key={d.rel_path}
                        type="button"
                        onClick={() => setBrowsePath(d.rel_path)}
                        className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-left text-slate-200 cursor-pointer"
                      >
                        <Folder className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                        <span className="truncate">{d.name}</span>
                      </button>
                    ))}
                    {(browseData?.files || [])
                      .filter((f) => f.name.toLowerCase().endsWith('.safetensors'))
                      .map((f) => (
                        <button
                          key={f.rel_path}
                          type="button"
                          onClick={() => inspectFileForCompare(f.workspace_path || f.rel_path)}
                          className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-pink-950/30 hover:bg-pink-900/40 border border-pink-500/30 text-left text-pink-200 cursor-pointer"
                        >
                          <span className="flex items-center gap-1.5 truncate">
                            <FileCode2 className="w-3.5 h-3.5 text-pink-400 shrink-0" />
                            <span className="truncate">{f.name}</span>
                          </span>
                          {f.size_mb !== undefined && <span className="text-[10px] font-mono text-slate-400">{f.size_mb}MB</span>}
                        </button>
                      ))}
                  </div>
                </div>
              )}

              {/* Compact Visual Diff Summary Bar */}
              {reference && (
                <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5 text-xs">
                  {[
                    {
                      label: t('arch.diff_params'),
                      yours: `${current.summary.total_params_m}M`,
                      ref: `${reference.summary.total_params_m}M`,
                    },
                    {
                      label: t('arch.diff_depth'),
                      yours: `${current.summary.total_layers}L`,
                      ref: `${reference.summary.total_layers}L`,
                    },
                    {
                      label: t('arch.diff_width'),
                      yours: `${current.blueprint.stem.hidden_size}d`,
                      ref: `${reference.blueprint.stem.hidden_size}d`,
                    },
                    {
                      label: t('arch.diff_vram'),
                      yours: `~${current.summary.est_vram_train_gb} GB`,
                      ref: `~${reference.summary.est_vram_train_gb} GB`,
                    },
                  ].map((row) => (
                    <div key={row.label} className="rounded-xl bg-slate-900/90 border border-slate-800 px-3 py-2">
                      <div className="text-[10px] uppercase text-slate-400">{row.label}</div>
                      <div className="flex items-baseline justify-between mt-0.5 font-mono">
                        <span className="text-pink-300 font-bold">{row.yours}</span>
                        <span className="text-[10px] text-slate-500">vs</span>
                        <span className="text-slate-300">{row.ref}</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <ArchitectureCard item={current} title={t('arch.card_yours')} />
                {reference && (
                  <div className="flex flex-col gap-2">
                    <ArchitectureCard item={reference} title={t('arch.card_ref', { scale: compareScale })} />
                    {onExpandToCanvas && (
                      <button
                        type="button"
                        onClick={() => {
                          onExpandToCanvas(reference, customRef ? customPathInput : undefined);
                          onClose();
                        }}
                        className="w-full py-2 px-3 rounded-xl bg-gradient-to-r from-cyan-600/85 to-pink-600/85 hover:from-cyan-500 hover:to-pink-500 text-white text-xs font-bold shadow-lg cursor-pointer transition-all flex items-center justify-center gap-2"
                      >
                        <Layers className="w-3.5 h-3.5" />
                        {locale === 'pt'
                          ? 'Expandir Arquitetura para Nós Editáveis no Canvas (Model Surgery)'
                          : 'Expand Architecture to Editable Canvas Nodes (Model Surgery)'}
                      </button>
                    )}
                  </div>
                )}
              </div>
            </div>
          ) : null}
          {tab === 'xray' && (() => {
            const isPt = locale === 'pt';
            const xrayMap = getXRayBlocks(isPt);
            const liveBp = current
              ? {
                  name: current.blueprint.name,
                  modality: current.blueprint.modality,
                  total_params_m: current.summary.total_params_m,
                  total_layers: current.summary.total_layers,
                  est_vram_train_gb: current.summary.est_vram_train_gb,
                  stem: current.blueprint.stem,
                  stacks: current.blueprint.stacks,
                  head: current.blueprint.head,
                }
              : null;
            return (
              <div className="flex flex-col gap-3">
                {/* Architecture Block Selector Bar */}
                <div className="flex flex-wrap items-center gap-2 rounded-xl bg-slate-900/80 border border-slate-800 px-3 py-2.5">
                  {liveBp && (
                    <button
                      type="button"
                      onClick={() => setXrayBlock('live_blueprint')}
                      className={`px-3 py-1.5 rounded-lg text-xs font-bold whitespace-nowrap cursor-pointer transition-all flex items-center gap-1.5 ${
                        xrayBlock === 'live_blueprint'
                          ? 'bg-cyan-500/25 text-cyan-100 border border-cyan-400/60 shadow-sm'
                          : 'bg-slate-950/70 text-cyan-300/80 border border-cyan-500/30 hover:text-cyan-100'
                      }`}
                    >
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                      {isPt ? `Minha Arquitetura (${liveBp.name})` : `My Architecture (${liveBp.name})`}
                    </button>
                  )}
                  {(Object.entries(xrayMap) as Array<[XRayArchId, { title: string }]>).map(([k, v]) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setXrayBlock(k)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-semibold whitespace-nowrap cursor-pointer transition-all ${
                        xrayBlock === k
                          ? 'bg-pink-500/25 text-pink-100 border border-pink-400/60 shadow-sm'
                          : 'bg-slate-950/70 text-slate-400 border border-slate-800 hover:text-slate-200 hover:border-slate-700'
                      }`}
                    >
                      {v.title.split('(')[0].trim()}
                    </button>
                  ))}
                </div>

                {/* 60fps Interactive Neural Network X-Ray Canvas */}
                <NeuralXRayCanvas
                  archId={xrayBlock}
                  liveBlueprint={liveBp}
                  direction={xrayDir}
                  onDirectionChange={setXrayDir}
                  isPt={isPt}
                />
              </div>
            );
          })()}
        </div>
      </div>
    </div>
  );
}
