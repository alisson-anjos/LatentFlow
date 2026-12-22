import { ArrowLeft, ArrowRight, Gauge, Pause, Play, Sparkles } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';

export type XRayArchId = 'live_blueprint' | 'mmdit_block' | 'dit_block' | 'moe' | 'hybrid_block';

export interface LiveBlueprintInput {
  name: string;
  modality: string;
  total_params_m: number;
  total_layers: number;
  est_vram_train_gb: number;
  stem: {
    stem_type: string;
    vocab_size: number;
    in_channels: number;
    guide_channels?: number;
    audio_channels?: number;
    hidden_size: number;
    pos_encoding: string;
    cond_dim: number;
  };
  stacks: Array<{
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
  }>;
  head: {
    head_type: string;
    vocab_size: number;
    out_channels: number;
    objective: string;
  };
}

interface XRayNode {
  id: string;
  label: string;
  sub: string;
  /** Normalized 0..1 coordinates inside the canvas */
  nx: number;
  ny: number;
  w: number;
  h: number;
  color: string;
  kind: 'tensor' | 'norm' | 'attn' | 'ffn' | 'router' | 'expert' | 'output' | 'cond';
  formulaFwd: string;
  formulaBwd: string;
  descPt: string;
  descEn: string;
  bwdPt: string;
  bwdEn: string;
  sampleFwd: string;
  sampleBwd: string;
}

interface XRayEdge {
  from: string;
  to: string;
  color: string;
  label?: string;
  curve?: number; // vertical arc offset in px
  dashed?: boolean;
  residual?: boolean;
  expertIdx?: number; // for MoE dynamic routing highlight
}

interface XRayGraphDef {
  titlePt: string;
  titleEn: string;
  whenPt: string;
  whenEn: string;
  nodes: XRayNode[];
  edges: XRayEdge[];
}

const XRAY_GRAPHS: Record<Exclude<XRayArchId, 'live_blueprint'>, XRayGraphDef> = {
  mmdit_block: {
    titlePt: 'Bloco MMDiT Dual-Stream (FLUX.1 / FLUX.2 / SD3)',
    titleEn: 'MMDiT Dual-Stream Block (FLUX.1 / FLUX.2 / SD3)',
    whenPt: 'Ideal para geração/edição guiada por texto ou imagem de referência: imagem e texto têm pesos próprios e se fundem na atenção conjunta.',
    whenEn: 'Ideal for text- or reference-guided image generation/editing: image and text keep dedicated weights and fuse inside joint attention.',
    nodes: [
      {
        id: 'img_in',
        label: 'Image Patches',
        sub: 'x ∈ [B, N, d]',
        nx: 0.09,
        ny: 0.30,
        w: 124,
        h: 58,
        color: '#22d3ee',
        kind: 'tensor',
        formulaFwd: 'x₀ = PatchEmbed2D(z_t ‖ guide)',
        formulaBwd: '∂L/∂x₀ = ∂L/∂x_skip + ∂L/∂x_attn',
        descPt: 'Latente ruidoso (e guia de referência) dividido em patches 2D com valores contínuos.',
        descEn: 'Noisy latent (plus optional guide) split into 2D spatial patch tokens.',
        bwdPt: 'Recebe a soma limpa dos gradientes vindos da rodovia residual e do ramo de atenção.',
        bwdEn: 'Receives the clean sum of gradients from both the residual highway and attention branch.',
        sampleFwd: '[0.42, -0.18, 0.87, 0.11]',
        sampleBwd: '‖∇x‖ = 0.041',
      },
      {
        id: 'txt_in',
        label: 'Text / Ref Stream',
        sub: 'c ∈ [B, M, d]',
        nx: 0.09,
        ny: 0.74,
        w: 124,
        h: 58,
        color: '#a78bfa',
        kind: 'cond',
        formulaFwd: 'c₀ = Linear(text_or_ref_embeds)',
        formulaBwd: '∂L/∂c₀ = ∂L/∂c_skip + ∂L/∂c_attn',
        descPt: 'Tokens do prompt ou imagem de referência entram num fluxo paralelo separado.',
        descEn: 'Prompt or reference image tokens travel in a dedicated parallel stream.',
        bwdPt: 'Ajusta a projeção de condicionamento para que o texto/referência guie melhor a imagem.',
        bwdEn: 'Updates the conditioning projection so text/reference steers the visual tokens better.',
        sampleFwd: '[0.65, 0.24, -0.51, 0.39]',
        sampleBwd: '‖∇c‖ = 0.028',
      },
      {
        id: 'adaln_i',
        label: 'AdaLN-Zero (Img)',
        sub: '(1+γ)·RMS(x)+β',
        nx: 0.27,
        ny: 0.30,
        w: 128,
        h: 58,
        color: '#38bdf8',
        kind: 'norm',
        formulaFwd: 'x̂ = RMSNorm(x) · (1 + γ(t)) + β(t)',
        formulaBwd: '∂L/∂γ = Σ(∂L/∂x̂ · RMS(x))',
        descPt: 'O timestep t modula escala (γ) e deslocamento (β) antes da atenção — adapta o bloco ao nível de ruído.',
        descEn: 'Timestep t modulates scale (γ) and shift (β) before attention, adapting the block to the noise level.',
        bwdPt: 'Aprende quanto cada canal deve responder ao timestep t sem explodir ativações.',
        bwdEn: 'Learns how strongly each channel responds to timestep t without exploding activations.',
        sampleFwd: 'γ=+0.14  β=-0.03',
        sampleBwd: '‖∇γ,β‖ = 0.019',
      },
      {
        id: 'adaln_c',
        label: 'AdaLN-Zero (Txt)',
        sub: '(1+γc)·RMS(c)+βc',
        nx: 0.27,
        ny: 0.74,
        w: 128,
        h: 58,
        color: '#c084fc',
        kind: 'norm',
        formulaFwd: 'ĉ = RMSNorm(c) · (1 + γ_c(t)) + β_c(t)',
        formulaBwd: '∂L/∂γ_c = Σ(∂L/∂ĉ · RMS(c))',
        descPt: 'Normalização própria para o fluxo de texto/referência, mantendo estatísticas separadas da imagem.',
        descEn: 'Dedicated normalization for the text/ref stream so its statistics stay separate from image tokens.',
        bwdPt: 'Atualiza os moduladores específicos do fluxo semântico.',
        bwdEn: 'Updates modulators dedicated to the semantic conditioning stream.',
        sampleFwd: 'γc=+0.09  βc=+0.02',
        sampleBwd: '‖∇γc‖ = 0.014',
      },
      {
        id: 'joint_attn',
        label: 'Joint Attention + RoPE',
        sub: 'Softmax(Q·Kᵀ/√d)·V',
        nx: 0.50,
        ny: 0.52,
        w: 164,
        h: 96,
        color: '#ec4899',
        kind: 'attn',
        formulaFwd: 'Q=[Q_i; Q_c], K=[K_i; K_c] → Softmax(QKᵀ/√d)V',
        formulaBwd: '∂L/∂Q = (∂L/∂P)K/√d  |  ∂L/∂K, ∂L/∂V',
        descPt: 'Concatena [Imagem ; Texto] na mesma atenção! Cada patch enxerga outros patches E todas as palavras/referências.',
        descEn: 'Concatenates [Image ; Text] inside one attention! Every patch attends to all other patches AND every prompt/ref token.',
        bwdPt: 'Distribui o erro proporcionalmente aos pesos de atenção — quem mais influenciou a saída recebe mais gradiente.',
        bwdEn: 'Routes error back proportionally to attention weights — tokens that influenced the output most get the strongest gradient.',
        sampleFwd: 'A=[.62 .21 .12 .05]',
        sampleBwd: '‖∇QKV‖ = 0.052',
      },
      {
        id: 'ffn_i',
        label: 'SwiGLU FFN (Img)',
        sub: 'SiLU(xW₁) ⊙ xW₃',
        nx: 0.73,
        ny: 0.30,
        w: 134,
        h: 58,
        color: '#10b981',
        kind: 'ffn',
        formulaFwd: 'h = x + α₁·Attn + α₂·W₂(SiLU(xW₁) ⊙ xW₃)',
        formulaBwd: '∂L/∂W₁, ∂L/∂W₃ via gate SiLU′ ⊙ xW₃',
        descPt: 'Expande cada token visual em dois caminhos multiplicados (gate SwiGLU) e soma com gate α₂ na residual.',
        descEn: 'Expands each visual token through two gated paths (SwiGLU) and merges via AdaLN gate α₂.',
        bwdPt: 'Atualiza os pesos de textura, cor e forma aprendidos por cada neurônio do FFN.',
        bwdEn: 'Updates the texture, color, and shape features stored in the FFN weights.',
        sampleFwd: 'α₂=0.31 → [0.58,-0.12]',
        sampleBwd: '‖∇W_ffn‖ = 0.037',
      },
      {
        id: 'ffn_c',
        label: 'SwiGLU FFN (Txt)',
        sub: 'Refina contexto',
        nx: 0.73,
        ny: 0.74,
        w: 134,
        h: 58,
        color: '#818cf8',
        kind: 'ffn',
        formulaFwd: 'c_out = c + α_c · FFN_c(ĉ)',
        formulaBwd: '∂L/∂W_ffn_c propagado ao próximo bloco',
        descPt: 'Refina a representação semântica do texto/referência já enriquecida pelo que viu na imagem.',
        descEn: 'Refines the semantic text/ref representation now enriched by visual context.',
        bwdPt: 'Propaga gradientes semânticos para as camadas anteriores de condicionamento.',
        bwdEn: 'Propagates semantic gradients back into earlier conditioning layers.',
        sampleFwd: '[0.49, 0.33, -0.27]',
        sampleBwd: '‖∇W_c‖ = 0.022',
      },
      {
        id: 'out',
        label: 'v_pred / Loss',
        sub: '‖v_pred - v_tgt‖²',
        nx: 0.91,
        ny: 0.30,
        w: 116,
        h: 62,
        color: '#34d399',
        kind: 'output',
        formulaFwd: 'L = MSE(v_pred, x₁ - x₀)',
        formulaBwd: '∇v_pred = 2 · (v_pred - v_target) / N',
        descPt: 'Prediz a velocidade Flow Matching v = alvo − ruído. No treino, compara com o alvo para gerar a Loss.',
        descEn: 'Predicts Flow Matching velocity v = target − noise. During training, MSE vs target produces the Loss.',
        bwdPt: 'Ponto de partida do Backward! O erro ∇L nasce aqui e viaja de volta por todos os fios até a entrada.',
        bwdEn: 'Origin of Backward! The error signal ∇L starts here and flows back through every wire to the input.',
        sampleFwd: 'Loss = 0.184',
        sampleBwd: '∇L = -0.064',
      },
    ],
    edges: [
      { from: 'img_in', to: 'adaln_i', color: '#22d3ee' },
      { from: 'txt_in', to: 'adaln_c', color: '#a78bfa' },
      { from: 'adaln_i', to: 'joint_attn', color: '#38bdf8', label: 'Q,K,V (Img)' },
      { from: 'adaln_c', to: 'joint_attn', color: '#c084fc', label: 'Q,K,V (Txt)' },
      { from: 'joint_attn', to: 'ffn_i', color: '#ec4899', label: 'Img Out' },
      { from: 'joint_attn', to: 'ffn_c', color: '#818cf8', label: 'Txt Out' },
      { from: 'ffn_i', to: 'out', color: '#34d399' },
      { from: 'img_in', to: 'ffn_i', color: '#22d3ee', curve: -86, dashed: true, residual: true, label: 'Residual (+ x)' },
    ],
  },

  dit_block: {
    titlePt: 'Bloco DiT Single-Stream + AdaLN-Zero (Z-Image / Wan / H3)',
    titleEn: 'DiT Single-Stream + AdaLN-Zero Block (Z-Image / Wan / H3)',
    whenPt: 'O cavalo de batalha moderno de difusão/flow matching: rápido, estável em bf16 com QK-Norm e excelente para treinar do zero.',
    whenEn: 'The modern Diffusion/Flow-Matching workhorse: fast, bf16-stable with QK-Norm, and ideal for training from scratch.',
    nodes: [
      {
        id: 'x_in',
        label: 'Latent Tokens',
        sub: 'x ∈ [B, N, d]',
        nx: 0.09,
        ny: 0.42,
        w: 122,
        h: 58,
        color: '#22d3ee',
        kind: 'tensor',
        formulaFwd: 'x = PatchEmbed(z_t) + RoPE(y, x)',
        formulaBwd: '∂L/∂x = ∂L/∂x_res + ∂L/∂x_blk',
        descPt: 'Grade espacial transformada em sequência de vetores d-dimensionais.',
        descEn: 'Spatial latent grid flattened into a sequence of d-dimensional vectors.',
        bwdPt: 'A rodovia residual garante que ∂L/∂x chegue vivo mesmo em modelos com 40+ camadas.',
        bwdEn: 'The residual highway ensures ∂L/∂x arrives alive even across 40+ layers.',
        sampleFwd: '[0.37, -0.41, 0.72]',
        sampleBwd: '‖∇x‖ = 0.044',
      },
      {
        id: 't_emb',
        label: 'Timestep t',
        sub: 'Sinusoidal → MLP',
        nx: 0.27,
        ny: 0.80,
        w: 128,
        h: 52,
        color: '#f59e0b',
        kind: 'cond',
        formulaFwd: '(γ₁,β₁,α₁,γ₂,β₂,α₂) = SiLU(t_emb)W',
        formulaBwd: '∂L/∂W_t ajusta modulação por t',
        descPt: 'Converte o tempo de ruído t ∈ [0,1] em 6 vetores de controle (escala, shift e gate) inicializados em 0.',
        descEn: 'Maps noise timestep t ∈ [0,1] into 6 control vectors (scale, shift, gate) initialized at zero.',
        bwdPt: 'Recebe gradientes de ambos AdaLN e Gates, especializando cada camada para ruído alto vs detalhe fino.',
        bwdEn: 'Receives gradients from both AdaLN and Gates, specializing layers for coarse noise vs fine detail.',
        sampleFwd: 't=0.42 → α₁=0.18',
        sampleBwd: '‖∇t‖ = 0.016',
      },
      {
        id: 'norm',
        label: 'RMSNorm + AdaLN',
        sub: '(1+γ₁)·RMS(x)+β₁',
        nx: 0.27,
        ny: 0.42,
        w: 132,
        h: 58,
        color: '#38bdf8',
        kind: 'norm',
        formulaFwd: 'x̂ = (x / RMS(x)) · (1 + γ₁) + β₁',
        formulaBwd: '∂L/∂x normalizado (estável)',
        descPt: 'Estabiliza a magnitude dos vetores e injeta a informação do timestep t.',
        descEn: 'Stabilizes vector magnitudes and injects timestep t conditioning.',
        bwdPt: 'Impede explosão de gradientes mantendo a variância unitária.',
        bwdEn: 'Prevents gradient explosion by keeping unit variance.',
        sampleFwd: 'RMS=1.00  γ₁=+0.12',
        sampleBwd: '‖∇‖ = 0.031',
      },
      {
        id: 'attn',
        label: 'QK-Norm + RoPE Attn',
        sub: 'Softmax(Q̂·K̂ᵀ/√d)V',
        nx: 0.50,
        ny: 0.42,
        w: 162,
        h: 88,
        color: '#ec4899',
        kind: 'attn',
        formulaFwd: 'Q̂=RoPE(RMS(xW_q)), K̂=RoPE(RMS(xW_k))',
        formulaBwd: '∂L/∂W_q, ∂L/∂W_k, ∂L/∂W_v, ∂L/∂W_o',
        descPt: 'Normaliza Q e K (evita NaN em bf16), rotaciona com RoPE 2D/3D para geometria exata e mistura todos os patches.',
        descEn: 'Normalizes Q & K (prevents bf16 NaNs), rotates via 2D/3D RoPE for exact geometry, and mixes all patches.',
        bwdPt: 'Refina quais patches devem conversar entre si (ex.: olho esquerdo ↔ olho direito, mão ↔ objeto).',
        bwdEn: 'Refines which patches should attend to each other (e.g. left eye ↔ right eye, hand ↔ object).',
        sampleFwd: 'A=[.58 .24 .11 .07]',
        sampleBwd: '‖∇Attn‖ = 0.049',
      },
      {
        id: 'ffn',
        label: 'SwiGLU + Gate α₂',
        sub: 'x + α₂·W₂(SiLU(xW₁)⊙xW₃)',
        nx: 0.73,
        ny: 0.42,
        w: 146,
        h: 64,
        color: '#10b981',
        kind: 'ffn',
        formulaFwd: 'y = x + α₂ · W₂(SiLU(x̂W₁) ⊙ x̂W₃)',
        formulaBwd: '∂L/∂α₂ = ⟨∂L/∂y, FFN(x̂)⟩',
        descPt: 'MLP multiplicativo com gate inicializado em 0: no step 1 o bloco começa como identidade perfeita!',
        descEn: 'Gated multiplicative MLP initialized at 0: at step 1 the block starts as a clean identity pass-through!',
        bwdPt: 'Abre gradualmente o gate α₂ à medida que o bloco aprende padrões úteis.',
        bwdEn: 'Gradually opens gate α₂ as the block learns useful visual patterns.',
        sampleFwd: 'α₂=0.27 → [0.61,-0.19]',
        sampleBwd: '‖∇FFN‖ = 0.036',
      },
      {
        id: 'out',
        label: 'v_pred / Loss',
        sub: 'Flow Matching MSE',
        nx: 0.91,
        ny: 0.42,
        w: 114,
        h: 62,
        color: '#34d399',
        kind: 'output',
        formulaFwd: 'L = ‖v_pred − (x_clean − ε)‖²',
        formulaBwd: '∇L = 2(v_pred − v_target)',
        descPt: 'Predição de velocidade no espaço latente; integrado por Euler ODE gera a imagem/vídeo final.',
        descEn: 'Latent velocity prediction; integrated by Euler ODE to generate the final image/video.',
        bwdPt: 'Sinal de erro que desce pela rede atualizando cada matriz W via AdamW/Muon.',
        bwdEn: 'Error signal flowing back to update every weight matrix W via AdamW/Muon.',
        sampleFwd: 'Loss = 0.167',
        sampleBwd: '∇L = -0.058',
      },
    ],
    edges: [
      { from: 'x_in', to: 'norm', color: '#22d3ee' },
      { from: 't_emb', to: 'norm', color: '#f59e0b', label: 'γ₁, β₁' },
      { from: 't_emb', to: 'ffn', color: '#f59e0b', curve: 32, label: 'γ₂, β₂, α₂' },
      { from: 'norm', to: 'attn', color: '#38bdf8' },
      { from: 'attn', to: 'ffn', color: '#ec4899', label: '× α₁' },
      { from: 'ffn', to: 'out', color: '#34d399' },
      { from: 'x_in', to: 'ffn', color: '#22d3ee', curve: -95, dashed: true, residual: true, label: 'Residual Highway (+ x)' },
    ],
  },

  moe: {
    titlePt: 'Bloco Sparse Top-K MoE (Qwen4-35B-A3B / DeepSeek)',
    titleEn: 'Sparse Top-K MoE Block (Qwen4-35B-A3B / DeepSeek)',
    whenPt: 'Multiplica a capacidade (ex.: 35B params) pagando o custo de um modelo pequeno (3B ativos): só os Top-K experts rodam por token!',
    whenEn: 'Scales capacity (e.g. 35B params) while paying the compute of a small model (3B active): only Top-K experts fire per token!',
    nodes: [
      {
        id: 'h_in',
        label: 'Token Hidden h',
        sub: 'h ∈ [B, N, d]',
        nx: 0.09,
        ny: 0.50,
        w: 118,
        h: 58,
        color: '#22d3ee',
        kind: 'tensor',
        formulaFwd: 'h = x + Attention(RMSNorm(x))',
        formulaBwd: '∂L/∂h = ∂L/∂h_skip + ∂L/∂h_moe',
        descPt: 'Cada token individual será roteado para os especialistas mais adequados ao seu conteúdo.',
        descEn: 'Each individual token is routed to the specialists best suited for its content.',
        bwdPt: 'Recebe gradientes apenas dos experts selecionados + Shared Expert.',
        bwdEn: 'Receives gradients only from the selected experts + Shared Expert.',
        sampleFwd: '[0.54, -0.31, 0.22]',
        sampleBwd: '‖∇h‖ = 0.039',
      },
      {
        id: 'router',
        label: 'Router Top-K',
        sub: 'Softmax(h·W_r)',
        nx: 0.27,
        ny: 0.50,
        w: 124,
        h: 66,
        color: '#f59e0b',
        kind: 'router',
        formulaFwd: 'g = TopK(Softmax(h · W_router), k=2)',
        formulaBwd: '∂L/∂W_r + Aux Load-Balance Loss',
        descPt: 'Rede leve que pontua todos os experts e escolhe apenas os Top-2 com maior probabilidade.',
        descEn: 'Lightweight gate scoring all experts and picking only the Top-2 highest probabilities.',
        bwdPt: 'Aprende a balancear a carga para nenhum expert ficar ocioso ou sobrecarregado.',
        bwdEn: 'Learns to balance load so no expert collapses or gets overloaded.',
        sampleFwd: '[.09, .58★, .06, .41★]',
        sampleBwd: '‖∇W_r‖ = 0.015',
      },
      {
        id: 'exp0',
        label: 'Expert 1',
        sub: 'SwiGLU',
        nx: 0.53,
        ny: 0.16,
        w: 118,
        h: 42,
        color: '#f59e0b',
        kind: 'expert',
        formulaFwd: 'E₁(h) = W₂(SiLU(hW₁) ⊙ hW₃)',
        formulaBwd: 'Só atualiza se selecionado no Top-K',
        descPt: 'Especialista 1 (ex.: código/geometria). Dorme quando não é escolhido — 0 FLOPs!',
        descEn: 'Specialist 1 (e.g. code/geometry). Sleeps when not chosen — 0 FLOPs!',
        bwdPt: 'Recebe gradiente somente pelos tokens que realmente passaram por ele.',
        bwdEn: 'Receives gradient only from tokens actually routed through it.',
        sampleFwd: 'g₁=0.09 (idle)',
        sampleBwd: '∇=0 (idle)',
      },
      {
        id: 'exp1',
        label: 'Expert 2',
        sub: 'SwiGLU',
        nx: 0.53,
        ny: 0.34,
        w: 118,
        h: 42,
        color: '#f59e0b',
        kind: 'expert',
        formulaFwd: 'E₂(h) = W₂(SiLU(hW₁) ⊙ hW₃)',
        formulaBwd: '∂L/∂W_E₂ = g₂ · ∂L/∂y',
        descPt: 'Especialista 2 (ativo!). Processa o token atual com peso g₂.',
        descEn: 'Specialist 2 (active!). Processes the current token with weight g₂.',
        bwdPt: 'Gradiente escalado pelo peso do roteador g₂.',
        bwdEn: 'Gradient scaled by router probability g₂.',
        sampleFwd: 'g₂=0.58 ★ ATIVO',
        sampleBwd: '‖∇E₂‖ = 0.041',
      },
      {
        id: 'exp2',
        label: 'Expert 3',
        sub: 'SwiGLU',
        nx: 0.53,
        ny: 0.52,
        w: 118,
        h: 42,
        color: '#f59e0b',
        kind: 'expert',
        formulaFwd: 'E₃(h) = W₂(SiLU(hW₁) ⊙ hW₃)',
        formulaBwd: 'Só atualiza se selecionado no Top-K',
        descPt: 'Especialista 3 (ex.: texturas/idiomas). Ativa sob demanda.',
        descEn: 'Specialist 3 (e.g. textures/languages). Activates on demand.',
        bwdPt: 'Recebe gradiente apenas quando selecionado.',
        bwdEn: 'Receives gradient only when selected.',
        sampleFwd: 'g₃=0.06 (idle)',
        sampleBwd: '∇=0 (idle)',
      },
      {
        id: 'exp3',
        label: 'Expert 4',
        sub: 'SwiGLU',
        nx: 0.53,
        ny: 0.70,
        w: 118,
        h: 42,
        color: '#f59e0b',
        kind: 'expert',
        formulaFwd: 'E₄(h) = W₂(SiLU(hW₁) ⊙ hW₃)',
        formulaBwd: '∂L/∂W_E₄ = g₄ · ∂L/∂y',
        descPt: 'Especialista 4 (ativo!). Complementa o Expert 2 para este token.',
        descEn: 'Specialist 4 (active!). Complements Expert 2 for this token.',
        bwdPt: 'Gradiente escalado pelo peso do roteador g₄.',
        bwdEn: 'Gradient scaled by router probability g₄.',
        sampleFwd: 'g₄=0.41 ★ ATIVO',
        sampleBwd: '‖∇E₄‖ = 0.033',
      },
      {
        id: 'shared',
        label: 'Shared Expert',
        sub: 'Sempre ativo',
        nx: 0.53,
        ny: 0.88,
        w: 124,
        h: 42,
        color: '#10b981',
        kind: 'ffn',
        formulaFwd: 'E_shared(h) roda em 100% dos tokens',
        formulaBwd: 'Sempre recebe ∂L/∂W_shared',
        descPt: 'Captura conhecimento comum a todos os tokens para os outros experts se especializarem de verdade.',
        descEn: 'Captures common knowledge across all tokens so routed experts can truly specialize.',
        bwdPt: 'Estabiliza o treino fornecendo gradiente contínuo em todos os steps.',
        bwdEn: 'Stabilizes training by providing continuous gradient flow every step.',
        sampleFwd: '100% ON',
        sampleBwd: '‖∇S‖ = 0.029',
      },
      {
        id: 'combine',
        label: 'Weighted Sum',
        sub: 'Σ gᵢ·Eᵢ(h) + S',
        nx: 0.76,
        ny: 0.50,
        w: 124,
        h: 58,
        color: '#ec4899',
        kind: 'norm',
        formulaFwd: 'y = h + E_shared(h) + Σ_{i∈TopK} gᵢ·Eᵢ(h)',
        formulaBwd: '∂L/∂gᵢ = ⟨∂L/∂y, Eᵢ(h)⟩',
        descPt: 'Soma ponderada das saídas dos Top-K experts + Shared Expert + Residual.',
        descEn: 'Weighted sum of Top-K expert outputs + Shared Expert + Residual.',
        bwdPt: 'Produz o sinal que ensina o Router quais experts deram a melhor resposta!',
        bwdEn: 'Produces the learning signal telling the Router which experts gave the best answer!',
        sampleFwd: '0.58·E₂ + 0.41·E₄ + S',
        sampleBwd: '‖∇y‖ = 0.045',
      },
      {
        id: 'out',
        label: 'Next Layer / Loss',
        sub: '3B active / 35B total',
        nx: 0.92,
        ny: 0.50,
        w: 112,
        h: 58,
        color: '#34d399',
        kind: 'output',
        formulaFwd: 'Output → Próximo bloco ou Head',
        formulaBwd: '∇Loss viaja de volta ao Router e Experts',
        descPt: 'Mesma qualidade de um modelo denso gigante com 5–10× menos computação por token.',
        descEn: 'Matches a giant dense model with 5–10× less compute per token.',
        bwdPt: 'Propaga o erro de volta apenas pelos caminhos que foram ativados.',
        bwdEn: 'Backpropagates error strictly through the activated pathways.',
        sampleFwd: 'FLOPs: -75%',
        sampleBwd: '∇L = -0.052',
      },
    ],
    edges: [
      { from: 'h_in', to: 'router', color: '#22d3ee' },
      { from: 'h_in', to: 'shared', color: '#10b981', curve: 50 },
      { from: 'router', to: 'exp0', color: '#f59e0b', expertIdx: 0 },
      { from: 'router', to: 'exp1', color: '#f59e0b', expertIdx: 1 },
      { from: 'router', to: 'exp2', color: '#f59e0b', expertIdx: 2 },
      { from: 'router', to: 'exp3', color: '#f59e0b', expertIdx: 3 },
      { from: 'exp0', to: 'combine', color: '#f59e0b', expertIdx: 0 },
      { from: 'exp1', to: 'combine', color: '#f59e0b', expertIdx: 1 },
      { from: 'exp2', to: 'combine', color: '#f59e0b', expertIdx: 2 },
      { from: 'exp3', to: 'combine', color: '#f59e0b', expertIdx: 3 },
      { from: 'shared', to: 'combine', color: '#10b981', curve: 40 },
      { from: 'combine', to: 'out', color: '#34d399' },
      { from: 'h_in', to: 'combine', color: '#22d3ee', curve: -135, dashed: true, residual: true, label: 'Residual (+ h)' },
    ],
  },

  hybrid_block: {
    titlePt: 'Bloco Híbrido Linear + Full GQA (Estilo Qwen4-35B-A3B)',
    titleEn: 'Hybrid Linear + Full GQA Block (Qwen4-35B-A3B Style)',
    whenPt: 'Perfeito para sequências muito longas (LLMs de contexto gigante ou vídeo longo): 3 camadas O(N) ultra-rápidas + 1 camada Full GQA a cada 4.',
    whenEn: 'Perfect for very long sequences (long-context LLMs or long video): 3 fast O(N) layers + 1 Full GQA layer every 4.',
    nodes: [
      {
        id: 'x_in',
        label: 'Long Sequence',
        sub: 'N = 32k–128k tokens',
        nx: 0.09,
        ny: 0.50,
        w: 122,
        h: 58,
        color: '#22d3ee',
        kind: 'tensor',
        formulaFwd: 'x ∈ [B, N, d] (sem gargalo N²)',
        formulaBwd: '∂L/∂x via Chunked Linear Scan',
        descPt: 'Sequência longa onde atenção N×N tradicional explodiria a VRAM.',
        descEn: 'Long sequence where standard N×N attention would blow up VRAM.',
        bwdPt: 'Gradientes fluem em tempo linear O(N) pelas 3 primeiras camadas.',
        bwdEn: 'Gradients flow in linear O(N) time across the first 3 layers.',
        sampleFwd: 'N=65536  d=2048',
        sampleBwd: '‖∇x‖ = 0.035',
      },
      {
        id: 'lin1',
        label: 'L1 · Gated Linear',
        sub: 'Sₜ = αSₜ₋₁ + k⊗v',
        nx: 0.27,
        ny: 0.50,
        w: 126,
        h: 64,
        color: '#38bdf8',
        kind: 'norm',
        formulaFwd: 'Sₜ = αₜ·Sₜ₋₁ + kₜ⊗vₜ ;  oₜ = SiLU(z)·(qₜ·Sₜ)',
        formulaBwd: 'Reverse scan ∂L/∂Sₜ em O(N)',
        descPt: 'Camada 1: acumula memória num estado recorrente fixo S sem montar matriz N×N!',
        descEn: 'Layer 1: accumulates memory in a fixed recurrent state S without building an N×N matrix!',
        bwdPt: 'Backprop eficiente por chunks em tempo linear O(N).',
        bwdEn: 'Efficient chunked backprop in linear O(N) time.',
        sampleFwd: 'O(N) · KV=0 MB',
        sampleBwd: '‖∇S₁‖ = 0.024',
      },
      {
        id: 'lin2',
        label: 'L2–L3 · Linear ×2',
        sub: 'Memória + Gate SiLU',
        nx: 0.47,
        ny: 0.50,
        w: 132,
        h: 64,
        color: '#6366f1',
        kind: 'norm',
        formulaFwd: '2 camadas Gated DeltaNet / Linear Attn',
        formulaBwd: '∂L/∂α aprende o que esquecer vs lembrar',
        descPt: 'Camadas 2 e 3: refinam o estado recorrente e filtram ruído com o gate multiplicativo SiLU.',
        descEn: 'Layers 2 & 3: refine recurrent state and filter noise via multiplicative SiLU gating.',
        bwdPt: 'O gate de decaimento α aprende automaticamente o que manter na memória longa.',
        bwdEn: 'Decay gate α automatically learns what to retain in long-term memory.',
        sampleFwd: 'α=0.94  O(N)',
        sampleBwd: '‖∇S₂₃‖ = 0.029',
      },
      {
        id: 'full_gqa',
        label: 'L4 · Full GQA Attn',
        sub: 'Precisão global exata',
        nx: 0.69,
        ny: 0.50,
        w: 152,
        h: 84,
        color: '#ec4899',
        kind: 'attn',
        formulaFwd: 'Softmax(Q·K_kvᵀ / √d)·V_kv (GQA 4:1)',
        formulaBwd: '∂L/∂Q, ∂L/∂K_kv, ∂L/∂V_kv (recuperação exata)',
        descPt: 'A cada 4 camadas, faz atenção Softmax completa com GQA (menos cabeças KV) para recall exato de qualquer token!',
        descEn: 'Every 4th layer runs full Softmax GQA (fewer KV heads) for razor-sharp exact recall of any token!',
        bwdPt: 'Corrige erros de compressão das camadas lineares trazendo precisão global exata.',
        bwdEn: 'Corrects compression drift from linear layers by restoring exact global recall.',
        sampleFwd: 'KV -75% · Exact',
        sampleBwd: '‖∇GQA‖ = 0.051',
      },
      {
        id: 'out',
        label: 'SwiGLU / MoE Out',
        sub: '4× menos KV Cache',
        nx: 0.90,
        ny: 0.50,
        w: 120,
        h: 62,
        color: '#34d399',
        kind: 'output',
        formulaFwd: 'y = h + FFN/MoE(RMSNorm(h))',
        formulaBwd: '∇Loss flui de volta por GQA + Linear',
        descPt: 'Entrega qualidade de Transformer completo com 4× menos KV-cache e velocidade linear!',
        descEn: 'Delivers full Transformer quality with 4× smaller KV-cache and linear speed!',
        bwdPt: 'Propaga a loss de volta para toda a pilha híbrida.',
        bwdEn: 'Propagates loss back across the entire hybrid stack.',
        sampleFwd: 'Speed: 3.4×',
        sampleBwd: '∇L = -0.048',
      },
    ],
    edges: [
      { from: 'x_in', to: 'lin1', color: '#22d3ee' },
      { from: 'lin1', to: 'lin2', color: '#38bdf8', label: 'State S₁' },
      { from: 'lin2', to: 'full_gqa', color: '#6366f1', label: 'State S₃' },
      { from: 'full_gqa', to: 'out', color: '#ec4899', label: 'Global Recall' },
      { from: 'x_in', to: 'out', color: '#22d3ee', curve: -108, dashed: true, residual: true, label: 'Residual Highway (+ x)' },
    ],
  },
};

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function quadPoint(
  t: number,
  x0: number,
  y0: number,
  cx: number,
  cy: number,
  x1: number,
  y1: number,
) {
  const mt = 1 - t;
  return {
    x: mt * mt * x0 + 2 * mt * t * cx + t * t * x1,
    y: mt * mt * y0 + 2 * mt * t * cy + t * t * y1,
  };
}

function buildLiveBlueprintGraph(bp: LiveBlueprintInput): XRayGraphDef {
  const nodes: XRayNode[] = [];
  const edges: XRayEdge[] = [];
  const tokens = bp.stem.stem_type === 'token_embed';
  const languageHead = bp.head.head_type === 'lm_head';
  const hasCond = !tokens && bp.modality !== 'world_model' && bp.stem.cond_dim > 0;
  const hasGuide = !tokens && (bp.stem.guide_channels || 0) > 0;
  const hasAudio = bp.modality === 'omni_av_dit';
  const stacks = bp.stacks;
  const totalCols = 2 + Math.max(1, stacks.length); // stem + stacks + head
  const colX = (colIdx: number) => 0.10 + (colIdx / Math.max(1, totalCols - 1)) * 0.80;
  const mainY = hasCond || hasAudio ? 0.36 : 0.48;

  // 1. Input Stem node
  const chDesc = tokens ? `IDs (V=${bp.stem.vocab_size})` : hasGuide ? `${bp.stem.in_channels}+${bp.stem.guide_channels}ch` : `${bp.stem.in_channels}ch`;
  nodes.push({
    id: 'live_stem',
    label: `${bp.stem.stem_type}`,
    sub: `${chDesc} → d=${bp.stem.hidden_size}`,
    nx: colX(0),
    ny: mainY,
    w: 136,
    h: 62,
    color: '#22d3ee',
    kind: 'tensor',
    formulaFwd: tokens ? `E[ids] → [B, S, ${bp.stem.hidden_size}]` : `x₀ = ${bp.stem.stem_type}(${hasGuide ? 'z_t ‖ guide' : 'x_in'}) + ${bp.stem.pos_encoding}`,
    formulaBwd: '∂L/∂W_stem ← gradiente do 1º bloco + residual',
    descPt: `Stem da sua arquitetura (${bp.name}): converte entrada ${chDesc} em tokens d=${bp.stem.hidden_size} com ${bp.stem.pos_encoding}.`,
    descEn: `Your architecture's stem (${bp.name}): converts ${chDesc} input into d=${bp.stem.hidden_size} tokens with ${bp.stem.pos_encoding}.`,
    bwdPt: tokens ? 'O gradiente chega às linhas dos tokens usados na entrada.' : 'Ajusta a projeção inicial de patches/tokens para extrair bordas, cores e alinhamento espacial do guide.',
    bwdEn: tokens ? 'Gradients reach the embedding rows for the input tokens.' : 'Updates the initial patch/token projection to capture edges, colors, and guide alignment.',
    sampleFwd: `d=${bp.stem.hidden_size} · ${bp.stem.pos_encoding}`,
    sampleBwd: '∇L → stem',
  });

  // Optional parallel Conditioning / Ref / Audio stream
  if (hasCond || hasAudio) {
    nodes.push({
      id: 'live_cond',
      label: hasAudio ? 'Audio 1D / Cond' : 'Cond / Ref Stream',
      sub: hasAudio ? `audio ${bp.stem.audio_channels}ch` : `cond_dim=${bp.stem.cond_dim}`,
      nx: colX(0),
      ny: 0.78,
      w: 136,
      h: 56,
      color: '#a78bfa',
      kind: 'cond',
      formulaFwd: hasAudio
        ? 'a₀ = PatchEmbed1D(audio) + ModalityEmb'
        : `c₀ = Linear(${bp.stem.cond_dim} → ${bp.stem.hidden_size})`,
      formulaBwd: '∂L/∂W_cond ← fluxo de atenção conjunta / cross-attn',
      descPt: hasAudio
        ? 'Fluxo paralelo de áudio 1D que se funde com o vídeo nos blocos de atenção conjunta.'
        : `Fluxo paralelo de condicionamento (texto ou imagem de referência, dim=${bp.stem.cond_dim}) injetado nos blocos.`,
      descEn: hasAudio
        ? 'Parallel 1D audio stream fusing with video inside joint attention blocks.'
        : `Parallel conditioning stream (text or reference image, dim=${bp.stem.cond_dim}) injected into blocks.`,
      bwdPt: 'Propaga o gradiente de volta para a projeção das referências/texto.',
      bwdEn: 'Backpropagates gradients into the reference/text conditioning projection.',
      sampleFwd: hasAudio ? `aud=${bp.stem.audio_channels}ch` : `c=${bp.stem.cond_dim}d`,
      sampleBwd: '∇L → cond',
    });
  }

  // 2. Stack nodes (one glowing node per real BlockStackSpec in the user's graph!)
  let prevId = 'live_stem';
  stacks.forEach((st, idx) => {
    const id = `live_stack_${idx}`;
    const hybrid = st.block_type === 'hybrid_block';
    const isAttnHeavy = st.block_type !== 'unet_resblock' && (hybrid || st.attention_type !== 'none');
    const attention = hybrid ? `linear_attn / GQA × ${st.hybrid_full_every}` : st.attention_type;
    const isMoe = st.ffn_type === 'moe';
    const accent = isMoe ? '#f59e0b' : st.block_type === 'mmdit_block' ? '#ec4899' : '#38bdf8';
    const ffnTag = isMoe ? `MoE ${st.num_experts}E top-${st.top_k}` : st.ffn_type;
    nodes.push({
      id,
      label: `${st.num_layers}× ${st.block_type.replace('_block', '').toUpperCase()}`,
      sub: `d=${st.hidden_size} · h=${st.num_heads} · ${ffnTag}`,
      nx: colX(idx + 1),
      ny: mainY,
      w: isAttnHeavy ? 156 : 138,
      h: isAttnHeavy ? 88 : 66,
      color: accent,
      kind: isAttnHeavy ? 'attn' : isMoe ? 'router' : 'ffn',
      formulaFwd: `${st.num_layers}L: ${st.norm_type}${st.qk_norm ? '+QK' : ''} → ${attention} → ${ffnTag} (${st.modulation})`,
      formulaBwd: `∂L/∂W em cada uma das ${st.num_layers} camadas (visível em Blocks!)`,
      descPt: `Estágio "${st.name}": ${st.num_layers} camadas com atenção ${attention}, FFN ${ffnTag}, ${st.norm_type}${st.qk_norm ? ' + QK-Norm' : ''} e modulação ${st.modulation}.`,
      descEn: `Stage "${st.name}": ${st.num_layers} layers using ${attention} attention, ${ffnTag} FFN, ${st.norm_type}${st.qk_norm ? ' + QK-Norm' : ''}, and ${st.modulation} modulation.`,
      bwdPt: `Os gradientes passam pelas ${st.num_layers} camadas e também pela rodovia residual (+ x), alimentando o heatmap Blocks da telemetria.`,
      bwdEn: `Gradients flow through all ${st.num_layers} layers plus the residual highway (+ x), feeding the telemetry Blocks heatmap.`,
      sampleFwd: `${attention} · ${ffnTag}`,
      sampleBwd: `∇L → ${st.name}`,
    });

    edges.push({
      from: prevId,
      to: id,
      color: idx === 0 ? '#22d3ee' : accent,
      label: idx === 0 ? `d=${st.hidden_size}` : `${stacks[idx - 1].num_layers}L out`,
    });

    if (hasCond && (st.block_type === 'mmdit_block' || st.modulation === 'cross_attn' || st.attention_type === 'cross_attn')) {
      edges.push({
        from: 'live_cond',
        to: id,
        color: '#a78bfa',
        curve: 28 + idx * 14,
        label: idx === 0 ? (st.block_type === 'mmdit_block' ? 'Joint Attn' : 'Cross-Attn') : undefined,
      });
    }

    prevId = id;
  });

  // 3. Output Head & Loss
  nodes.push({
    id: 'live_head',
    label: bp.head.head_type,
    sub: languageHead ? `V=${bp.head.vocab_size}` : `${bp.head.out_channels}ch · ${bp.head.objective}`,
    nx: colX(totalCols - 1),
    ny: mainY,
    w: 132,
    h: 64,
    color: '#34d399',
    kind: 'output',
    formulaFwd: `y = ${bp.head.head_type}(Norm(h)) → ${bp.head.objective}`,
    formulaBwd: `∇Loss (${bp.head.objective}) → inicia backprop`,
    descPt: languageHead ? `Projeta cada posição em ${bp.head.vocab_size} logits. Objetivo: ${bp.head.objective}.` : `Saída da sua arquitetura (${bp.total_params_m}M params · ${bp.total_layers}L · ~${bp.est_vram_train_gb}GB VRAM): projeta para ${bp.head.out_channels} canais e calcula ${bp.head.objective}.`,
    descEn: languageHead ? `Projects each position to ${bp.head.vocab_size} logits. Objective: ${bp.head.objective}.` : `Your architecture's output (${bp.total_params_m}M params · ${bp.total_layers}L · ~${bp.est_vram_train_gb}GB VRAM): projects to ${bp.head.out_channels} channels and computes ${bp.head.objective}.`,
    bwdPt: 'Calcula o erro contra o alvo e dispara o sinal ∇Loss de volta por todos os estágios!',
    bwdEn: 'Computes the error against the target and sends ∇Loss back across every stage!',
    sampleFwd: `${bp.total_params_m}M · ${bp.total_layers}L`,
    sampleBwd: '∇L → head',
  });

  edges.push({ from: prevId, to: 'live_head', color: '#34d399' });
  return {
    titlePt: `Sua Arquitetura ao Vivo: ${bp.name} (${bp.total_params_m}M · ${bp.total_layers}L)`,
    titleEn: `Your Live Architecture: ${bp.name} (${bp.total_params_m}M · ${bp.total_layers}L)`,
    whenPt: `Este é o raio-x do modelo montado no seu canvas (${bp.modality}, ~${bp.est_vram_train_gb} GB VRAM). Alterne Forward ↔ Backward ou clique em qualquer estágio para inspecionar!`,
    whenEn: `This is the live X-Ray of the model built on your canvas (${bp.modality}, ~${bp.est_vram_train_gb} GB VRAM). Toggle Forward ↔ Backward or click any stage to inspect!`,
    nodes,
    edges,
  };
}

interface Props {
  archId: XRayArchId;
  liveBlueprint?: LiveBlueprintInput | null;
  direction: 'forward' | 'backward';
  onDirectionChange: (dir: 'forward' | 'backward') => void;
  isPt: boolean;
}

export function NeuralXRayCanvas({ archId, liveBlueprint, direction, onDirectionChange, isPt }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState<number>(1);
  const [selectedNodeId, setSelectedNodeId] = useState<string>('');
  const [hoveredNodeId, setHoveredNodeId] = useState<string>('');

  const graph = useMemo(() => {
    if (archId === 'live_blueprint' && liveBlueprint) {
      return buildLiveBlueprintGraph(liveBlueprint);
    }
    const key = (archId === 'live_blueprint' ? 'mmdit_block' : archId) as Exclude<XRayArchId, 'live_blueprint'>;
    return XRAY_GRAPHS[key] || XRAY_GRAPHS.mmdit_block;
  }, [archId, liveBlueprint]);

  // Reset selected node when switching architecture
  useEffect(() => {
    setSelectedNodeId(archId === 'live_blueprint' ? 'live_stack_0' : graph.nodes[2]?.id ?? '');
  }, [archId, graph.titleEn]);

  const activeNode = useMemo(
    () => graph.nodes.find((n) => n.id === selectedNodeId) || graph.nodes[0],
    [graph.nodes, selectedNodeId],
  );

  // Store refs for the 60fps loop so it never tears down on hover
  const stateRef = useRef({
    playing,
    speed,
    direction,
    selectedNodeId,
    hoveredNodeId,
    phase: 0,
  });
  stateRef.current.playing = playing;
  stateRef.current.speed = speed;
  stateRef.current.direction = direction;
  stateRef.current.selectedNodeId = selectedNodeId;
  stateRef.current.hoveredNodeId = hoveredNodeId;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let lastTs = performance.now();

    const render = (now: number) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;
      if (stateRef.current.playing) {
        stateRef.current.phase += dt * 0.55 * stateRef.current.speed;
      }
      const phase = stateRef.current.phase;
      const dir = stateRef.current.direction;
      const isBwd = dir === 'backward';

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const W = Math.max(640, rect.width || 960);
      const H = 370;
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
      }

      ctx.save();
      ctx.scale(dpr, dpr);

      // 1. Deep space neural canvas background
      const bg = ctx.createRadialGradient(W * 0.5, H * 0.5, 20, W * 0.5, H * 0.5, W * 0.65);
      bg.addColorStop(0, isBwd ? '#1c120d' : '#0f172a');
      bg.addColorStop(1, '#050811');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      // Subtle blueprint dot grid
      ctx.fillStyle = 'rgba(148, 163, 184, 0.11)';
      for (let gx = 20; gx < W; gx += 28) {
        for (let gy = 20; gy < H; gy += 28) {
          ctx.fillRect(gx, gy, 1.2, 1.2);
        }
      }

      // Compute pixel centers for all nodes
      const nodePos = new Map<string, { x: number; y: number; w: number; h: number; node: XRayNode }>();
      const sx = W / 960;
      for (const n of graph.nodes) {
        const w = Math.max(96, n.w * Math.min(1.05, Math.max(0.78, sx)));
        const h = n.h;
        nodePos.set(n.id, { x: n.nx * W, y: n.ny * H, w, h, node: n });
      }

      // MoE dynamic active top-2 experts (cycles smoothly every ~3.5s)
      const moeStep = Math.floor(phase * 0.6) % 4;
      const activeExperts = new Set<number>([moeStep, (moeStep + 2) % 4]);

      // 2. Draw glowing Bezier wires & animated data/gradient particles
      for (const edge of graph.edges) {
        const a = nodePos.get(edge.from);
        const b = nodePos.get(edge.to);
        if (!a || !b) continue;

        const isInactiveExpert = edge.expertIdx !== undefined && !activeExperts.has(edge.expertIdx);
        const x0 = edge.residual ? a.x : a.x + a.w / 2;
        const y0 = edge.residual ? a.y - a.h / 2 : a.y;
        const x1 = edge.residual ? b.x : b.x - b.w / 2;
        const y1 = edge.residual ? b.y - b.h / 2 : b.y;
        const cx = (x0 + x1) / 2;
        const cy = (y0 + y1) / 2 + (edge.curve ?? 0);

        const wireColor = isBwd ? (edge.residual ? '#fb923c' : '#f59e0b') : edge.color;

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.quadraticCurveTo(cx, cy, x1, y1);
        ctx.strokeStyle = wireColor;
        ctx.globalAlpha = isInactiveExpert ? 0.14 : edge.residual ? 0.5 : 0.42;
        ctx.lineWidth = isInactiveExpert ? 1.2 : edge.residual ? 2 : 2.4;
        if (edge.dashed || isInactiveExpert) ctx.setLineDash([6, 5]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Soft outer glow on active wires
        if (!isInactiveExpert) {
          ctx.globalAlpha = 0.14;
          ctx.lineWidth = 7;
          ctx.stroke();
        }

        // Edge label
        if (edge.label && !isInactiveExpert) {
          const mid = quadPoint(0.5, x0, y0, cx, cy, x1, y1);
          ctx.globalAlpha = 0.85;
          ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
          ctx.textAlign = 'center';
          ctx.fillStyle = wireColor;
          ctx.fillText(edge.label, mid.x, mid.y - 7);
        }

        // Flowing particles (3 per active wire)
        if (!isInactiveExpert) {
          const count = edge.residual ? 2 : 3;
          for (let p = 0; p < count; p++) {
            const rawT = (phase * 0.72 + p / count) % 1;
            const t = isBwd ? 1 - rawT : rawT;
            const pt = quadPoint(t, x0, y0, cx, cy, x1, y1);

            // Particle halo
            const grad = ctx.createRadialGradient(pt.x, pt.y, 0.5, pt.x, pt.y, 11);
            grad.addColorStop(0, '#ffffff');
            grad.addColorStop(0.35, wireColor);
            grad.addColorStop(1, 'rgba(0,0,0,0)');
            ctx.globalAlpha = 0.95;
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 11, 0, Math.PI * 2);
            ctx.fill();

            // Crisp core dot
            ctx.fillStyle = '#ffffff';
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 2.6, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.restore();
      }

      // 3. Draw neural operation nodes with live micro-visualizations inside!
      const totalNodes = graph.nodes.length;
      const activeWaveIdx = Math.floor((isBwd ? 1 - (phase * 0.35) % 1 : (phase * 0.35) % 1) * totalNodes);

      graph.nodes.forEach((n, idx) => {
        const pos = nodePos.get(n.id)!;
        const left = pos.x - pos.w / 2;
        const top = pos.y - pos.h / 2;
        const isSelected = n.id === stateRef.current.selectedNodeId;
        const isHovered = n.id === stateRef.current.hoveredNodeId;
        const isWave = idx === activeWaveIdx;

        // Dim inactive experts in MoE
        let isIdleExpert = false;
        if (archId === 'moe' && n.kind === 'expert') {
          const eIdx = Number(n.id.replace('exp', ''));
          isIdleExpert = !activeExperts.has(eIdx);
        }

        const accent = isBwd ? (n.kind === 'output' ? '#f43f5e' : '#f59e0b') : n.color;

        ctx.save();
        ctx.globalAlpha = isIdleExpert ? 0.32 : 1;

        // Glow halo for active/selected node
        if ((isSelected || isHovered || isWave) && !isIdleExpert) {
          ctx.shadowColor = accent;
          ctx.shadowBlur = isSelected ? 22 : 14;
        }

        // Card fill
        const cardGrad = ctx.createLinearGradient(left, top, left, top + pos.h);
        cardGrad.addColorStop(0, isSelected ? 'rgba(30, 41, 59, 0.96)' : 'rgba(15, 23, 42, 0.92)');
        cardGrad.addColorStop(1, 'rgba(7, 11, 22, 0.95)');
        drawRoundedRect(ctx, left, top, pos.w, pos.h, 11);
        ctx.fillStyle = cardGrad;
        ctx.fill();

        ctx.lineWidth = isSelected ? 2.4 : isHovered ? 2 : 1.3;
        ctx.strokeStyle = isSelected ? '#ffffff' : accent;
        ctx.stroke();
        ctx.shadowBlur = 0;

        // Top color bar
        drawRoundedRect(ctx, left + 10, top + 4, pos.w - 20, 2.5, 2);
        ctx.fillStyle = accent;
        ctx.fill();

        // Micro-visualization inside Attention nodes (live 4x4 heatmap!)
        if (n.kind === 'attn') {
          const cell = 11;
          const gap = 3;
          const gridW = 4 * cell + 3 * gap;
          const gx0 = pos.x - gridW / 2;
          const gy0 = top + 33;
          for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
              const pulse = 0.25 + 0.7 * (0.5 + 0.5 * Math.sin(phase * 3.2 + r * 1.4 - c * 0.9));
              const diag = r === c ? 0.95 : pulse * 0.72;
              ctx.fillStyle = isBwd ? `rgba(245, 158, 11, ${diag})` : r === c ? `rgba(236, 72, 153, ${diag})` : `rgba(56, 189, 248, ${diag})`;
              drawRoundedRect(ctx, gx0 + c * (cell + gap), gy0 + r * (cell * 0.72 + 2), cell, cell * 0.72, 2);
              ctx.fill();
            }
          }
        }

        // Node title
        ctx.fillStyle = '#f8fafc';
        ctx.font = '700 11px Inter, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(n.label, pos.x, top + 20);

        // Subtitle / live simulated numeric readout
        ctx.fillStyle = isBwd ? '#fcd34d' : '#94a3b8';
        ctx.font = '500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        if (n.kind === 'attn') {
          ctx.fillText(isBwd ? n.sampleBwd : n.sub, pos.x, top + pos.h - 7);
        } else {
          // Animated simulated live number
          const liveVal = isBwd
            ? n.sampleBwd
            : n.kind === 'output'
              ? `Loss ${(0.18 + 0.04 * Math.sin(phase * 1.5)).toFixed(3)}`
              : n.sub;
          ctx.fillText(liveVal, pos.x, top + 36);
          if (pos.h >= 54) {
            ctx.fillStyle = accent;
            ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';
            const dyn = isBwd
              ? `∂L/∂W ${(0.02 + 0.03 * Math.abs(Math.sin(phase * 2 + idx))).toFixed(3)}`
              : n.sampleFwd;
            ctx.fillText(dyn, pos.x, top + pos.h - 8);
          }
        }

        ctx.restore();
      });

      // 4. Direction HUD pill in top-left of canvas
      ctx.save();
      drawRoundedRect(ctx, 14, 12, 210, 26, 8);
      ctx.fillStyle = isBwd ? 'rgba(120, 53, 15, 0.75)' : 'rgba(8, 51, 68, 0.75)';
      ctx.fill();
      ctx.strokeStyle = isBwd ? 'rgba(245, 158, 11, 0.6)' : 'rgba(34, 211, 238, 0.6)';
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = isBwd ? '#fde68a' : '#a5f3fc';
      ctx.font = '700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(
        isBwd
          ? isPt
            ? '← BACKWARD: ∂Loss/∂W (Gradientes)'
            : '← BACKWARD: ∂Loss/∂W (Gradients)'
          : isPt
            ? '→ FORWARD: Fluxo de Tensores'
            : '→ FORWARD: Live Tensor Flow',
        24,
        29,
      );
      ctx.restore();

      ctx.restore();
      rafId = window.requestAnimationFrame(render);
    };

    rafId = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(rafId);
  }, [archId, graph, isPt]);

  const hitTest = (clientX: number, clientY: number): string => {
    const canvas = canvasRef.current;
    if (!canvas) return '';
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const W = rect.width || 960;
    const H = rect.height || 370;
    const sx = W / 960;
    for (const n of graph.nodes) {
      const w = Math.max(96, n.w * Math.min(1.05, Math.max(0.78, sx)));
      const h = n.h;
      const cx = n.nx * W;
      const cy = n.ny * H;
      if (x >= cx - w / 2 && x <= cx + w / 2 && y >= cy - h / 2 && y <= cy + h / 2) {
        return n.id;
      }
    }
    return '';
  };

  return (
    <div className="flex flex-col gap-3">
      {/* Control Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/75 px-3 py-2">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            className="px-2.5 py-1.5 rounded-lg text-xs font-semibold border border-slate-700 bg-slate-800/80 text-slate-100 hover:bg-slate-700 cursor-pointer flex items-center gap-1.5"
          >
            {playing ? <Pause className="w-3.5 h-3.5 text-cyan-300" /> : <Play className="w-3.5 h-3.5 text-emerald-300" />}
            {playing ? (isPt ? 'Pausar' : 'Pause') : (isPt ? 'Animar' : 'Play')}
          </button>

          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950/70 p-0.5">
            <button
              type="button"
              onClick={() => onDirectionChange('forward')}
              className={`px-2.5 py-1 rounded-md text-xs font-semibold cursor-pointer flex items-center gap-1 transition-all ${
                direction === 'forward' ? 'bg-cyan-500/25 text-cyan-200 border border-cyan-400/50' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <ArrowRight className="w-3.5 h-3.5" /> {isPt ? 'Forward (Dados)' : 'Forward (Data)'}
            </button>
            <button
              type="button"
              onClick={() => onDirectionChange('backward')}
              className={`px-2.5 py-1 rounded-md text-xs font-semibold cursor-pointer flex items-center gap-1 transition-all ${
                direction === 'backward' ? 'bg-amber-500/25 text-amber-200 border border-amber-400/50' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <ArrowLeft className="w-3.5 h-3.5" /> {isPt ? 'Backward (Gradientes)' : 'Backward (Gradients)'}
            </button>
          </div>
        </div>

        <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
          <Gauge className="w-3.5 h-3.5 text-pink-400" />
          {[0.5, 1, 2].map((sp) => (
            <button
              key={sp}
              type="button"
              onClick={() => setSpeed(sp)}
              className={`px-2 py-0.5 rounded-md font-mono cursor-pointer border ${
                speed === sp
                  ? 'border-pink-400/60 bg-pink-500/20 text-pink-200'
                  : 'border-slate-700 bg-slate-800/50 text-slate-400 hover:text-slate-200'
              }`}
            >
              {sp}×
            </button>
          ))}
          <span className="hidden sm:inline ml-2 text-slate-500">
            {isPt ? 'Clique em qualquer bloco no canvas para inspecionar' : 'Click any block on the canvas to inspect'}
          </span>
        </div>
      </div>

      {/* Interactive 60fps Neural Canvas */}
      <div className="relative rounded-2xl border border-cyan-500/30 bg-[#050811] overflow-x-auto shadow-inner">
        <canvas
          ref={canvasRef}
          style={{ width: '100%', minWidth: archId === 'live_blueprint' ? graph.nodes.length * 196 : undefined, height: 370, display: 'block', cursor: hoveredNodeId ? 'pointer' : 'default' }}
          onMouseMove={(e) => setHoveredNodeId(hitTest(e.clientX, e.clientY))}
          onMouseLeave={() => setHoveredNodeId('')}
          onClick={(e) => {
            const id = hitTest(e.clientX, e.clientY);
            if (id) setSelectedNodeId(id);
          }}
        />
      </div>

      {/* Live Inspected Operation Card + Architecture Guide */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
        <div className="lg:col-span-7 rounded-2xl border border-pink-500/35 bg-slate-900/80 p-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-pink-400 shrink-0" />
              <span className="text-sm font-bold text-white">{activeNode.label}</span>
              <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-cyan-300">{activeNode.sub}</span>
            </div>
            <span
              className={`text-[10px] font-mono uppercase px-2 py-0.5 rounded border ${
                direction === 'forward'
                  ? 'border-cyan-500/40 bg-cyan-950/50 text-cyan-200'
                  : 'border-amber-500/40 bg-amber-950/50 text-amber-200'
              }`}
            >
              {direction === 'forward' ? 'Forward Pass' : 'Backward · ∂Loss/∂W'}
            </span>
          </div>

          <div className="mt-2.5 rounded-xl bg-slate-950/90 border border-slate-800 px-3 py-2 font-mono text-xs text-emerald-300 overflow-x-auto">
            {direction === 'forward' ? activeNode.formulaFwd : activeNode.formulaBwd}
          </div>

          <p className="text-xs text-slate-200 mt-2.5 leading-relaxed">
            {direction === 'forward'
              ? isPt
                ? activeNode.descPt
                : activeNode.descEn
              : isPt
                ? activeNode.bwdPt
                : activeNode.bwdEn}
          </p>
        </div>

        <div className="lg:col-span-5 rounded-2xl border border-amber-500/30 bg-amber-950/15 p-4 flex flex-col justify-between gap-2">
          <div>
            <div className="text-xs font-bold text-amber-300">{isPt ? graph.titlePt : graph.titleEn}</div>
            <p className="text-xs text-amber-100/90 mt-1.5 leading-relaxed">
              <span className="font-bold text-amber-400">{isPt ? 'Quando usar: ' : 'When to use: '}</span>
              {isPt ? graph.whenPt : graph.whenEn}
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5 pt-2 border-t border-amber-500/20">
            {graph.nodes.map((n) => (
              <button
                key={n.id}
                type="button"
                onClick={() => setSelectedNodeId(n.id)}
                className={`px-2 py-0.5 rounded-md text-[10px] font-semibold cursor-pointer border transition-all ${
                  n.id === activeNode.id
                    ? 'border-white/70 bg-white/15 text-white'
                    : 'border-slate-700 bg-slate-900/70 text-slate-400 hover:text-slate-200'
                }`}
              >
                {n.label}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
