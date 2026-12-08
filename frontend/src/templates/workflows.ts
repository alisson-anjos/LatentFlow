import type { Edge, Node } from '@xyflow/react';

export interface WorkflowTemplate {
  id: string;
  name: string;
  modality: 'image' | 'video';
  description: string;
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

export const WORKFLOW_TEMPLATES: WorkflowTemplate[] = [
  {
    id: 'image-dit-lora',
    name: 'Flux.1-dev Image DiT LoRA',
    modality: 'image',
    description: 'Modular Image LoRA pipeline with Dual Text Encoder, 16ch VAE, DiT + LoRA, MSE loss, and AdamW8bit.',
    nodes: [
      {
        id: 'ds_1',
        type: 'dataset_loader',
        position: { x: 40, y: 180 },
        params: {
          source_type: 'local_folder',
          source_uri: './datasets/portraits_1024',
          modality: 'image',
          target_mapping: 'image',
          caption_mapping: 'caption.txt',
          guide_mapping: 'none',
          resolution: '1024x1024',
          num_frames: 1,
          batch_size: 2,
        },
      },
      {
        id: 'te_1',
        type: 'text_encoder',
        position: { x: 370, y: 40 },
        params: {
          encoder_arch: 'CLIP-L + T5-XXL',
          quantization: 'bf16',
          cache_embeddings: true,
          max_tokens: 256,
        },
      },
      {
        id: 'vae_1',
        type: 'vae_encoder',
        position: { x: 370, y: 310 },
        params: {
          vae_type: 'Flux 16ch VAE',
          tiling: true,
          cache_latents: true,
        },
      },
      {
        id: 'lora_1',
        type: 'lora_adapter',
        position: { x: 370, y: 550 },
        params: {
          adapter_type: 'LoRA',
          rank: 16,
          alpha: 16,
          target_modules: 'to_q,to_k,to_v,to_out.0',
        },
      },
      {
        id: 'dit_1',
        type: 'dit_model',
        position: { x: 700, y: 190 },
        params: {
          architecture: 'Flux.1-dev (DiT)',
          model_id: 'black-forest-labs/FLUX.1-dev',
          quantization: 'fp8_e4m3',
          gradient_checkpointing: true,
        },
      },
      {
        id: 'loss_1',
        type: 'custom_loss',
        position: { x: 1030, y: 110 },
        params: {
          objective: 'flow_matching',
          formula: 'mse(pred, target)',
          snr_gamma: 5.0,
        },
      },
      {
        id: 'sched_1',
        type: 'lr_scheduler',
        position: { x: 700, y: 530 },
        params: {
          schedule_type: 'cosine',
          warmup_steps: 15,
        },
      },
      {
        id: 'opt_1',
        type: 'optimizer',
        position: { x: 1030, y: 410 },
        params: {
          optimizer_type: 'AdamW8bit',
          learning_rate: 0.0001,
          weight_decay: 0.01,
          grad_clip: 1.0,
        },
      },
      {
        id: 'trainer_1',
        type: 'trainer_engine',
        position: { x: 1360, y: 230 },
        params: {
          max_steps: 80,
          precision: 'bf16',
          distributed_strategy: 'single_gpu',
          num_gpus: 1,
          grad_accum: 1,
          sample_every: 8,
        },
      },
      {
        id: 'metrics_1',
        type: 'metrics_monitor',
        position: { x: 1690, y: 230 },
        params: {
          track_psnr: true,
          track_grad_norm: true,
          log_backend: 'local_ui',
        },
      },
    ],
    edges: [
      { id: 'e_ds_te', source: 'ds_1', sourceHandle: 'text', target: 'te_1', targetHandle: 'text' },
      { id: 'e_ds_vae', source: 'ds_1', sourceHandle: 'media', target: 'vae_1', targetHandle: 'media' },
      { id: 'e_te_dit', source: 'te_1', sourceHandle: 'conditioning', target: 'dit_1', targetHandle: 'conditioning' },
      { id: 'e_vae_dit', source: 'vae_1', sourceHandle: 'latent', target: 'dit_1', targetHandle: 'latent' },
      { id: 'e_lora_dit', source: 'lora_1', sourceHandle: 'lora', target: 'dit_1', targetHandle: 'lora' },
      { id: 'e_dit_loss', source: 'dit_1', sourceHandle: 'prediction', target: 'loss_1', targetHandle: 'prediction' },
      { id: 'e_vae_loss', source: 'vae_1', sourceHandle: 'latent', target: 'loss_1', targetHandle: 'target_latent' },
      { id: 'e_dit_opt', source: 'dit_1', sourceHandle: 'model', target: 'opt_1', targetHandle: 'model' },
      { id: 'e_sched_opt', source: 'sched_1', sourceHandle: 'scheduler', target: 'opt_1', targetHandle: 'scheduler' },
      { id: 'e_loss_tr', source: 'loss_1', sourceHandle: 'loss', target: 'trainer_1', targetHandle: 'loss' },
      { id: 'e_opt_tr', source: 'opt_1', sourceHandle: 'optimizer', target: 'trainer_1', targetHandle: 'optimizer' },
      { id: 'e_tr_met', source: 'trainer_1', sourceHandle: 'metrics', target: 'metrics_1', targetHandle: 'metrics' },
    ],
  },
  {
    id: 'video-dit-lora',
    name: 'Wan2.1 Video DiT LoRA (Multi-GPU)',
    modality: 'video',
    description: 'Temporal Video DiT pipeline with 3D Causal VAE, UMT5-XXL, Guide Conditioning, Charbonnier + Flow Matching Loss, and FSDP2.',
    nodes: [
      {
        id: 'ds_v',
        type: 'dataset_loader',
        position: { x: 40, y: 180 },
        params: {
          source_type: 'huggingface',
          source_uri: 'hf://latentflow/cinematic-clips-480p',
          modality: 'video',
          target_mapping: 'mp4',
          caption_mapping: 'prompt',
          guide_mapping: 'depth',
          resolution: '832x480 (Video)',
          num_frames: 49,
          batch_size: 1,
        },
      },
      {
        id: 'te_v',
        type: 'text_encoder',
        position: { x: 370, y: 40 },
        params: {
          encoder_arch: 'UMT5-XXL (Wan)',
          quantization: 'fp8',
          cache_embeddings: true,
          max_tokens: 512,
        },
      },
      {
        id: 'vae_v',
        type: 'vae_encoder',
        position: { x: 370, y: 310 },
        params: {
          vae_type: 'Wan 3D Causal VAE',
          tiling: true,
          cache_latents: true,
        },
      },
      {
        id: 'lora_v',
        type: 'lora_adapter',
        position: { x: 370, y: 550 },
        params: {
          adapter_type: 'DoRA',
          rank: 32,
          alpha: 32,
          target_modules: 'to_q,to_k,to_v,to_out.0',
        },
      },
      {
        id: 'dit_v',
        type: 'dit_model',
        position: { x: 700, y: 190 },
        params: {
          architecture: 'Wan2.1-14B (Video DiT)',
          model_id: 'Wan-AI/Wan2.1-T2V-14B',
          quantization: 'fp8_e4m3',
          gradient_checkpointing: true,
        },
      },
      {
        id: 'loss_v',
        type: 'custom_loss',
        position: { x: 1030, y: 110 },
        params: {
          objective: 'flow_matching',
          formula: '0.7 * mse(pred, target) + 0.3 * charbonnier(pred, target)',
          snr_gamma: 5.0,
        },
      },
      {
        id: 'opt_v',
        type: 'optimizer',
        position: { x: 1030, y: 410 },
        params: {
          optimizer_type: 'Prodigy',
          learning_rate: 0.0002,
          weight_decay: 0.01,
          grad_clip: 1.0,
        },
      },
      {
        id: 'trainer_v',
        type: 'trainer_engine',
        position: { x: 1360, y: 230 },
        params: {
          max_steps: 100,
          precision: 'bf16',
          distributed_strategy: 'fsdp2',
          num_gpus: 2,
          grad_accum: 4,
          sample_every: 10,
        },
      },
      {
        id: 'metrics_v',
        type: 'metrics_monitor',
        position: { x: 1690, y: 230 },
        params: {
          track_psnr: true,
          track_grad_norm: true,
          log_backend: 'local_ui',
        },
      },
    ],
    edges: [
      { id: 'ev_1', source: 'ds_v', sourceHandle: 'text', target: 'te_v', targetHandle: 'text' },
      { id: 'ev_2', source: 'ds_v', sourceHandle: 'media', target: 'vae_v', targetHandle: 'media' },
      { id: 'ev_3', source: 'ds_v', sourceHandle: 'guide', target: 'vae_v', targetHandle: 'guide' },
      { id: 'ev_4', source: 'te_v', sourceHandle: 'conditioning', target: 'dit_v', targetHandle: 'conditioning' },
      { id: 'ev_5', source: 'vae_v', sourceHandle: 'latent', target: 'dit_v', targetHandle: 'latent' },
      { id: 'ev_6', source: 'lora_v', sourceHandle: 'lora', target: 'dit_v', targetHandle: 'lora' },
      { id: 'ev_7', source: 'dit_v', sourceHandle: 'prediction', target: 'loss_v', targetHandle: 'prediction' },
      { id: 'ev_8', source: 'vae_v', sourceHandle: 'latent', target: 'loss_v', targetHandle: 'target_latent' },
      { id: 'ev_9', source: 'dit_v', sourceHandle: 'model', target: 'opt_v', targetHandle: 'model' },
      { id: 'ev_10', source: 'loss_v', sourceHandle: 'loss', target: 'trainer_v', targetHandle: 'loss' },
      { id: 'ev_11', source: 'opt_v', sourceHandle: 'optimizer', target: 'trainer_v', targetHandle: 'optimizer' },
      { id: 'ev_12', source: 'trainer_v', sourceHandle: 'metrics', target: 'metrics_v', targetHandle: 'metrics' },
    ],
  },
  {
    id: 'architect_from_scratch',
    name: 'Model Architect: From-Scratch Modular DiT',
    description: 'Design a pure-PyTorch Image DiT from scratch (Stem → Block Stack → Output Head → Compile → Train From Scratch).',
    modality: 'image',
    nodes: [
      {
        id: 'arch_stem',
        type: 'arch_input_stem',
        position: { x: 40, y: 180 },
        params: {
          name: 'MiniScratchDiT',
          modality: 'image_dit',
          stem_type: 'patch_embed_2d',
          hidden_size: 384,
          in_channels: 16,
          patch_size: 2,
          cond_dim: 384,
          pos_encoding: 'rope_2d',
          sample_height: 32,
          sample_width: 32,
        },
      },
      {
        id: 'arch_blocks',
        type: 'arch_block_stack',
        position: { x: 370, y: 160 },
        params: {
          stack_mode: 'append',
          stack_name: 'dit_blocks',
          block_type: 'dit_block',
          num_layers: 8,
          hidden_size: 0,
          num_heads: 6,
          num_kv_heads: 6,
          attention_type: 'mha',
          ffn_type: 'swiglu',
          mlp_ratio: 4.0,
          norm_type: 'rmsnorm',
          qk_norm: true,
          modulation: 'adaln_zero',
        },
      },
      {
        id: 'arch_head',
        type: 'arch_output_head',
        position: { x: 700, y: 180 },
        params: {
          head_type: 'unpatchify_2d',
          out_channels: 16,
          patch_size: 2,
          objective: 'flow_matching',
        },
      },
      {
        id: 'arch_comp',
        type: 'arch_compile',
        position: { x: 1030, y: 180 },
        params: { warm_start_path: '' },
      },
      {
        id: 'arch_train',
        type: 'arch_train_scratch',
        position: { x: 1360, y: 180 },
        params: {
          steps: 50,
          batch_size: 2,
          lr: 0.0003,
          precision: 'bf16',
          grad_checkpointing: true,
          output_dir: './workspace/models/mini_scratch_dit',
        },
      },
    ],
    edges: [
      { id: 'ea_1', source: 'arch_stem', sourceHandle: 'arch', target: 'arch_blocks', targetHandle: 'arch' },
      { id: 'ea_2', source: 'arch_blocks', sourceHandle: 'arch', target: 'arch_head', targetHandle: 'arch' },
      { id: 'ea_3', source: 'arch_head', sourceHandle: 'arch', target: 'arch_comp', targetHandle: 'arch' },
      { id: 'ea_4', source: 'arch_comp', sourceHandle: 'model', target: 'arch_train', targetHandle: 'model' },
    ],
  },
  {
    id: 'architect_clone_mutate',
    name: 'Model Architect: Clone & Train Existing Model',
    description: 'Clone an existing modern architecture (FLUX.2, Z-Image, MiniMax-H3, Qwen4 MoE, or any .safetensors), scale to micro, compile & train from scratch.',
    modality: 'image',
    nodes: [
      {
        id: 'clone_1',
        type: 'arch_clone',
        position: { x: 60, y: 180 },
        params: {
          source_mode: 'built_in_preset',
          preset: 'FLUX.2 / FLUX.1 (MMDiT Dual + Single Stream)',
          scale: 'micro (~25M)',
          name: 'MiniFlux_FromScratch',
        },
      },
      {
        id: 'compile_1',
        type: 'arch_compile',
        position: { x: 420, y: 180 },
        params: { warm_start_path: '' },
      },
      {
        id: 'train_1',
        type: 'arch_train_scratch',
        position: { x: 780, y: 180 },
        params: {
          steps: 50,
          batch_size: 2,
          lr: 0.0003,
          precision: 'bf16',
          grad_checkpointing: true,
          output_dir: './workspace/models/mini_flux_scratch',
        },
      },
    ],
    edges: [
      { id: 'ec_1', source: 'clone_1', sourceHandle: 'arch', target: 'compile_1', targetHandle: 'arch' },
      { id: 'ec_2', source: 'compile_1', sourceHandle: 'model', target: 'train_1', targetHandle: 'model' },
    ],
  },
];

export type FlowNode = Node;
export type FlowEdge = Edge;
