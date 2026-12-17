# Model Architect — Modular From-Scratch Model Builder

LatentFlow **Model Architect** is a 100% pure-PyTorch visual architecture studio (zero `diffusers` or `peft`) for designing, cloning, mutating, compiling, training from scratch, sampling, and exporting custom neural networks directly in the node graph.

## Supported Modalities & Building Blocks

| Modality | Stem | Heads | Objectives | Use Cases |
|---|---|---|---|---|
| `image_dit` | `patch_embed_2d` (+ optional `guide_channels`) | `unpatchify_2d` | `flow_matching`, `v_prediction`, `epsilon` | Mini-FLUX, Mini-Z-Image, **Image Head-Swap / Edit** |
| `video_dit` | `patch_embed_3d` (+ optional `guide_channels`) | `unpatchify_3d` | `flow_matching`, `v_prediction`, `epsilon` | Mini-Wan / 3D Video DiT |
| `omni_av_dit` | Parallel `patch_embed_3d` (Video) + `Conv1d` (Audio) | Dual Video 3D + Audio 1D | Joint Video+Audio `flow_matching` | **MiniMax-H3-style Joint Video + Audio DiT** |
| `audio_dit` | `patch_embed_1d` | `unpatchify_1d` | `flow_matching`, `v_prediction`, `epsilon` | 1D Audio / Speech / Music DiT |
| `llm` | `token_embed` | `lm_head` | `next_token_ce` | Dense GQA LLM (Qwen3) or Hybrid Linear+Full MoE (Qwen4) |
| `unet` / `vae` | `conv_in_2d` | `conv_out_2d` | `epsilon` / `reconstruction_l1_mse` | Residual Conv2D / Latent Upscaler / Autoencoder |
| `world_model` | `sensor_embed` (named sensors) | `latent_predictor` | `jepa_sigreg` | **Agent world model (JEPA)**: perceive, predict, act, learn while acting |

### Modular Block Stacks (`arch_block_stack`)
Chain as many `Architecture Block Stack` nodes as you want (changing `hidden_size` automatically inserts a learned bridge):
- **Block Types:** `dit_block`, `mmdit_block` (Dual-Stream Joint Image+Text), `decoder_block`, `hybrid_block` (alternating O(N) Linear Attention + Full GQA every N layers), `unet_resblock`.
- **Attention:** `mha`, `gqa` (configurable `num_kv_heads`), `linear_attn`, `cross_attn`, `none`.
- **FFN:** `swiglu`, `geglu`, `mlp`, **`moe`** (real Sparse Top-K Mixture-of-Experts with `num_experts`, `top_k`, and optional `shared_expert`).
- **Norm & Modulation:** `rmsnorm` / `layernorm`, `qk_norm`, `adaln_zero` / `cross_attn` / `none`.

## Node Reference

1. **`Clone Existing Architecture` (`arch_clone`)** — Clone any of 11 built-in reference models (*FLUX.2/FLUX.1 MMDiT*, *Z-Image DiT*, *MiniMax-H3 Omni Video+Audio*, *MiniMax-H3 Video*, *Wan 2.2*, *Head-Swap Edit DiT*, *Mini Audio DiT*, *Qwen4 Hybrid MoE*, *Qwen3*, *SDXL UNet*, *Conv2D VAE*) **or** inspect any local `.safetensors` file header (zero VRAM) and scale down (`nano ~5M`, `micro ~25M`, `small ~100M`, `medium ~300M`, `full`). With **Clone Source = safetensors file**, the live Model Architect view (top bar badge, Live Blueprint, Compare, X-Ray) shows the architecture inferred from that file and a note with what the file really holds (tensor count and parameter count). A file saved by LatentFlow carries its blueprint and is shown exactly; any other file is inferred from tensor names and shapes, so its diagram is the closest editable layout (plain convolutional networks such as ConvNeXt become convolutional residual blocks sized to the file's parameter count). A missing or unreadable file is reported instead of a stand-in preset.

   **Exact checkpoint structure.** Above the diagram, the Model Architect lists what any `.safetensors` file really is, read from its header with no model code and zero VRAM (`architect/module_tree.py`): every module with its tensors (hover for shapes), parameter count and share of the model, and runs of identical numbered blocks folded as `×N` (for example FLUX.2 Klein's `double_blocks 0–7 ×8` and `single_blocks 0–23 ×24`). Layer kinds (linear, conv 1d/2d/3d, depthwise conv, embedding, layer / RMS / group / batch norm, global response norm) are read from parameter names and shapes. This works for any architecture; the editable diagram below is derived from it: each run of repeated blocks becomes a block stack with the width of its linear layers and the MLP ratio closest to its real parameter count. The **Browse .safetensors** reference in Compare returns the same structure.
2. **`Architecture Input Stem` (`arch_input_stem`)** — Start a brand-new architecture from scratch. Set `guide_channels > 0` (e.g. `16`) for Head Swap / Image Edit / Control models.
3. **`Architecture Block Stack` (`arch_block_stack`)** — Append or replace repeatable macro-block stages.
4. **`Architecture Output Head` (`arch_output_head`)** — Attach output projection and training loss objective.
5. **`Compile & Inspect Model` (`arch_compile`)** — Compiles to `CompiledArchitecture(nn.Module)`, calculates exact parameter counts & VRAM budget, and supports optional `warm_start_path` (copies any shape-matching tensors from an existing `.safetensors`).
6. **`Train Model From Scratch` (`arch_train_scratch`)** — Pure-PyTorch AdamW + Cosine LR + bf16 AMP + Gradient Checkpointing trainer. Accepts optional `DATASET`, real `LATENT` + `CONDITIONING` + `GUIDE_BATCH` from LatentFlow's VAE/Text Encoders, or runs on synthetic batches for instant architecture validation. Supports periodic live Euler sample previews (`sample_every`).
7. **`Sample From Scratch Model` (`arch_sample`)** — Runs pure-PyTorch Euler ODE sampling (or autoregressive decoding for LLMs) and renders preview PNGs (images, video frame strips, audio spectrograms, or Omni AV strips).
8. **`Export Standalone Model` (`arch_export`)** — Exports `model.safetensors`, `config.json`, and a self-contained `model.py` loader.

## World Models for Agents (JEPA)

The `world_model` modality builds an agent brain trained from zero on recorded episodes, in the style of
LeWorldModel (JEPA + SIGReg, arXiv 2603.19312):

- **Sensors** (`sensors`, e.g. `vision:1024, smell:2, touch:2`): every sensor is cut into `sensor_patch` tokens with
  its own embedding.
- **Encoder** (the first block stack): bidirectional blocks over the sensor tokens plus a CLS token, then a
  projector with BatchNorm to the latent `z` (`latent_dim`).
- **Predictor** (the next stacks): causal over the last `context_len` steps, from the latents and the previous
  actions; its output is the agent's *belief*.
- **Heads**: dynamics (the latents of the next 1..`pred_horizon` steps given the action: anticipation), a policy
  (`policy_head`) plus a gated reflex shortcut from the current latent (`reflex_path`), and extra taught heads
  (`extra_heads`, e.g. `danger:1`).
- **Plastic memory** (`plastic_memory`, `memory_units`): a sparse expansion with fast weights written while acting
  by a three-factor rule whose modulator ("dopamine") is learned (differentiable plasticity).
- **Losses**: latent prediction MSE, SIGReg (an Epps-Pulley normality test on random projections, which keeps the
  latent from collapsing), policy imitation and extra heads, each weighted in `Train Model From Scratch`.

Nodes: **Episode Dataset** loads `.safetensors` episodes (one or more folders, split by file); **World Model Probe**
measures what the model knows (linear probes from latent, belief and belief N steps ahead; surprise AUROC on events).

### Environments

An **Environment** node loads any batched simulator, game or robot rig as a plugin class
(`path/to/file.py:ClassName` or `module:ClassName`, options as JSON):

```python
class MyEnv:
    action_dim = 2                       # required
    dt = 0.1                             # optional: seconds per agent step (per-minute scores)
    def __init__(self, batch, seed, device, **options): ...
    def reset(self): ...
    def observe(self) -> dict[str, Tensor]: ...          # each (batch, ...); names match the model's sensors
    def step(self, action) -> dict[str, Tensor]: ...     # "reward", "done" recognised; anything else is recorded
    def expert(self) -> Tensor: ...                      # optional: what an expert would do now
    def summary(self) -> dict[str, float]: ...           # optional: the environment's own scores
```

- **Run in Environment** lets the model, the expert or a mix act: closed-loop scores, and optionally recordings
  in the Episode Dataset format (observations, `action`, `expert`, everything `step()` returns). Recording a mix with
  the expert's labels is DAgger: point Episode Dataset at the old and the new folders and train again.
- **Train Policy in Environment** is PPO on the frozen belief: the encoder and predictor stay fixed, the policy,
  reflex and a new value head learn from reward (with optional imitation of the expert). It evaluates the
  noise-free policy on other seeds every `eval_every` iterations and keeps the best checkpoint; the value head is
  saved as `value_head.safetensors` beside the standard model files. After every iteration the run is also saved to
  `checkpoints/last` (model, value head and `rl_state.pt`: exploration spread, optimizer, iteration, best score,
  charts), so stopping loses at most the iteration in progress. To continue, run the same graph with **Resume** =
  `last` (or `best`) and **Iterations** set to the new total.

**Built-in example.** `latentflow.environments.forage:ForageArena` (the Environment node's default) is a small
batched 2D world: each agent sees a fan of rays (`vision`: goal channel + obstacle channel, `2 x rays` values) and its
own motion (`body`: 2), acts with (speed, turn), and scores when it reaches the goal, which then moves. Options:
`rays` (32), `obstacles` (4), `fov_deg` (180), `view`, `goal_radius`, `speed`. Its expert steers to the goal around
the obstacles (~8.5 goals per minute; random actions ~0.1). The three agent templates run end to end on it:

1. `45_agent_environment_record_episodes` records expert episodes into `./workspace/datasets/forage_episodes`
   (switch the driver to `mix` and connect a trained model for a DAgger round).
2. `44_model_architect_agent_world_model` trains the world model on them, probes it and scores it in closed loop.
3. `46_agent_environment_ppo` improves the trained model with PPO in the environment and ends with an exam.

The recipe that worked best in our tests: imitation, then one or two DAgger rounds (retrain warm-started on all
folders), then PPO with a small imitation weight. Clip reward shaping to a small range per step, or the value
loss is dominated by noise.

## Live Visualizer & Side-by-Side Comparator

Whenever your canvas contains any `Model Architect` node, a live **`Architect Live · Visualize / Compare`** pill appears at the bottom of the Studio:
- **Live Blueprint:** Updates in real time as you edit parameters or wire blocks — showing exact parameter count, active MoE parameters, Train/Infer VRAM estimate, block diagram, and full tensor shape flow.
- **Side-by-Side Compare:** Compare your canvas architecture side-by-side against any reference model (FLUX.2, MiniMax-H3 Omni AV, Z-Image, Wan 2.2, Qwen4 MoE, etc.) at any scale.

## Ready-to-Run Templates

- `templates/36_model_architect_from_scratch.json` — Mini Image DiT from scratch
- `templates/37_model_architect_clone_mutate.json` — Clone & Train Existing Model (FLUX.2 micro)
- `templates/38_model_architect_mini_video_audio_omni.json` — **Mini Video + Audio Omni DiT (H3-Style)**
- `templates/39_model_architect_mini_audio_dit.json` — **Mini Audio 1D DiT**
- `templates/44_model_architect_agent_world_model.json` — **Agent World Model (JEPA)**: episodes → world model → probe → closed-loop exam
- `templates/45_agent_environment_record_episodes.json` — **Agent: Record Episodes** from an environment (expert or DAgger)
- `templates/46_agent_environment_ppo.json` — **Agent: PPO in an Environment** on a trained world model
