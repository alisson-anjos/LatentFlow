# MiniMax-H3 Video: Patch Plan and Distill from Base

**Status: experimental.** The code is unit tested on CPU. It has not yet been validated by a real GPU training run, and
there is no ComfyUI loader for the result yet.

## Why

H3 generates the video in tokens of one latent step × 2 × 2 latent pixels: 32 × 32 px × 4 frames each. LTX-2.5 covers
32 × 32 px × 8 frames per token, so H3 needs about twice as many tokens for the same clip. Attention grows with the
square of the token count, and the activation memory grows with the token count. Together they set the largest and
longest video a GPU can generate.

A **Patch Plan** lets the model work on fewer, larger tokens:

| Patch | One token covers | Tokens | Attention cost |
|---|---|---|---|
| `1x2x2` (native) | 1 latent step, 2 × 2 latent pixels | 1× | 1× |
| `2x2x2` | 2 latent steps | ½ | about ¼ |
| `1x4x4` | 2 × 2 native patches in space | ¼ | about 1/16 |
| `2x4x4` | both | ⅛ | about 1/64 |

The plan can switch size with the noise level. A coarse size is used for the noisy steps, where the model settles layout
and motion. The fine size is used for the last steps, where detail appears. The fine size alone sets the largest video
that fits in memory, because the last steps always use it.

## How it works

- **Token grouping.** The VAE encodes 17-frame blocks of five latent steps. The first step of each block holds a single
  frame, so steps pair as (1, 2) and (3, 4) inside a block. A step without a partner keeps a one-step token. Spatial
  sizes of 4 × 4 need picture sides that are multiples of 64 px.
- **Positions.** A coarse token sits at the mean of the rotary positions it covers. H3's positions are continuous, so
  nothing else changes. Conditions (references, guides, keyframes) keep the native patch.
- **Projections.** Each coarse size gets its own input and output projection, initialised from the native ones
  (PPFlow). The input projection averages the native embeddings of the parts. The output projection copies the native
  prediction to every part. Before any training, a coarse token therefore behaves like the native model looking at a
  blurred input.
- **Size embedding.** An optional learned vector per size starts at zero.
- **Noise-difference skip.** Each coarse size adds a learnable per-channel Wiener skip on the intra-patch residual
  (`x - mean(x)`), initialized to `alpha ≈ 0.05` and saved under `diffusion_model.flex_patch.skip_alpha.*`. This removes
  independent Gaussian noise differences between paired sub-patches during denoising instead of leaving them in the VAE
  input. Older checkpoints without `skip_alpha` still load cleanly.
- **Training.** The projections train with the adapter (LoRA or another algorithm) on the transformer blocks. Each size
  only sees its own noise range.
- **Saving.** The projections are saved in the same `.safetensors` as the adapter, under
  `diffusion_model.flex_patch.*`. A JSON `config` entry records the plan. They resume with the adapter. A warm start
  from a plain LoRA keeps the native start. A checkpoint trained with another plan is refused.

**Distill from Base** trains the model to match the frozen base model's prediction on the same noisy input. The base
runs without the adapter and without the Patch Plan, in its native layout. The node shares the extra base forward with
Prior Preservation, so its loss is the MSE between the two predictions.

| Setting | Effect |
|---|---|
| Distill weight | Multiplier of the MSE to the base prediction. |
| Data loss weight | Multiplier of the usual loss against the dataset. At 0 the run learns only from the base model, so the clips and captions only need to look like what the model will generate. |

## Workflow

1. **Generative Backbone:** `MiniMax-H3-Video-Ref2VA` or `-FL2VA`. Connect **Patch Plan → Patch Plan** (the new optional
   input of the model).
2. **LoRA / Adapter:** connect it as usual. Rank 64 on the default targets is a reasonable start.
3. **Distill from Base:** connect the trainer's Telemetry Stream to it, as you would Prior Preservation. Use
   weight 1 and data weight 0 to 0.25.
4. **Dataset:** any H3 video dataset with captions. For distillation, the content matters more than the captions.
5. Use **Validation Sampler** with "compare with base model" to watch the result side by side.

Suggested order:

1. Fine `2x2x2` with no coarse size. This halves the tokens of every step.
2. Then add a coarse `2x4x4` above noise 0.7.

## Limitations

- MiniMax-H3 Video only. It does not combine with H3 Local Residual.
- Validated on CPU only. A real GPU training run and the quality cost are still open.
- No ComfyUI node loads the projections yet, so the result can be sampled inside LatentFlow only.
- The token count is fixed per noise level. Content-aware routing per region (DynaPatch) is a possible next step on the
  same grouping code.

## Research this follows

- PPFlow (arXiv 2506.23543): per-size projections initialised from the native ones, and each size trained on its own
  noise range.
- DDiT (arXiv 2602.16968): patch size scheduled per step, LoRA plus distillation from the base model.
- DynaPatch (CVPR 2026): per-region patch sizes `(1,2,2)`, `(2,2,2)` and `(1,4,4)`, and positions as the mean of
  the fine positions.
- FlexiDiT (CVPR 2025): coarse tokens at early steps.
