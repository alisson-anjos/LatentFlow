# MiniMax-H3 Video: Merged Middle and Spatial Plato's Key

**Status: experimental.** The code is unit tested on CPU with a small model. It has not been validated by a full
training run, and there is no ComfyUI loader for the trained key yet.

**Measured so far (native 2K, 100 clips, 16 of them never used for training):** the closed-form key restores about 9% of
the detail lost inside the cells on unseen clips, and 1,500 training steps on 84 clips did not improve it (8.5%). Widening
the key did not help either. We do not recommend spending a long training on the key alone.

## Why

Most of the time of a 2K generation goes to attention between native tokens (32 × 32 px). The middle blocks of H3 can
work on one token per 2 × 2 cell (`1x4x4`, 64 × 64 px), which is a quarter of the tokens. The layout and the motion
survive. What suffers is the detail inside a cell: small faces and distant figures.

This differs from a [Patch Plan](./H3_PATCH_PLAN.md), which changes the size of the tokens for the **whole** model.

## How it works

```
native tokens -> first blocks -> merge 2 x 2 -> middle blocks -> spread + Spatial Key -> last blocks -> prediction
                       |______________ own detail of each token _________^
```

- **Merged Middle.** Each cell enters the middle blocks as the mean of its four tokens, at the mean of their positions.
  On the way out, only the *change* of the cell is added to the four tokens, so they keep their own detail. Text,
  sound and references are not merged.
- **Spatial Key.** The middle blocks give one change per cell. The key predicts how that change differs between the
  four tokens, from the detail each token had before the merge and from the change of the neighbouring cells.
  - *Anchor:* a low-rank linear map, solved in closed form (ridge regression) from paired states of the frozen
    model. It stays fixed during training.
  - *Flow:* small blocks (depthwise convolutions over space and time, gated layer) that start at zero and learn what a
    linear map cannot.
  - Its output has zero mean over each cell. It can add detail but cannot move what the model decided for the cell.
- **Frozen model.** With *Train the LoRA Too* off, only the key learns. The LoRA of the graph stays at zero.

## Training

The teacher is the same frozen H3 on native tokens, on the same noisy clip:

| Loss | Where | What it needs |
|---|---|---|
| Inner match (Spatial Key) | Tokens where the merge ends | No gradients through H3, so it is the cheap one |
| Distill from Base | Final prediction | Gradients through the last blocks |
| Dataset loss | Final prediction | Off with `data_weight` 0 |

Inner match is the share of the lost detail that is still missing: 1.0 with no key, 0 if the key were perfect.

The clips should have the resolution you want to generate, with sharp small faces and distant people. With
`data_weight` 0 the captions only need to describe the clip in a coherent way, because the target comes from H3 itself.
Train on crops only when the full picture does not fit: the size of a face in *tokens* is what the key learns.

## Workflow

Template **52** (`h3_video_spatial_key`):

1. **Generative Backbone:** `MiniMax-H3-Video-Ref2VA`, without references. The width and height must be multiples of 64
   (for example 1920 × 1088).
2. **Spatial Plato's Key → Merged Middle → Generative Backbone.** Start with 4 native blocks at the start and 16 at the end.
3. **Distill from Base** on the metrics output, with `data_weight` 0.

Start with a short run. The log reports how much of the lost detail the linear key restores, also on inputs it was not
solved from; trust the second number, and add clips when the two are far apart. Then watch **Inner Match** fall.

## Files

The key is saved with the adapter under `diffusion_model.merged_middle.*`, with its settings in `config`. It resumes
with the run. A checkpoint with other native blocks or another key shape is refused.

## Limits

- MiniMax-H3 Video only. Other models refuse the Merged Middle node; the key itself (`models/common/spatial_key.py`)
  does not depend on H3.
- Does not combine with Patch Plan or H3 Local Residual, or with several training replicas.
- A LoRA scale does not act on the key: it is part of the merged model, not a style.
