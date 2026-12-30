# MAGI-2: few-step distillation (DMD2)

Trains a LoRA that lets MAGI-2 generate in 6 to 8 steps. It learns from prompts alone; no videos are needed.
To teach it something from your own videos, see [MAGI2_LORA.md](MAGI2_LORA.md).

**Status: experimental.** The model matches the ComfyUI node's output, and the loop is tested on a tiny model. A full
training on the real weights has not been run in LatentFlow yet.

## What you need

| | |
|---|---|
| Model | an EntroPack folder of [MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI), such as `entropack_2.3b_sharded` (149 GB) or `entropack_1.7b_sharded` (114 GB), or the W4A8 version |
| Package | EntroPack, for EntroPack weights (see below), and an NVIDIA GPU |
| Prompts | a few hundred different ones, typed, in a file, or already encoded |

QTIP versions work too; the low end PC (ternary) version cannot be trained. The template points to the 1.7b version, the smallest
download; a version with more bits is closer to the original model and better for a final training. The LoRA works on every
version of MAGI-2 (not on MAGI-2 Preview).

## Install EntroPack

Open the template and press **Install EntroPack** in the message about the missing package, or use *Settings -> Model locations ->
Extra Packages*. It needs about 1 GB of disk and does not change PyTorch.

By hand, in the Python environment of LatentFlow (`backend/.venv`):

```
pip install "numpy>=1.23" "dahuffman>=0.4" "cupy-cuda12x<14"
pip install --no-deps entropack
```

With a CUDA 13 PyTorch, use `"cupy-cuda13x>=14"`. If the environment has no `pip`, write `uv pip install` instead.
`--no-deps` matters: without it, the installer may replace PyTorch.

## Start

1. Open the template **MAGI-2 Few-Step Distillation (DMD2)**.
2. **Generative Backbone**: set the folder of the model.
3. **Text Embeddings**: set the folder or `.tar` with the encoded prompts. To use plain text, replace it with
   **Prompt Set** -> **Text Encoder** -> *Text Cond*. `Save Encoded Prompts To` keeps the result for the next run.
4. **Noise Clips**: add the sizes you want to generate, each with its seconds, FPS and how often it is trained.
5. Start the training.

## Continue a LoRA

- **A finished LoRA:** in the same template, choose its file in *Continue From LoRA* on the **LoRA / Adapter** node and start.
  Leave the field empty to train a new LoRA. A different rank is converted, and the longer warm-up is set by itself.
- **A run that stopped:** start the same workflow again. With *Resume Latest* and *Save Optimizer State* on, the LoRA, the fake
  score, both optimizers and the average continue where they were.

To change a good LoRA without damaging it:

| Setting | Effect |
|---|---|
| Blocks That Learn, Modules That Learn | only these change; the rest stays in the saved file as it was |
| Hold on to the Start | pulls the LoRA back a little after every step; start with 0.01 |
| Warm-Up Rounds | lets the fake score learn the LoRA first; 20 when continuing |
| Learning rate | about half of a new training: 1.5e-5, with 1e-4 for the fake score |

Save often and compare the checkpoints in ComfyUI. Previews of MAGI-2 are not available in LatentFlow.

## How it works

The LoRA creates a clip from noise. Noise is added to that clip, and two models say how they would clean it: the frozen
MAGI-2, and a second LoRA (the *fake score*) that keeps learning what the first one makes. Their difference is the direction
in which the LoRA is updated.

## How our v3 LoRA was trained

The public [v3 LoRA](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras) (`magi2_dmd2_v3_4-6step_WIP_g0042`) was
trained with a separate script, before this workflow existed. It took 2.8 hours. These are its dataset and settings.

### Dataset: 500 prompts, no videos

Every prompt is encoded once with the MAGI-2 text encoder. The clips start from noise, and the full model is the teacher.

| Prompts | What they are |
|---:|---|
| 50 | written one by one: faces with speech, hands and tools, crowds, buildings, animals, nature |
| 310 | combined from 31 people with an action and its sound, 10 places and 8 camera styles |
| 140 | an earlier set of ours |

A prompt has three parts: the scene, the action with the camera, and the sound. Example:

> Extreme close-up on a watchmaker wooden bench under a magnifying lamp. Steady fingers use brass tweezers to lower a gleaming
> tiny gear onto a jeweled wristwatch bridge until it clicks into alignment. Audio: crisp metallic click, faint ticking mechanism.

Write yours the same way, one per line, in **Prompt Set**. Cover what you want to generate later: speech, hands, fast motion, text.

### Settings

| Field | v3 | v4 |
|---|---|---|
| Prompts | 500 | 650: 150 more with several shots and speech in Chinese, English and Portuguese |
| Rank / Alpha | 32 / 32 | 32 / 32 |
| Layers | attention, shared experts | also the modality experts |
| Clips | 448x256 and 640x352, 3.3 s, 12.5 fps | also 896x512 (2 s), 1280x720 (1 s), 448x256 (5 s) and some at 25 fps |
| Generation Steps | 4 (60%) and 6 (40%) | 4 (55%) and 6 (45%) |
| Learning Rate | 3e-5 | 1.5e-5 |
| Fake Score Learning Rate | 1.2e-4 | 1e-4 |
| Rounds per Training Step | 2 | 1 |
| Fake Score Updates per Clip | 2 | 4 |
| Warm-Up Rounds | 6 | 6 |
| Average (EMA) Decay | 0.92 | 0.95 |
| Sound Weight (low / high noise) | 1.4 / 1.0 | 0.8 / 0.6 |
| Noise range | 0.05 to 0.78 | 0.006 to 0.78, Even Noise Share 0.4 |
| LoRA updates | 42 | 120, the last 40 without layers 0, 1, 38 and 39 |

One clip per update, weight decay 1e-3. Both started from a new LoRA.

### What we learned

- v3 is still our best LoRA. Use it with 6 to 8 steps; 4 steps often leave ghosts. v4 came out darker.
- The LoRA parts in layers 0, 1, 38 and 39 cause coloured stains at 1280x720. This workflow leaves them out.
- The loss of the fake score jumps a lot and does not show quality. Every 5 to 10 updates, compare the same prompts and seeds:
  a face, fast motion, text on a sign, speech.
