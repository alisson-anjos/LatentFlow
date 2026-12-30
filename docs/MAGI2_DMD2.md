# MAGI-2: few-step distillation (DMD2)

Trains a LoRA that lets MAGI-2 generate in 6 to 8 steps. It learns from prompts alone; no videos are needed.

**Status: experimental.** The model matches the ComfyUI node's output, and the loop is tested on a tiny model. A full
training on the real weights has not been run in LatentFlow yet.

## What you need

| | |
|---|---|
| Model | an EntroPack folder of [MAGI-2-ComfyUI](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI), such as `entropack_2.3b_sharded` (149 GB) or `entropack_1.7b_sharded` (114 GB), or the W4A8 version |
| Package | `entropack` and `cupy` for EntroPack weights, and an NVIDIA GPU |
| Prompts | a few hundred different ones, typed, in a file, or already encoded |

QTIP and Ternary weights cannot be used for training.

## Start

1. Open the template **MAGI-2 Few-Step Distillation (DMD2)**.
2. **Generative Backbone**: set the folder of the model.
3. **Text Embeddings**: set the folder or `.tar` with the encoded prompts. To use plain text, replace it with
   **Prompt Set** -> **Text Encoder** -> *Text Cond*. `Save Encoded Prompts To` keeps the result for the next run.
4. **Noise Clips**: list the sizes and lengths you want to generate.
5. Start the training.

## Continue a LoRA

- **A finished LoRA:** open **MAGI-2 Continue a Few-Step LoRA (DMD2)** and set its file in *Warm-Start LoRA*. A different
  rank is converted.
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
