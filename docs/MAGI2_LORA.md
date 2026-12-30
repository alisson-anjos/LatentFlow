# MAGI-2: training a LoRA

Teaches MAGI-2 a character, a style, a movement or a sound from your own videos.

**Status: experimental.** The encoders and the model give the same numbers as the ComfyUI node, and the workflow is tested on a tiny
model. A full training on the real weights has not been run in LatentFlow yet.

## Start

1. Open the template **MAGI-2 LoRA (Video and Sound)**.
2. **Dataset Loader**: set the folder of your videos, each with a `.txt` of the same name that describes it. Pictures work too: set
   *Modality* to `mixed`.
3. **Generative Backbone**: choose the version of the model in *MAGI-2 Version*.
4. Start the training. The LoRA is saved in `workspace/runs/magi2_lora`; load it with the *Load LoRA* node of
   [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI).

LatentFlow does not show previews of MAGI-2. Compare the saved checkpoints in ComfyUI.

## Which version

The LoRA works on every version, whichever it was trained on.

| Version | Download | Extra package |
|---|---:|---|
| `w4a8` (default) | 275 GB | |
| `entropack_3.4b` | 213 GB | EntroPack |
| `entropack_3b` | 190 GB | EntroPack |
| `entropack_2.3b` | 149 GB | EntroPack |
| `qtip_2bit` | 137 GB | |
| `entropack_2b` | 131 GB | EntroPack |
| `entropack_1.7b` | 114 GB | EntroPack |
| `qtip_15_mix` | 113 GB | |

More bits are closer to the original model. A version that is already in `workspace/models/MAGI-2` (the folder `qtip_2bit_sharded`, for
example) is used from there. For a file somewhere else, set *Model Source* to a local path. The low end PC (ternary) version cannot be
trained.

The EntroPack package installs from the message in the workflow, see [MAGI2_DMD2.md](MAGI2_DMD2.md#install-entropack).

The text encoder (18 GB), the video encoder (2.8 GB) and the sound encoder are downloaded too, if you do not have them.

## Your videos

| | |
|---|---|
| Frame rate | read at 12.5 fps. For 25 fps, add an **Bucket Planner** node with *Temporal / Frame Buckets* on and 25 in *FPS Buckets* |
| Length | *Video Frames* counts frames at that rate: 49 are 3.9 seconds at 12.5 fps. A shorter clip gives the frames it has |
| Sound | learned together with the picture when the clip has a sound track. A clip without one trains the picture alone |
| Size | 640x352 is a good start. Width and height are multiples of 16 |

## Settings worth knowing

| Setting | Template | |
|---|---|---|
| Rank | 16 | 32 for a style or several things at once |
| Target Blocks | 2-37 | training the first and last two layers leaves stains in the picture |
| Learning rate | 1e-4 | lower it if the LoRA changes things it should not |
| Flow Shift | 7 | the noise schedule of MAGI-2; the sound follows its own |
| RAM for Weights | 0 | EntroPack only: how much of the model stays in RAM. 0 chooses it |

The captions are encoded together, in one pass over the text encoder. With the Latent & Embed Cache node the encoded clips are kept,
also when you change to another version of the model.
