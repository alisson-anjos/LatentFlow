# Preparing training data

> Back to [Documentation Index](./INDEX.md)

The Dataset Loader asks four things, in order, in its **Training data** panel: where the data is, what you train,
which folders play which part, and where the captions come from. Everything it sets is an ordinary setting of the
node, so "Show these as plain settings" shows the same values.

Built-in training workflows start with **Batch Size 1** and **Grad Accumulation 1**. Increase
these settings if you want a larger effective batch. Accumulation adds sequential passes before
an optimizer update, so it primarily changes the work per update rather than how many items need
to fit in memory at once.

When the Dataset Loader feeds Plato's Key, the panel shows calibration inputs. **Text only** uses
prompts from Hugging Face, a local prompt file, or a folder of `.txt` files. **Text + images**
appears for PK-LoRA Vision. Both vision encoders use the same images from the configured dataset
by default. A local **Vision Calibration Folder** is an optional override. At least four supported
images are required for the vision variant. Hugging Face images can be loose files, embedded in
Parquet, or stored in a single ZIP chosen by the split or uniquely identified in the repository.
An index with file names alone does not contain images.
To preview prompts, connect **Prompt / Text** to **Data Preview**. A Hugging Face loader in **Text**
mode reads prompts without downloading or decoding images.

The Dataset Loader card shows the current target and matching Inputs as live thumbnails in folder
order. Use its preview controls to show both, only the target, only the inputs, or neither. Video
inputs show a still frame and audio inputs show the file name.

In the telemetry chart, click a step to pin it and select **View references** beside a target file.
The dialog shows that target and the original reference files recorded for it, including when a
batch contains multiple targets. Runs recorded before step references were saved have no reference link.
Opening a target shows the training caption saved for the selected step when available. The file's
`.txt` caption is shown separately if it differs. A predicted x₀ preview in the sample timeline
uses the recorded training caption below the image.

The folder icon beside a local path opens the workspace file browser. Use it to pick model weights,
dataset folders or ZIP archives, caption metadata, and existing reference media for validation samples.
In **Model File**, use **Downloaded models** to select a cached Hugging Face `.safetensors` file
without copying it into the workspace. In multi-reference mode, selecting another reference folder
appends it to the configured order.

Connect any output to **Data Preview / Probe → Input A** and optionally another to **Input B**.
There is one cable per input port. Use **Merge Signals** to concatenate lists explicitly;
outputs can still fan out to multiple nodes.
Click a wire and use its **×** button to disconnect just that wire.
Use **Ctrl+Z** (or **Cmd+Z**) to undo canvas edits in the current workflow tab.
Use **Ctrl+Shift+Z**, **Cmd+Shift+Z**, or **Ctrl+Y** to redo. Text fields keep their own undo.
Select several nodes as in ComfyUI: **Ctrl+click** (Cmd on a Mac) adds or removes a node, **Ctrl+drag** on the
empty canvas draws a selection box. Shift works the same way.
The arrow controls page through each item, from decoded images and playable media to text, tensor
shapes, and structured values. A latent thumbnail is a view of one spatial plane of the tensor.
Connect a VAE Decoder for the RGB reconstruction of each latent. Connect **Guide / Edit Ref**
to page through the references in target order, with the reference folder and target filename
shown for each item.

For models that support reference conditioning, configure the training inputs and their order in
the Dataset Loader. Connect its guide output to the VAE Encoder's guide input. The backbone uses
the references provided for each target. MiniMax-H3 Video FL2VA can derive its anchors from the
target clip, while Ref2VA also offers a backbone setting to pass guides as latents only.
References added to a **Validation Sample** are used for that sample's generation.

The Backbone's **Guide / Ref Latent** port describes an input for already-encoded conditioning.
Native training obtains references from the dataset and encodes them internally. For native H3
training, use the Dataset Loader's guide connection to the VAE Encoder and leave the Backbone
port empty.

## What you train

| Task | Target folder | Extra folders | Models |
| :--- | :--- | :--- | :--- |
| T2I, text to image | pictures | none | FLUX.2 Klein, Qwen-Image 2.1, MOSS-Image, MiniMax-H3 Image |
| Edit / R2I, reference to image | pictures | one per input picture: Input 1, Input 2… | FLUX.2 Klein, Qwen-Image 2.1, MiniMax-H3 Image |
| T2V, text to video | clips (pictures may be mixed in) | none | LTX-2.5 |
| FL2V, first and last frame to video | clips | none: the frames come from each clip | MiniMax-H3 Video FL2VA |
| R2V, references to video | clips | pictures, clips or sounds | MiniMax-H3 Video Ref2VA |
| V2V, video to video | clips | a folder whose name starts with `guide`, laid on the timeline | MiniMax-H3 Video Ref2VA |
| A2V, audio to video | clips | a folder of sounds | MiniMax-H3 Video Ref2VA |

First frame only (I2V) is not available yet: FL2VA training always gives the first and last frames.

A video training also takes pictures, each as a one-frame clip: a target folder with both is a **mixed** dataset,
and the panel says how many of each it found.

## Folders are paired by file name

```
datasets/HeadSwap/
├── target/  001.png 002.png …   the pictures the model learns to produce
├── body/    001.png 002.png …   Input 1
└── face/    001.png 002.png …   Input 2
```

Choose **Fill from a folder** and pick `HeadSwap`: `target` (or the first subfolder) becomes the target and the
others become references in name order; reorder or remove them with the arrows and ×. A reference folder can also
hold one subfolder per reference (`refs/ref_1`, `refs/ref_2`): it then counts as several references.

References normally get the target's bucket and the same augmentation draw, so a flip or crop stays aligned with
the target. MiniMax-H3-Image is the exception, as the model was trained: each reference keeps its own aspect ratio,
its short edge is scaled into 1024–2048, and it is not augmented.

## Loss masks

A mask tells the training which part of each picture to learn: white is trained, black is ignored, grey is in
between. Use it to train a face, a character or a product without learning the background, the clothes or a
watermark. Two nodes work together:

1. **Dataset Loader → Loss Mask** says where the masks are:
   - `mask_folder`: one greyscale picture per target with the same name (`photo.png` → `masks/photo.png`, or
     `masks/photo_mask.png`). Empty **Mask Folder** means the `masks` subfolder of the dataset; it is never read as
     training pictures. **Fill from a folder** in the Training data panel recognises a `masks` subfolder by itself.
   - `alpha_channel`: the transparency of each picture, as the graph renders it (opaque = train).
2. **Masked Loss** (Training), wired between the Custom Loss and the Trainer Engine (or the Loss Mixer), turns it on.

```
datasets/Character/
├── 001.png 002.png …
└── masks/  001.png 002.png …
```

A mask follows every geometric step of its picture (crop, resize, flip, rotate, the augmentation draw and the bucket
fit) and none of the colour steps, so it always covers the same pixels. It is then reduced to the latent grid.
Pictures without a mask train on the whole picture, and the log says how many had one. One mask picture also
works for a video clip: it applies to every frame.

| Masked Loss setting | What it does |
| :--- | :--- |
| Weight Outside the Mask | 0 ignores the black part; 0.1 still learns a little of it |
| Whole Picture Probability | share of the steps trained without the mask, so the model still draws a coherent background |
| Feather Edge (px) | blurs the mask border so no seam is learned |
| Invert Mask | trains the black part instead |
| Normalize by Mask Area | a small mask trains as strongly as the whole picture |

The mask weighs the main loss only; auxiliary losses (perceptual, face) still look at the whole picture. Masked Loss
does not combine with native data parallel training yet.

## Getting the data onto the machine

- **Upload** (the Training data panel or the file manager): files or a .zip from your computer, unpacked into a folder.
  It stops if the page is closed.
- **From URL** (file manager): the server downloads a direct link or a Hugging Face repository (`hf:user/name`)
  into the open folder. It keeps going when the page reloads or closes, which suits large datasets on a cloud GPU.
- **Already somewhere on the machine:** type or paste the folder's path in the path field of the folder picker or
  the file manager (`/data/my_dataset`, `D:\datasets\set1`, `/mnt/d/datasets` on WSL), or start from the **Home**
  and **Computer** shortcuts (each drive on Windows, **Windows drives** on WSL). Folders outside the workspace are
  read-only: pick them as they are and training reads them in place, nothing is copied. Names of every file are
  listed, but only media and `.txt` / `.caption` captions can be opened. System folders, hidden folders and
  LatentFlow's own folder are refused, with the reason shown. Clicking a chosen folder opens the picker in it, and
  **Fill from a folder** opens where the target's folder is.

## How captions name the inputs

The panel calls every extra folder Input 1, Input 2… in order. Whether a caption can name them depends on the model,
and the panel shows the name beside each input:

| Model | In the caption |
| :--- | :--- |
| MiniMax-H3 Image | `Picture 1`, `Picture 2`… |
| MiniMax-H3 Video Ref2VA | per kind, in folder order: `<Picture N>`, `<Video N>`, `<Audio N>`; guide folders are not named |
| Qwen-Image 2.1 | `<image1>`, `<image2>`… |
| FLUX.2 Klein, MOSS-Image | not named: the model takes the inputs in order |

## Captions

- **From the .txt files**: `001.png` takes `001.txt`.
- **From the .txt files, and a default where a file has none.**
- **The same caption for every item**: the .txt files are ignored. Write the inputs the way the model names them (see
  above), for example `replace the head of the person with the head from Picture 2` for MiniMax-H3 Image.

A trigger word is added in front of every caption when set.

### Reuse when running up to a node

Standalone graph runs reuse completed VAE encodes, text encodes and VAE decodes in the same workflow tab when their inputs and settings match. Changing a source image, caption, connection or model setting refreshes the affected results. Sources are checked on each run, and previews and exports run again with the current results. The cache uses bounded server memory and clears when the server restarts. It does not affect training or its latent cache.


### Repeatable augmentation and bucket counts

In **Augment & Bucket**, set **Cached Image Variations** to a positive number to produce that
many repeatable image variants per input. The latent cache can reuse those variants when the
source, augmentation settings and encoders are unchanged. Increasing the count adds samples
to the training dataset and can increase cache size. Zero keeps the existing behavior of
drawing a new augmentation per image on each run. **Train / Validation Split** holds out
source files as a group, keeping all variants of an image on the same side.

Connect **Dataset Report** after **Bucket Planner** to see how many samples land in each
of the most populated spatial or temporal buckets.

### Multi-scale and multi-length buckets

**Bucket Planner → Target Area Resolutions** takes areas separated by commas or semicolons:
`512, 768, 1024` or `512x512; 1024x1024; 768` (`WxH` counts as its area, so `1344x768` is the area of
1015x1015; the aspect of each bucket still follows the picture). By default each sample goes to
one bucket, the largest area it fits. Turn on **Train at Every Resolution** to use every picture once
per area (three areas give three samples of each picture, like a resolution list in ai-toolkit);
with **Never Upscale Small Media** a picture only gets the areas it is large enough for.

For video, **Temporal / Frame Buckets** gives each clip the longest **Frame Count Bucket** that fits its
length at the nearest **FPS Bucket** (the trainer then snaps it to the model's frame grid). Turn on
**Train at Every Frame Count** to use each clip once per count it is long enough for, so short and
long clips are learnt from the same video. Both options multiply: 2 areas × 3 counts give 6 samples
per clip, and an epoch has that many more steps.

### Run inference with a trained LoRA

In a separate workflow, connect **Generative Backbone → Validation Sampler → Data Preview / Probe**
using **Model → Trainable Model** and **Validation Samples → Input A**. Select the same backbone
architecture and base model used for training. In the sampler, select the exported standard LoRA
in **Inference LoRA (.safetensors)** and adjust **Inference LoRA Strength**. An empty path or
zero strength uses the base model. The adapter rank and target layers come from the file.

Set a prompt, resolution and seed, then select **Run Up To Here** on the sampler or preview.
Use **View result** on the Data Preview node to open the result and browse all items.
With a Hugging Face backbone, the sampler loads the architecture's default VAE when
**VAE Weights** is empty. To override it, select a compatible VAE `.safetensors` in a
**Model File** node and connect **Model File → VAE Weights**. A local backbone
`.safetensors` requires this connection for standalone inference. The sampler uses the selected
VAE both to encode references and decode outputs.

The sampler generates its initial noise. **Noisy Latent** on the Backbone is for reading
**Model Pred** directly. For image editing, add ordered references to each sample, or connect a
compatible reference stream to the sampler's guide input. Per-sample references take precedence.
The standalone path supports standard LoRA and image references on backends with image-reference
sampling. Other adapter formats and video reference packing use separate implementations.

## Resume training and review samples

In **Trainer Engine**, **Resume Latest Checkpoint** is enabled by default. It looks for saved weights from prior runs in the same tab with the same base model source and output name. Specify a file or run folder in **Resume From Checkpoint** to override it. To start fresh, disable automatic resume and clear the explicit path. The next step is based on the saved checkpoint, which may be earlier than the last step recorded in Telemetry. **Max Steps** is the total, including previous steps.

Change **Rank** in the LoRA node before resuming to resize a LoRA, DoRA, LoHa, LoKr or GLoRA adapter. Increasing rank preserves the starting weight change, and decreasing it approximates the old factors with SVD. Resizing starts a new optimizer and reports a warning in the log. When the factors are compatible, the optimizer state is restored if its saved step matches. You must keep the adapter type, including its weight decomposition setting. For example, resuming a LoRA checkpoint with LoKr selected stops before caching. OFT and Full (diff) have no adjustable rank.

Open **Telemetry → Checkpoints** to download or delete individual files. Deletion requires confirmation and an idle engine with no queued runs. Deleting the latest weights means automatic resume can use an older remaining checkpoint. Deleting only the optimizer state leaves the weights available and causes the optimizer to start fresh.

## Chain trainings in the queue

Some recipes train one LoRA in several passes, for example a high noise pass, then a mid pass, then a low pass, each with its own dataset, timestep sampling or learning rate. LatentFlow can run them one after another unattended:

1. Make one tab per pass and give each **Trainer Engine** its own **Output Filename** (for example `char_high`, `char_mid`, `char_low`).
2. In the first pass, leave **Continue From LoRA** empty (or point it at an existing LoRA).
3. In every later pass, set the LoRA node's **Continue From LoRA** to `@latest:<Output Filename of the previous pass>`, for example `@latest:char_high` in the mid pass and `@latest:char_mid` in the low pass.
4. Add the tabs to the queue in order (**Queue** instead of **Start**).

`@latest:<name>` is looked up only when that training starts: it takes the final LoRA (or, failing that, the newest step checkpoint) of the most recently finished **completed** training whose Output Filename is `<name>`, from any tab. The log shows the file it picked (`[Warm start] @latest:char_high -> …`). If a pass fails or is stopped, the queued passes that warm-start from it, directly or through another skipped pass, are skipped with an error that names the pass they waited for, so no pass ever starts from an older LoRA with the same name. A name that no completed training has written stops the run before any model is loaded.

Warm start is not resume: the pass starts at step 0 with a fresh optimizer and learning rate schedule, so **Max Steps** and the learning rate are that pass's own. Use **Resume From Checkpoint** to continue one training instead.

If you prefer fixed paths, turn off **Separate Folder Per Run** in Trainer Engine: the files are written straight into the **Output Directory** as `<Output Filename>.safetensors` (and `_stepN` checkpoints) instead of a subfolder per run, so the next pass can name the file directly. A later run with the same Output Filename in that folder overwrites the files. **Resume Latest Checkpoint** works with both layouts.


In the Telemetry chart, select a step and click its sample thumbnail to open the target and all
references recorded for that step. Images are shown together, and video and audio have their own
players. If a batch recorded multiple targets, switch between them in the same modal. The modal
shows the target's loss on every recorded appearance, its minimum and maximum, and a dashed line
for the run mean. Hover to inspect, click to pin, or use the arrow buttons to move between
appearances. Values above the run's 90th percentile are marked when at least ten steps have been
recorded. A high loss is a signal to review the step. Targets in the same step share its batch loss.

### Skip a target during training

You can remove a sample from training while the run is in progress. Use it for broken or mislabeled
items, such as a wrong crop, a bad caption, a guide that does not match its target, or a target
whose loss stays far above the rest. Restart is not required.

1. In the Telemetry chart, select a step and click its sample thumbnail.
2. Inspect the target, its references and its loss history in the modal.
3. Click **Skip target in training**. The button changes to **Restore target**.

What happens:

- The whole training item is skipped: the target together with its references, caption and cached
  latents. A single reference cannot be skipped on its own; to drop one, remove it from the dataset
  and prepare the cache again.
- The change is applied before the next step is assembled. The sampling order is rebuilt without the
  target, and the engine console logs `[Dataset] Ignoring target from step N: <path>`.
- Steps that already used the target stay in the weights. Skipping prevents future steps only.
- Exclusions belong to the workflow tab, not to a single run. They also apply when you resume or start
  a new run in the same tab, until you restore them.
- Dataset files and the disk cache are not deleted. Restoring a target makes it eligible again from
  the next step.
- At least one target must remain. If every target is excluded, the run stops with an error asking
  you to restore one.

**Ignored targets** in the telemetry toolbar shows how many targets are skipped and opens a
searchable gallery. Each card shows the target and the references recorded for its step when they are
available, with **Restore target** for that item. The MCP tools `latentflow_list_sample_exclusions`
and `latentflow_set_sample_exclusion` do the same from an agent (see [MCP_SERVER.md](MCP_SERVER.md)).

Use **Export** for an HTML report, CSV or JSON. The assistant can also review targets that appear
repeatedly during loss spikes.

Use **Latent & Embed Cache** with **Reuse Disk Cache** enabled to reuse encodings across runs. Every
training template includes it, wired between the encoders and the DiT, with a cache folder under
`./workspace/cache/<template>`. Without this node nothing is written to disk, and every run encodes the
whole dataset again. The cache key covers each file (path, size, modification time), the bucket,
crop, augmentation draw, caption and guides, and the encoder settings, so changing any of these encodes
only the affected items. The console reports cache hits and misses after preparation.

The top of the workflow shows recent notices for checkpoint selection, rank changes, optimizer restoration, cache reuse, and run failures. Checkpoint and sample actions are also reported there. The engine console keeps the messages after the notices are dismissed.
