# Changelog

All notable changes to **LatentFlow** are documented in this file.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

---

## [1.0.59] - 2027-01-02

### Added
- **DMD2 Distillation, new fields:** `Noise Levels per Steps` (train 4 and 6 steps on the noise levels that the sampler uses, LogSNR included), `Phase That Learns` (teach only the HIGH or only the LOW half), `Critic Rounds After Resuming`, and `Finish Real Clips Ratio` (the student finishes partly noised real clips).
- **Editors instead of typed text:** noise levels, reward weights, seeds, strengths, frame counts, fps and languages are picked from lists, with PT/ES/ZH/RU translations.

### Fixed
- **MAGI-2 distillation ran out of memory:** one graph at a time, saved layer inputs in fixed 64 MB blocks, encoded prompts read from the disk when they are used, and no second copy of the experts in the system cache.
- **The video critic compared clips of different sizes:** it now only compares clips of one size and length.

---

## [1.0.58] - 2026-12-31

### Added
- **MAGI-2 F1 3-stage 4-step distillation (`gc558`-style):**
  - Stage 1 ODE / Reflow Warm-Start (`warmstart_steps`, `warmstart_lr`, exact 4-step ODE knot targets, multi-task I2V frame-0 pinning via `i2v_ratio`).
  - Stage 2 Phased-DMD2 (`phased`, `phase_split_t=0.88`) with dual student banks (`student_high` + `student_low`), separate critic LoRA, dual EMA banks, **AudioAnchor** (`audio_anchor_weight`), and VJP-decoupled **Video-Only Critic GAN** (`video_gan_weight`, `critic_gan_lr`, `real_latents_path`).
  - Stage 3 online **Flow-GRPO RL** polish (`grpo_steps`, `grpo_group_size`, `grpo_kl_weight`, `grpo_min_sde_next_t`, `grpo_lr`, `grpo_reward_weights`) against frozen Stage-2 reference banks.
  - Templates `60` (`60_magi2_f1_phased_dmd2_4step.json`, B200 183 GB) and `61` (`61_magi2_f1_phased_dmd2_96gb.json`, RTX PRO 6000 / H100 NVL 96 GB), plus `scripts/build_magi2_f1_dataset.py` and full PT/ES/ZH/RU translations.
- **Per-Expert EntroPack checkpoints & GPU VRAM slab cache (`vram_cache_gb`):** added `entropack_perexpert_3.4b`, `3b`, `2.2b`, and `1.8b` to `MAGI-2 Version`, and compressed `uint8` slab caching in GPU HBM.
- **MAGI-2 LoRA from your own videos, experimental:** template 54 trains on clips with their sound, clips without sound and pictures. See `docs/MAGI2_LORA.md`.
- **MAGI-2 Version** on the Generative Backbone chooses the weights by name: W4A8 (default), QTIP or EntroPack.
- QTIP 2-bit and 1.5-bit weights can be used for training.

---

## [1.0.57] - 2026-12-30

### Added
- **MAGI-2 few-step distillation (DMD2), experimental:** trains a LoRA from prompts alone. New nodes: Prompt Set, Text Embeddings (Files), Noise Clips and DMD2 Distillation. Template 59 trains a new LoRA, or continues the one chosen in 'Continue From LoRA'. It can train only some blocks and resumes an interrupted run exactly. See `docs/MAGI2_DMD2.md`.

- **Install EntroPack from the interface:** a workflow that needs it shows an install button; also in Settings.

- **Guide:** the prompts and settings of our public MAGI-2 v3 and v4 LoRAs, in `docs/MAGI2_DMD2.md`.

### Changed
- LoRA / Adapter: 'Warm-Start LoRA' is now called **Continue From LoRA** and sits at the top of the node.

### Fixed
- **MAGI-2 model:** the previous version was not the real architecture, so LoRAs trained with it would not have worked. It now gives the same output as the ComfyUI node.
- Removed the five MAGI-2 templates for training on videos: they could not work without a video and sound encoder.
- Noise Clips, Generation Steps, Blocks That Learn and Modules That Learn have fields and buttons instead of free text. Saved workflows keep working.
- MAGI-2 with EntroPack weights is no longer refused as an unknown quantization.


## [1.0.56] - 2026-12-28

### Added
- **QuIP# E8P 2-bit (`2.125 bpw`) + Real-Activation Hessian LDLQ Quantization:**
  - Native `ComfyQuipE8P` grid (`256×8` Lloyd-Max E8P lattice codebook, `ConvRot 256`, `FP8_E4M3` per-group-64 scales, exact block-8 Schur Hessian LDLQ) in `backend/latentflow/engine/model_tools/grids.py` and registered `"QuIP# E8P 2-bit"` in `GRID_FORMATS` (`quantize.py`, keeping 2D dense/attention/audio layers in `asym_w4a8_int8`).
  - Optional `--hessian-dir` flag in `scripts/quantize_hf_streaming.py` for O(1)-RAM shard-by-shard Hessian-calibrated Hugging Face conversion.
  - Real-activation Hessian & router-energy collector (`scripts/collect_magi2_hessians.py`), 4-way real-BF16 quantization pilot (`scripts/pilot_magi2_2bit_bf16.py`: `W4A8` vs `QuIP# E8P` vs `QTIP TCQ` bitshift trellis + bit-exact Triton fused unpack vs `Dynamic {1,2,4}-bit`), progressive `W2+2` bitplane repacker (`scripts/build_magi2_prog_w24.py`), and standalone E8P benchmark (`scripts/quip_e8p_quant.py`).
- **MAGI-2 (482B MoE Video+Audio, W4A8 ConvRot) Streaming LoRA & Reflow Distillation:**
  - Pure-PyTorch `W4A8ConvRotLinear` and cross-platform `PreadSafetensors` streaming reader in `backend/latentflow/models/common/w4a8.py` (reads single `.safetensors` files larger than host RAM and sharded layouts on Linux/Windows without `ENOMEM`).
  - Native MAGI-2 transformer & streaming weight loader (`backend/latentflow/models/magi2/`), LoRA training backend (`backend/latentflow/training/backends/magi2.py`), workflow templates **`templates/54_magi2_w4a8_video_lora.json`** and **`templates/55_magi2_w4a8_video_distill.json`**, and unit tests (`backend/tests/test_magi2_lora.py`).
  - Reflow 6-step distillation dataset & trainer scripts (`scripts/generate_magi2_reflow_pairs.py`, `scripts/decode_reflow_dataset_videos.py`, `scripts/train_magi2_reflow_lora.py`).
  - Streaming shard-by-shard Hugging Face quantization script (`scripts/quantize_hf_streaming.py`) for producing ComfyUI-compatible `asym_w4a8_int8` + ConvRot 256 checkpoints (`Alissonerdx/MAGI-2-ComfyUI`).
  - Registered `MAGI-2` across `arch_specs.py`, `plugin_registry.py`, `adapters.py`, `nodes/models.py`, `training/memory/plan.py`, and `core/model_file_map.py`.
  - Updated `README.md` and `docs/NATIVE_MODELS.md#magi-2`.

### Security
- **No default password in the pod tools**: `scripts/pod_e2e_verify.py` no longer falls back to a password that was written into the repository. It takes the pod's password from `LATENTFLOW_PASSWORD` (or `LATENTFLOW_AUTH_TOKEN`) and stops with an explanation when neither is set, which is the same one-time password the Studio prints at startup. `.env.example` now leaves `LATENTFLOW_PASSWORD` empty for the same reason (credit: `@aniketkarne`).

### Added
- **IA3 and BOFT adapters**: two more LyCORIS algorithms in the LoRA / Adapter node. IA3 multiplies the layer's input by a trained gain per channel, so it changes no weight at all. BOFT keeps the weight change orthogonal with a butterfly structure, which keeps the file small. Both save and load in the Studio's own layout for now (credit: `@aniketkarne`).
- **MAGI-2 EntroPack (`E8` + `tile-rANS`) LoRA & Distill training support**:
  - Cross-platform sharded and single-file `.safetensors` reader (`backend/latentflow/models/common/entropack.py`, POSIX `os.pread` / Windows `O_BINARY` + locked `lseek+read`), lazy `entropack` import, zero-sync CPU header cache, `EntroPackLinear` + `FrozenEntroPackMoEExpertFn` (compressed `uint8` autograd context), and `attach_entropack_streamer()` in `models/magi2/transformer.py`.
  - Auto-detection in `training/backends/magi2.py` (`quantization == "entropack"` or `is_entropack_path()`), regex-safe `target_modules` handling, and `quantized_format` LoRA metadata.
  - Three ready-to-use templates with explicit trainable `target_modules` (attention + `split`/`merge` + shared experts + dense layers; routed MoE experts stay frozen): **`56_magi2_entropack_video_lora.json`**, **`57_magi2_entropack_character_lora.json`**, and **`58_magi2_entropack_video_distill.json`**.
  - Verified with `backend/tests/test_entropack_training.py` (**3/3 pass** on RTX 5090, `torch 2.14.0+cu130` + `entropack 0.1.10`). Updated `docs/ENTROPACK_PLAN.md`, `docs/NATIVE_MODELS.md`, `docs/INDEX.md`, `ROADMAP.md`, and `README.md`.

## [1.0.55] - 2026-12-24

### Added
- **Drawing Pairs:** turns real clips into flat drawings and pairs each drawing as the guide of the real clip, to train sharpness and realism LoRAs. `Melted Share` gives part of the clips melted detail instead.
- **Crop:** the anchor `random` cuts a random place, the same for a clip and its guides.
- **MiniMax-H3 Video:** photos can be mixed into a dataset of clips, each as a video of one frame, with guide pictures cut the same way (Ref2VA).
- **MiniMax-H3 Video:** a LoRA can now target the AdaLN layers.
- Dataset Loader: when a node further on makes the guide or reference (Melted Detail Pairs, Pair Builder, Video References), the panel shows the real task (for example V2V) and which node makes it, and the live preview of the pair moves to that node. Other workflows are unchanged.
- Noise & Timestep Scheduler: **Start From Guide** (MiniMax-H3 Video, off by default) trains from the noised guide to the clean clip, without guide tokens.
- **Melted Detail Pairs (experimental):** copies real clips with their small detail out of place, as MiniMax-H3 draws it on merged `1x4x4` tokens, and pairs each copy as the guide of the sharp clip. Template 53 trains a repair LoRA on the pairs; see `docs/H3_DETAIL_REPAIR.md`.

### Fixed
- **Every data node shows its own output while training:** the Dataset Loader shows the whole pair, a Crop shows the crop, the Bucket Planner what is encoded, with the guide in step with its target. Before, the cards showed the final target beside the untouched guide file, as if only the target had been cropped; the training itself always cropped both. Image operations now show their picture on the canvas too.
- **Noise & Timestep Scheduler plot:** a Flow Shift above 1 moved the curve to the low-noise end; training always moved to the noisy end. The plot now matches what is trained. The preset `2K High-Res Shift=3` is gone: the right shift depends on the model, so set it in Flow Shift.

## [1.0.54] - 2026-12-23

### Added
- **Merged Middle and Spatial Plato's Key (experimental, MiniMax-H3 Video):** the middle blocks work on one token per 2 x 2 (`1x4x4`) while the first and last blocks keep native tokens. A small key, solved in closed form and then trained against the frozen model, restores the detail inside each cell. Template 52 and `docs/H3_SPATIAL_KEY.md`. Off unless the node is connected; other models refuse it. First measurements are modest: about 9% of the lost detail comes back on unseen clips.
- **Port tooltips:** hover or focus any input or output to read what flows through it, whether it is required and what to connect to it, in all five languages. Custom modules can set `PortSpec.description` and translate it in the `tooltips` section of their locales; without one, a general text about the port type is shown.

### Fixed
- Help texts for the `1x4x4` and conditioning choices of the Patch Plan node.

### Performance
- **MiniMax-H3 Video encoding:** the last clip of a video is encoded without the 12 repeated frames whose latents were thrown away. Same latents, about 24% less work for a 39-frame clip; existing caches stay valid.

## [1.0.53] - 2026-12-22

### Fixed
- Document `LATENTFLOW_ALLOW_CPU_WITH_GPU` in `.env.example` so CI passes and publishes the `v1.0.53` universal-hardware Docker image.

## [1.0.52] - 2026-12-22

### Added
- **Universal GPU/CUDA compatibility:** Switched Docker base to `ubuntu:24.04` (removing the `NVIDIA_REQUIRE_CUDA>=12.8` container constraint) with `scripts/docker-entrypoint.sh` and `scripts/ensure_gpu_runtime.py` for driver-aware PyTorch CUDA wheel self-healing (with persistent wheel cache) and immediate detection of unrecoverable host faults (`CUDA Error 802` / Fabric Manager down).
- **Hardware diagnostics & safe fallbacks:** Expanded `/api/hardware` with `driver_version`, `driver_cuda`, `torch_cuda`, `gpu_arch`, `bf16_supported`, `fp8_supported`, `mps_available`, `cuda_mismatch`, and `cuda_error`. Added automatic pre-Ampere `fp16` / `sdpa_math` fallbacks and refused silent CPU fallback in `TrainingRun` when an NVIDIA GPU is present.
- **MiniMax-H3 FlexPatch & zero-bias distillation:** Added the Patch Plan node (`2x2x2`, `1x4x4`, `2x4x4`) with learnable Wiener noise-difference skip (`skip_alpha`), Distill from Base node, frozen `token_refiner` LoRA exclusion for Patch Plan runs, zero-bias audio data-loss gating (`data_weight == 0`), and deterministic `mixed_t2v_fl2va_ref2va` conditioning (50/50 natural `<Picture 1>` + official `H3-Context-IR` prompts).
- **Video Validation & Sample Timeline:** Added `Video Frames` control and preset resolution parsing fix in Validation Sampler, inline video playback in Sample Timeline and Lightbox, same-sample ↑/↓ navigation, and Side-by-Side / Slider / Overlay / Diff comparators.
- **Language workflows & Model Architect:** Added reusable corpus splitting, BPE training and inspection, cached token windows, language benchmarks, metric comparison, pairwise rewards, and text PPO (Templates 49–51), plus cached language data and tokenizer export in Model Architect.

## [1.0.51] - 2026-12-21

- Install FFmpeg in CI, align local launchers and document optional dependencies.
- Add experimental KTO, GRPO, FP8 storage, KL and MoE objectives, ONNX control maps and LoRA checkpoint grids.
- Extend the assistant guides, MCP schema lookup and translated help.

## [1.0.50] - 2026-12-21

### Added
- Optional modal inspector, color inputs, localized parameter help and curriculum workflow 47.
- Scene splitting, motion filtering, audio processing, references, tracking, temporal augmentation and MP4 export.
- Validation and prior preservation nodes, plus experimental language workflows for formatting, packing, supervised LoRA, preference training, evaluation and GGUF conversion. Hardware and external converter coverage remains limited.

### Fixed
- Preserve clip timing and guide alignment, honor temporal crop settings and vary noise by frame.
- Keep GPU readings from moving header buttons. Display graph diagnostics once in the modal, keep tooltips visible and refresh node history after deletion.
- Correct template defaults and extend translations across the five interface languages.

## [1.0.49] - 2026-12-20

- **The loss chart catches up after the page was away:** when the telemetry connection drops (a tab left in the background, a pod proxy that closes idle connections) the steps sent meanwhile used to be missing, so the chart drew a straight line over the gap until F5. On reconnecting, and when the tab becomes visible again, the page now reloads the run's saved steps and merges them with the live ones. A heartbeat (ping/pong every 15 s) also detects a connection a proxy dropped without closing it and reconnects.
- **Checkpoints of runs saved outside the workspace** show in the Checkpoints panel.
- **Downloading a private Hugging Face repository** into the workspace uses the integration token (it failed with 401).

## [1.0.48] - 2026-12-20

- **Cables decide what a training uses (like ComfyUI):** a training runs only the nodes cabled to its Trainer Engine (feeders, monitors and samplers joined to it). An unconnected node is left out and gets a warning, so a stray Dataset Loader is never picked up just because of its type. A data input left open on a node that feeds the trainer (Target Media, Guide Media, captions) is now a validation error instead of a hint: the trainer used to find the Dataset Loader by type, so an unwired loader trained anyway while the canvas showed it disconnected. **Workflows saved with an unwired Dataset Loader must have it wired** (Target Media → VAE Encoder, Guide → VAE Encoder Guide, Caption → Text Encoder, as in the templates). The trainer's own Loss and Optimizer inputs keep their defaults.
- **Unique node ids:** validation refuses two nodes with the same id, new nodes always get an id no node in the workflow uses (two nodes added in the same millisecond could collide), and importing a workflow renames repeated ids (the copies start without cables, and the log says which).
- The Grounded Segmentation template wires the segmenter's new Trainable Model output into the Optimizer, and the SuperSAM v12 template uses the same edge keys as the others.
- **Portable Latent & Embed Cache:** cache keys no longer contain absolute paths or file dates. Files (dataset clips, references, local model / text encoder / VAE files) count by their content: size plus a fingerprint of three 64 KiB samples. A cache folder copied to another machine or a pod, with the same dataset and model files, is reused there. Entries written with the older path-based keys are found and renamed to the new key the first time they are read, so existing caches keep working. Editing `local_files.json` no longer invalidates every cache.
- **Fix:** memory settings (Offloaded Blocks, Training Offloading, offload of the encoders, gradient checkpointing) are no longer part of the cache key. Changing the block swap after an out-of-memory error used to throw the whole cache away.
- **Dataset Loader: Optional References** (multi control folders): items may lack a file in the reference folders after the first, so clips with one and two people (`ref_1` / `ref_1` + `ref_2`) share one dataset. The first folder and `guide*` folders stay required.

## [1.0.47] - 2026-12-19

- **Canvas:** plugging a cable into an input that already has one replaces the old cable (it used to be refused), and dropping a cable on a node body fills the first free input or else replaces the first compatible one. Every plugged input shows a small × that disconnects only that input (undo brings it back).
- **MiniMax-H3 Video flow shift warning:** validation warns when an H3 Video training samples its timesteps with a Noise Scheduler flow shift below 4, or without a Noise Scheduler. The model samples with a flow shift of 12, so a LoRA trained at 1 rarely sees the high-noise steps where motion is decided and needs a high strength to show. The sound noise level already follows the video level (shift 3), so only the video shift needs setting. The assistant is told to keep 12 for H3 Video.

## [1.0.46] - 2026-12-18

- **Dataset Encoding: first use** (Trainer Engine option, default unchanged): training starts at once and each item is encoded the first time a step draws it, then reused; with a Latent & Embed Cache node it is also saved to disk for later runs. The encoders stay on the GPU until every item is encoded. Falls back to encoding first with data parallel or Cache-Only Mode.
- **Fix:** disconnected or bypassed nodes (such as an unwired Latent & Embed Cache) no longer light up during a run.
- Video writing uses `stream.codec_context` for width, height and pixel format: PyAV 19 deprecated those attributes on the stream (found by the new CI).
- **Pinned dependencies and CI tests:** the Docker image and the install scripts install exact, tested versions from `backend/requirements.lock` and `backend/requirements-gpu.lock` (regenerated by `scripts/lock_deps.sh`), so a new release of a package (like tokenizers 1.0) can no longer break a fresh install. A new Tests workflow runs the backend tests with those versions on every push, every day and before each image build, plus a canary with the newest allowed versions; `tests/test_dependency_api.py` exercises every third-party package through the Studio's own code. A weekly workflow upgrades the locks and opens a pull request when the tests pass.

## [1.0.45] - 2026-12-18

- **Fix:** new installs and Docker images failed before encoding with "'tokenizers.Tokenizer' object has no attribute 'no_padding'": tokenizers 1.0 (just released) removed `encode`, `no_padding` and `no_truncation`, which every native text encoder uses. The dependency is pinned below 1 (`tokenizers>=0.20,<1`).

- **Templates use logit-normal timesteps** (μ 0, σ 1, t from 0 to 1): the H3 Video Ref2VA and FL2VA templates sampled them uniformly, and six character / style templates used Clean-End Likeness or Low-Noise focus. Each template keeps its own flow shift; names and descriptions are updated in every language. Templates without a Noise Scheduler already trained with logit-normal (the trainer's default).

- **Fix:** training MiniMax-H3 (Image or Video) with block swap failed at the first step with "indices should be either on cpu or on the same device as the indexed tensor": tensors held by the model itself, outside every block (H3's time curve `adaln_t_table`), stayed on the CPU. They now follow the model to the GPU, for every architecture.

- **`.env.example`** lists every `LATENTFLOW_*` setting the Studio reads (database and models folders, local files map, model locations and their lock, read-only computer browsing, CORS origins, custom modules, the MCP server URL), commented out with their defaults.

- **Releases**: every version tag now gets its GitHub Release automatically, with that version's section of this file as the notes (`.github/workflows/release.yml`, `scripts/release_notes.py`).

## [1.0.44] - 2026-12-18

- **Free VRAM**: the hardware monitor (GPU chip at the top) shows how much GPU memory the Studio itself holds and has a **Free VRAM** button. Starting a training or queueing one while no run is active and the Studio still holds over 1 GB asks first: **Free and start**, **Start anyway** or **Cancel**. Freeing never restarts anything (safe on pods): it drops what is kept between runs, collects garbage and returns PyTorch's cached memory. When memory stays held, the dialog names what holds it (model class and its owner), so a leak can be reported. `POST /api/system/free-vram` (refused while a run is active); `/api/system/live` adds `studio_allocated_mb`, `studio_reserved_mb` and `studio_busy`.
- **Measuring the dataset** counts each target once per pass ("picture sizes" 1..N, then "frame counts" 1..N); before, the two passes were added up and 100 samples showed as 200.
- **Fix:** the task picked in the Dataset Loader (*What are you training?*) is saved (`dataset_task`) and kept while the folders still fit it. R2V, V2V and A2V write the same settings, so a V2V choice with a reference folder beside the guide folder used to flip back to R2V. Workflows without a saved task read it back from the folders, as before.

## [1.0.43] - 2026-12-18

- **Fix:** a local `.safetensors` file set in **HF Repo / Local Path** of the LLM / VLM / Text Encoder node is now what training, the node itself and the Validation Sampler load for MiniMax-H3 (Image and Video), int8 or NVFP4 (ComfyUI files); before, the 27 GB default encoder was downloaded anyway.

## [1.0.42] - 2026-12-18

- **More work off the Studio's event loop**: node validation (it walks the dataset folder and may query the GPU), dataset and workspace uploads (copying and unzipping big archives), the training's first target preview (decoding a 4K clip), the per-step file work of dataset-forging runs, the Latent Cache reads and writes, and the size count after a Hugging Face download now run in threads, so none of them freezes the page.
- **Live progress for long data steps**: the Dataset Loader, Bucket Planner, Dataset Filter and Video Frame Extractor move their node card (`x/N`) while they work in the background, and the start of a training shows **Measuring the dataset x/N** in the phase bar and the console while it opens every clip, instead of a silent wait.
- **Fix:** clicking a model file (`.safetensors`, `.gguf`, `.ckpt`, ...) in a folder opened outside the workspace showed "Model file not found in the workspace"; it is inspected like in a model location (headers only, read-only).
- **Fix:** a relative path that climbs out of the workspace (`../../etc`) is refused again by the file browser; since 1.0.40 it could reach the read-only browsing of the rest of the machine (system and hidden folders stayed refused).

## [1.0.41] - 2026-12-18

- **Fix: the Studio no longer freezes while a big dataset is read.** Starting a training listed the dataset folder, read captions, paired references and masks, and measured every clip on the server's event loop, so the page stopped answering (and a reload spun) until it was done; this now runs in background threads. Clips are also measured about 10x faster: frames are counted from the clip's packets instead of decoding it (a 4K clip took about a second), and each file is measured once per change instead of at every step that asks.

- **Big folders open at once**: the file manager and the folder picker load folders in pages of 500 as the list scrolls (a folder of 40 000 files opens in about 0.2 s instead of about 19 s), and search and sort run on the server over the whole folder. Before, only the first 200 folders and 300 files of a folder could be seen, and the Training data panel counted at most 300 files and filled at most 200 reference folders; counts now cover the whole folder. List thumbnails are small WebPs instead of the full pictures. `/api/fs/browse` takes `offset`, `limit`, `q`, `sort`, `order` and `only`, and every answer carries `total_dirs`, `total_files` and `counts`; without `limit` it answers as before.

## [1.0.40] - 2026-12-18

- **Fix (#7): Clone Existing Architecture from a `.safetensors` file** now drives the live Model Architect view (top bar badge, Live Blueprint, Compare, X-Ray), which used to show the default FLUX preset. The view notes what the file really holds (tensors, parameters) and whether the diagram is exact (LatentFlow export) or inferred; a missing file is reported instead of a stand-in preset. Plain convolutional networks (ResNet / ConvNeXt style, no attention) are inferred as convolutional residual blocks sized to the file's parameter count instead of a DiT. Translated in en / pt / es / ru / zh.
- **Exact checkpoint structure for any architecture**: the Model Architect lists the real module tree of any `.safetensors` file (every module, tensor shapes, parameter counts and shares, layer kinds, `×N` for repeated blocks), read from the header with no model code. Inferred diagrams now get one block stack per run of repeated blocks (FLUX.2 Klein: 8 MMDiT + 24 single blocks instead of 24 blocks), sized to the real parameter count.
- **Datasets in any folder** ([guide](docs/DATASETS.md#getting-the-data-onto-the-machine)): the folder picker and the file manager open any folder of the machine, read-only, through a new path field (type or paste a path) and **Home** / **Computer** shortcuts (drives on Windows, **Windows drives** on WSL). The folder is used where it is, nothing is copied. System folders, hidden folders and LatentFlow's own folder are refused with the reason shown; outside the workspace only media and `.txt` / `.caption` captions can be opened. `LATENTFLOW_BROWSE_COMPUTER=false` turns it off (off by default with `LATENTFLOW_MODEL_LOCATIONS_LOCKED=true`). Clicking a chosen folder opens the picker in it, and **Fill from a folder** opens at the target's parent folder. Translated in en / pt / es / ru / zh.
- **Multi-scale and multi-length buckets** ([guide](docs/DATASETS.md#multi-scale-and-multi-length-buckets)): Bucket Planner **Train at Every Resolution** uses every picture once per Target Area Resolution, and **Train at Every Frame Count** uses every clip once per Frame Count Bucket it is long enough for; both off by default (one bucket per sample, as before). Target Area Resolutions also accepts `WxH` sizes and `;` (`512x512; 1024x1024; 768`), which used to stop the planner, and a word in the list is reported instead of crashing.

## [1.0.39] - 2026-12-17

- **Chain trainings in the queue** ([guide](docs/DATASETS.md#chain-trainings-in-the-queue)): the LoRA node's **Warm-Start LoRA** accepts `@latest:<Output Filename>`, resolved when the training starts to the final LoRA of the newest completed training with that name, so queued passes (high → mid → low, each with its own dataset) chain overnight. When a queued training fails or is stopped, the queued trainings that warm-start from it are skipped instead of starting from an older LoRA.
- Trainer Engine **Separate Folder Per Run** (on by default): turn it off to write `<Output Filename>.safetensors` straight into the Output Directory, without the run id subfolder. Resume Latest Checkpoint finds checkpoints in both layouts.
- Assistant: new `enqueue_run`, `list_queue` and `wait_for_run` tools (wait until a run finishes, up to 15 minutes per call, then read the result and start or queue the next one) and a recipe for multi-pass trainings.

## [1.0.38] - 2026-12-17

- **Train Policy in Environment** can stop and resume: after every iteration the run is saved to `checkpoints/last` with the value head and `rl_state.pt` (exploration spread, optimizer state, iteration, best score, charts). The new **Resume** setting (`no` / `last` / `best`) continues a stopped run from the output folder; Iterations is the total to reach.

## [1.0.37] - 2026-12-17

- **Agent world models (JEPA) from generic nodes** (templates `44_model_architect_agent_world_model.json`, `45_agent_environment_record_episodes.json`, `46_agent_environment_ppo.json`; guide in [Model Architect](docs/MODEL_ARCHITECT.md#world-models-for-agents-jepa)):
  - `arch_input_stem`: new `modality = world_model` with named sensors (`sensors`, `sensor_patch`), `action_dim`, `context_len`, `latent_dim`, an optional plastic memory (`plastic_memory`, `memory_units`, learned dopamine) and a reflex path. `arch_output_head`: `latent_predictor` head with the `jepa_sigreg` objective (LeWorldModel-style SIGReg), a policy head and extra taught heads.
  - New `episode_dataset` node: recorded agent episodes (`time_batch` layout), several folders at once, imitation target, extra targets and probe keys.
  - New `world_model_probe` node: what the latent and the belief know now and some steps ahead (ridge R²), and surprise AUROC on events.
  - New `environment` node and `PortType.ENVIRONMENT`: any batched simulator, game or robot rig as a plugin class (`file.py:Class` or `module:Class`; reset / observe / step, optional expert and summary). Built-in example `latentflow.environments.forage:ForageArena`.
  - New `environment_rollout` node ("Run in Environment"): closed-loop scores, episode recording, and DAgger mixes (the model drives a share of the agents while the expert labels every step).
  - New `train_policy_in_environment` node: PPO on a frozen world model (GAE, value head on the belief, learned Gaussian exploration, optional imitation of the expert), periodic evaluation with the best checkpoint kept, `step_metrics`, `sample_preview` and `node_pulse` telemetry.
  - Node art, animations and pt / es / ru / zh translations for every new node, setting and template.

## [1.0.36] - 2026-12-14

- **Model Atlas** adds interactive 3D module inspection, sampled tensor dependencies and live block gradients for native training. See [Model Atlas](docs/MODEL_ATLAS.md) for capture intervals, resource comparisons and tracing limits.
- **ComfyUI checkpoints** gain native VAE key conversion for Qwen Image 2.1, shared local VAE path resolution and loader fixes for Z-Image, Ideogram, MiniMax H3 and LTX2.

## [1.0.35] - 2026-12-09

- **VLM-Grounded Referring Segmentation from generic nodes** (template `43_vlm_grounded_referring_segmentation.json`, guide `docs/GROUNDED_SEGMENTATION.md`):
  - `text_encoder`: new `readout_mode = grounding_heads` (`vlm/molmo3_grounding.py`). It reads Molmo-3's native pointing and mask-query heads in one forward pass with no text generation. Options are `grounding_single_forward` and `grounding_max_crops`. Reference pictures are supported, and only the target image can be pointed at.
  - `tensor_adapter`: new `adapter_kind = grounding_prompt_tokens` (`models/common/grounding_prompt_adapter.py`). It turns instance states, the native soft mask and presence into segmenter prompt tokens, plus a zero-initialised dense prior. Options are `prompt_tokens`, `adapter_hidden` and `init_from`.
  - New `segmentation_model` node (frozen SAM 3.1 / SAM 3 detector driven by prompt tokens, `models/segmentation/`) and new `segmentation_loss` node (one-to-one matched focal + dice, query-score focal, presence BCE, absent-referent negatives).
  - `dataset_loader`: new `data_format` setting (`media_captions` default, `referring_annotations`). RefCOCO-family parquet tables come from a local folder (`referring_sets`) or comma-separated Hugging Face repos, of which only the parquet tables are downloaded. The pictures (`referring_images`) are a folder or zip, read in place.
  - Trainer Engine path `engine/grounded_segmentation_workflow.py` / `training/segmentation/`. Only the adapter trains; validation reports cIoU, mIoU, prec@0.5 and no-target accuracy next to the VLM's native masks, and the best checkpoint is kept. It emits the standard `step_metrics`, and `node_pulse` through `StageReporter` for every real stage. Measured per-node times appear on the cards. The training gate, preflight and validator accept the graph.
  - `training/stages.py`: new `adapt` and `validate` stages; segmentation nodes are added to the existing stages.
  - Frontend: artwork and live canvas animations for `segmentation_model` and `segmentation_loss`. The Dataset Loader wizard keeps "This machine / Hugging Face" as the source and shows an "Annotation tables" step for the referring format. Translations are added in pt/es/ru/zh.
  - `AGENTS.md`: every new node needs its own artwork and live animation. Training paths must pulse nodes through `StageReporter`. Telemetry `loss_breakdown` terms use the `{label, color, raw, weight, weighted}` shape, and validation events keep the standard numeric fields.

## [1.0.34] - 2026-12-09

- **Ideogram 4.6 dev Default Ostris Training Adapter (`ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors`)**:
  - Wired `default_assistant = "ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors"` on `Ideogram4_6Backend` (frozen forward-hook `Assistant` across all 204 linear layers of the 34 blocks: `adaln_modulation`, `attention.qkv/o`, `feed_forward.w1/w2/w3`; disabled during sampling and LoRA export; override with `none` to disable).
  - Pre-configured `distillation_adapter_path` and `distillation_adapter_weight: 1.0` in both `templates/41_ideogram4_6_edit_lora.json` and `templates/42_ideogram4_6_t2i_lora.json`, updated docs/node help, and added `test_ideogram4_6_ostris_training_adapter_hooks`.

## [1.0.33] - 2026-12-09

- **Ideogram 4.6 dev (9.3B) Native Pure-PyTorch Edit & T2I Training Support** (zero `diffusers`/`peft`):
  - Added `Ideogram4_6Config` and `Ideogram4_6Transformer2DModel` in `backend/latentflow/models/ideogram4/transformer.py` with `512ch` `4×4×32` reference-image latent projection (`ref_latent_proj`), `reference_latent_indicator`, `INPUT_IMAGE_LATENT_INDICATOR = 5`, INT8 ConvRot `compute_dtype` safety, `BlockSwapper`, and gradient checkpointing.
  - Added `repack_reference_latent`, `reference_position_ids`, `predict_velocity_4_6`, `get_ideogram4_6_sigmas` (`logsnr ∈ [-15, 18]`, `mean=1.0, std=1.0, alpha=0.5`), and `sample_4_6` in `backend/latentflow/models/ideogram4/sampling.py`.
  - Added `Ideogram4_6Files` dual weight loader in `backend/latentflow/models/ideogram4/weights.py` supporting both `ideogram-ai/Ideogram-4.6-dev-Comfy` (single-file `BF16` & `INT8 ConvRot`) and `ideogram-ai/Ideogram-4.6-dev` (sharded Diffusers layout or local folder/file).
  - Added `Ideogram4_6Backend` (`"Ideogram-4.6"`) with multi-reference image editing (`supports_edit_training=True`) and T2I LoRA support, registered across `arch_specs.py`, `plugin_registry.py`, `adapters.py`, `model_file_map.py`, and `nodes/models.py`.
  - Added two Studio templates: `templates/41_ideogram4_6_edit_lora.json` (primary Image Edit & Multi-Ref LoRA following `train_lora.sh`) and `templates/42_ideogram4_6_t2i_lora.json` (Text-to-Image LoRA).
- **Docs & Full 4-Language i18n Sync (`PT / ES / ZH / RU`)**:
  - Updated `README.md`, `docs/NATIVE_MODELS.md`, `docs/NODES.md`, and `docs/MCP_SERVER.md` for Ideogram 4.6 dev.
  - Added missing `PT / ES / ZH / RU` translations for `openworld_grounding_dataset` and recent templates (`platos_key_spanflow_v2`, `z_image_turbo_lora`, `ideogram4_lora`, `supersam_v12_openworld_spatial_grounding`, `ideogram4_6_edit_lora`, `ideogram4_6_t2i_lora`).

## [1.0.32] - 2026-12-09

- **Modular SuperSAM v12 Open-World `28×28` SAM-Guided Nodes, Template & MCP Tool**:
  - Added modular `backend/latentflow/training/platos_spatial_v12.py` with `UnifiedMolmo3BridgeV12` (decoupled Ref-Only vs Open-World Text-Only heads + zero-initialized SAM-guided `28×28` residual refiner + causal dual-readout `add_generation_prompt=True`), `load_openworld_grounding_dataset()` (Hugging Face Parquet / local JSON), and `train_spatial_grounding_v12()`.
  - Added **`OpenWorldGroundingDatasetNode`** (`openworld_grounding_dataset`, category `Dataset`) with standalone executor in `execution/nodes/data_sources.py` and dedicated `spatial_*` settings on **`PlatosKeyNode`** (`spatial_grounding_sam3` variant).
  - Added 1-click Studio template `templates/40_supersam_v12_openworld_spatial_grounding.json`, composed MCP tool **`latentflow_train_supersam_v12`** in `mcp_routes.py`, updated `docs/NODES.md` + `docs/MCP_SERVER.md` + node help, and added unit tests in `backend/tests/test_platos_spatial_v12.py`.

## [1.0.31] - 2026-12-09

- **Portable `spatial_grounding_sam3` Plato's Key Trainer & Multi-Layer Fusion** (`backend/latentflow/training/platos_spatial_grounding.py`, `engine/platos_spatial_grounding_workflow.py`):
  - Added portable `spatial_grounding_sam3` training workflow with `Molmo3InstanceBridge`, absence hard negatives, fast-video motion blur augmentation, bounded LRU backbone/PIL caches (eliminating host RAM growth), live 2D PCA Align validation, class-balanced positive sampling, and stratified multilingual validation.
  - Added learnable **`MultiLayerFusion`** (`L16 + L22 + L28` with separate spatial/language gates), **Frozen Translator mode (`lr_lora = 0`)** for zero-drift bridge training, and fixed LoRA `block_ids` targeting to preserve warm-start blocks leading into the top donor layer (`blocks.20..27`).
- **SuperSAM v12 Open-World `28×28` SAM-Guided Multilingual Scripts** (`scripts/build_v12_dataset.py`, `scripts/train_supersam_v12_pod.py`):
  - Added streaming RefCOCO+/RefCOCOg/RefCOCO dataset builder with batched multilingual translation (`PT / ES / ZH / JA`) and decoupled dual-branch `28×28` SAM-guided spatial bridge trainer.

## [1.0.30] - 2026-12-08

- **SAM 3.1 Multiplex & Molmo-3 4B Plato's Key Bridge** (`backend/latentflow/models/sam3_text.py`, `training/platos_quantized_text_adapter.py`, `engine/platos_text_workflow.py`, `arch_specs.py`):
  - Added pure-PyTorch **SAM 3.1 Multiplex (`VETextEncoder`, layer 25 · 256d resizer)** encoder (zero `transformers`/`diffusers`/`peft`, bit-exact `cos = 1.000000`) and official `Molmo-3 4B (Layer 28 · 2560d · VLM)` + `SAM 3.1 Multiplex` presets.
  - Upgraded `pk_lora_token` refinement with **dense MLP LoRA (`mlp.gate_proj/up_proj/down_proj`)**, explicit **CLIP/SAM3 trailing `EOS` supervision + L2-norm calibration** (`eos_cos` / `norm_err` telemetry), native cross-lingual `"donor_text ||| target_en"` pairing, warmup + cosine LR decay, and dual pooled/EOS MoCo-queue **InfoNCE** match-maximization with held-out `top1_match` checkpoint gating.
- **Interactive 3D PCA Align Canvas & Offline HD 60fps MP4 Export** (`frontend/src/components/AlignmentPlot.tsx`, `backend/latentflow/engine/alignment_video.py`, `POST /api/alignment/export-video`):
  - Upgraded Align visualization to an interactive 60fps 3D PCA canvas (`PC1/PC2/PC3` orbit/zoom, motion trails, `Donor → Target` directional arrows, `Top-1` and `3D` match counters with EN/PT tooltips) and added backend `ffmpeg` H.264 `1280×720` 60fps MP4 export pulling full DB step history via `run_id`.
- **UI & CI Fixes**:
  - Fixed `DatasetLayout.tsx` `This machine` selection for `source_type: "local"`, guarded `TelemetryDock.tsx` against optional `psnr` metrics, and added a pure-PyTorch/PIL fallback for `torchvision` in `backend/latentflow/architect/trainer.py` so CPU-only GitHub Pages docs builds (`scripts/build_docs_site.py`) succeed without `torchvision`.

- **Model Architect (Modular From-Scratch Model Builder)** (`backend/latentflow/architect/`, `nodes/architect.py`, `execution/nodes/architect.py`, `docs/MODEL_ARCHITECT.md`):
  - **8 pure-PyTorch nodes** (zero `diffusers`/`peft`): `arch_clone` (*Clone Existing Architecture* — 11 modern presets + zero-VRAM `.safetensors` header inference + scale presets `nano`/`micro`/`small`/`medium`/`full`), `arch_input_stem`, `arch_block_stack`, `arch_output_head`, `arch_compile`, `arch_train_scratch`, `arch_sample`, and `arch_export`.
  - **Supported architectures:** Image DiT, Video 3D DiT, Audio 1D DiT, **Omni Audio+Video Joint DiT (MiniMax-H3 style)**, Causal Dense/Hybrid Linear+Full **Sparse Top-K MoE LLM**, Residual UNet 2D, and Conv2D VAE; supports `guide_channels` for Edit/Control/Swap conditioning, `QK-Norm`, `AdaLN-Zero`, `MMDiT Dual-Stream`, and real **Euler ODE sampling**.
  - **Live Visualizer, Architecture Coach & Side-by-Side Comparator** (`ArchitectVisualizerModal.tsx`, `POST /api/architect/inspect`, `GET /api/architect/presets`): real-time interactive diagram with clickable "How It Works" learning cards, live VRAM/QK-Norm/MoE Coach tips, side-by-side comparison against reference models, custom animated SVGs for all 8 nodes (`NodeArtwork.tsx`), AI Assistant knowledge (`assistant/prompt/sections/architect.md`), and full **5-language i18n** (`en`, `pt`, `es`, `ru`, `zh`).
  - **4 starter templates**: `36_model_architect_from_scratch.json`, `37_model_architect_clone_mutate.json`, `38_model_architect_mini_video_audio_omni.json`, and `39_model_architect_mini_audio_dit.json`.

## [1.0.29] - 2026-12-06

- **Qwen4-35B-A3B (W4A8) in the local Assistant**: added `"Qwen4-35B-A3B (W4A8)"` to the `Qwen3.5 / Qwen4 (Transformers)` provider (`assistant/providers/catalogue.py`, `vlm/transformers_backend.py`) — auto-downloads `Alissonerdx/TE-PK-Minimax-H3/text_encoders/qwen4_35b_a3b_w4a8_gptq.safetensors` (or accepts direct HF URLs / local `.safetensors` files), keeps weights packed in W4A8 via `quantized_weights.hold()`, and respects the `DynamicVRAM` mode (`auto`/`full`/`off`).
- **DynamicVRAM for local Assistant & VLM nodes (`auto` / `full` / `off`)**: `NativeSession` (`Qwen3-VL`) now supports automatic partial/full layer streaming via `BlockSwapper` + `stream_module()` (~0 MB idle VRAM in `full` mode), allowing larger local models and safe replies **during an active training run** with automatic CPU fallback when GPU headroom drops below 2 GiB or on OOM. Exposed in Assistant Settings (`Qwen3-VL (PyTorch)`) and the `VLM / LLM Critic` node.

## [1.0.28] - 2026-12-06

- **Ideogram 4 (12B)** native pure-PyTorch support (zero `diffusers`): 34-layer single-stream DiT with 3D MRoPE + AdaLN, 13-layer Qwen3-VL-8B conditioning, FLUX.2 32ch KL VAE + 128ch latent normalization, FP8 weight-scale folding, `model_file_map.py` slots, and starter LoRA template (`templates/35_ideogram4_lora.json`).
- **DynamicVRAM async block-swap prefetch & layer streaming** (`training/memory/block_swap.py`): `BlockSwapper` overlaps H2D PCIe prefetch of block `i+1` on a secondary CUDA stream with GPU compute of block `i`, and exports `stream_module()` for low-VRAM single-module GPU streaming.
- **Z-Image / Z-Image-Turbo (6B)** native pure-PyTorch support (zero `diffusers`): 30-block single-stream DiT + 2 noise/context refiners, 3D RoPE, FLUX.1 16ch KL VAE, Qwen3-4B text encoder (layer `-2`), ComfyUI single-file & HF checkpoint loader, `model_file_map.py` slots, and starter LoRA template (`templates/34_z_image_turbo_lora.json`).
- **Shared VAE/TE availability**: `availability.py` and standalone encoder execution now recognize shared presets (such as `FLUX.1 16ch VAE` used by Z-Image) as runnable whenever any compatible model family is implemented.
- **Docs & Roadmap**: updated `README.md`, `docs/NATIVE_MODELS.md`, `docs/MCP_SERVER.md`, `mcp_server.py`, and `ROADMAP.md` (including multi-model cascade training on a shared dataset).

## [1.0.27] - 2026-12-06

- **Backbone model auto-sync popup**: changing the architecture in a **Generative Backbone** node prompts with a confirmation modal to automatically update compatible **Text Encoder**, **VAE Encoder**, and **VAE Decoder** nodes in the workflow.
- **Security** (`GHSA-6w7g-969p-jqm3`, `GHSA-cm9m-v2c9-mxr6`): added strict AST allowlist & bounded exponent checks to `custom_lr_formula` in `lr_schedule.py`, and restricted `/api/dataset/{image,media,artifact}` previews to resolved paths inside `workspace/`, `datasets/`, or enabled model locations (credit: `@cjcrawford`).
- **Model locations & local file map** (#6): register existing ComfyUI, A1111/Forge, SwarmUI, Hugging Face cache, or custom folders read-only in **Settings → Model locations** without copying or symlinking, with auto-matching and background download for `workspace/local_files.json` (credit: `@cjcrawford`).
- **Custom module routers** (#5): custom modules can register scoped FastAPI routers under `/api/custom-modules/<folder>/` via `register_module_router(router)` with route-collision, auth-exempt, and asset-path security policies (credit: `@cjcrawford`).
- **Startup & template resilience** (#4): skip `mkdir()` on symlinked workspace subfolders and skip malformed templates with a warning instead of failing startup or emptying the template gallery (credit: `@cjcrawford`).

## [1.0.26] - 2026-12-05

- Plato's Key supports prompt set quotas and reports throughput, elapsed time and ETA. Precomputed calibration reserves whole prompts for validation and records the metrics in the exported key.
- Ridge calibration computes the fit in chunks to reduce peak RAM. Align opens by default in Plato's Key workflows.
- The experimental vision adapter variant can extend an existing linear key. It supports native Qwen3-VL and Transformers towers that expose a merged spatial token grid, including Qwen4. The export records adapter quality on held-out images.
- The FLUX.1-dev starter template uses plain MSE. The Hub client requires Brotli 1.2 or newer for streamed downloads.

## [1.0.25] - 2026-12-05

- Plato's Key can calibrate a linear key from precomputed Hugging Face target states, with configurable dataset, folder, languages and tokenizer.
- Fixed configuration loading for a local single-file quantized donor. The calibration reports extracted prompts, throughput and estimated time remaining.
- Native vision calibration aligns donor tokens to the target spatial grid when the grids differ.

## [1.0.24] - 2026-12-05

- **Quantize / Convert Model** writes integer weight formats: **W8A8**, **W6A8**, **W5A8**, **W4A8**, **W3A8** and **W4A4 ConvRot** for ComfyUI, and **W8A8**, **W4A8** and **W4A16** in the Hugging Face compressed-tensors layout (`int-quantized` / `pack-quantized`) for `transformers` and vLLM. The grouped ComfyUI layouts (16 weights per group, a learned codebook at 3 and 4 bits, ConvRot) are written with the optional `comfy-kitchen` package, exactly as ComfyUI reads them; mixture-of-experts banks get them as well.
- A new **Rounding** setting adds **GPTQ (calibrated)**: the model runs block by block on sample text (WikiText-2 by default, or your own `.txt` / `.jsonl` / `.parquet` files or a Hugging Face dataset) and every layer, expert banks included with one Hessian per expert, is rounded so its outputs change least. Calibrated banks are split back into per-expert tensors when the checkpoint stores them that way. Needs a model folder or repository that `transformers` can load.
- LatentFlow reads the new ComfyUI formats back, so quantized files can be converted again or used as a base for LoRA extraction (grouped formats need `comfy-kitchen`).
- Existing formats write the same bytes as before, and rounding to nearest stays the default.
- GPTQ calibration loads a repository's standard `tokenizer-compat` tokenizer when the main one needs remote code (Qwen4).
- GPTQ fits large models on one GPU: expert banks are solved in passes sized to the free memory (each with its own Hessians, all sharing the bank's scales and codebook), grouped grids are fitted and packed in row chunks with one codebook per tensor as comfy-kitchen does, and embedding tables over 1 GB (Qwen4's n-gram table) stay on the CPU while their block runs.
- Save Model: Single File joins a sharded model into one `.safetensors` (the form ComfyUI loads) without loading its tensors.
- A folder LatentFlow quantized loads back into transformers (GPTQ calibration, Plato's Key): its packed matrices are expanded into the model, expert banks included.
- New optional extra `inference-dev`: transformers from source at a tested commit (plus flash-linear-attention) for models newer than its last release, such as Qwen4.
- The folder buttons of a path field open where the path points: its folder, the folder of a file, the nearest existing folder of a path not written yet, or an absolute path inside the workspace.
- One quantized .safetensors works as a model source for GPTQ calibration and Plato's Key: its configuration and tokenizer come from the repository its `base_model` metadata names (Single File writes it), and a quantized model is held packed on the GPU there too.
- Converted files are signed: LatentFlow version and URL, weight format, rounding, calibration and table settings in their metadata.
- Quantize / Convert Model: Embedding Tables `int8 per row` stores large embedding and n-gram tables as int8 with one scale per row (the existing int8_tensorwise layout), whatever the skip list says: half their size, cosine 0.99998 on Qwen4's 41 GB n-gram table. Tables split in pieces (`<table>.shard_N`) load joined in order, and a table held packed is looked up row by row, never expanded.
- A quantized folder can run in its quantized size: its matrices stay packed on the GPU and each is expanded only while its layer runs; in an expert bank, only the experts the router picked. Qwen4-35B-A3B W4A8 runs whole on a 44 GB GPU (21 GB) at about 0.6 s per generated token.
- Loading a quantized folder into transformers no longer fills the packed matrices with random values first, and expands them on the GPU (Qwen4-35B-A3B: from over 20 minutes to 2).
- Block offloading keeps embedding tables over 1 GB on the CPU instead of moving every later block there; GPU memory is released after a GPTQ calibration; W4A8 expert banks decode in one call.
- **Fix:** the pre-flight check refused a Model File given as a folder of shards or a Hugging Face repository id, so sharded models could not be converted from the Studio; it now accepts them as the node does.

## [1.0.23] - 2026-12-04

- The MiniMax-H3-Image LoRA template no longer includes an Augment & Bucket node that did nothing (every augmentation was off and its bucketing option is not read; buckets are planned by the trainer either way).
- Template nodes no longer overlap on the canvas: nodes added in 1.0.22 (Noise & Timestep Scheduler, Text Encoder, LoRA) and a few older ones are moved below their neighbours.

## [1.0.22] - 2026-12-04

- Training templates follow the recipe most trainers agree on (ai-toolkit, musubi-tuner, its AkaneTendo25 fork, diffusion-pipe, OneTrainer): AdamW8bit at 1e-4 with weight decay 0.01 and gradient clipping 1.0, plain MSE, no flips, colour jitter or caption dropout, 3000 steps saved every 250, LoRA rank 16 for MiniMax-H3 and 32 for the other models. Templates named after a technique (Muon, CAME, Clean-End Likeness, face losses) keep it.
- Timestep sampling per model: logit-normal with the resolution shift for FLUX.2 Klein (1.9 at 512, 2.3 at 768, 3.15 at 1024) and Qwen-Image 2.1 (2.0 at 1024), uniform with the model's own shift of 12 for MiniMax-H3 Video; H3 Image keeps its six distilled noise levels. Resolution Flow Shift now goes up to 16.
- MiniMax-H3 Video training pairs the sound noise level with the video level the way the sampler does (one base time, shift 12 for video and 3 for sound) instead of using the video level for both.
- MiniMax-H3-Image references keep their own shape with the short edge in 1024–2048, as the model was trained, instead of being cropped to the target's bucket; they are not augmented. Other models keep references on the target's bucket and augmentation.
- Validation samples use each model's usual settings (FLUX.2 Klein 25 steps at guidance 4, Qwen-Image 2.1 25 at 3, MOSS-Image 30 at 3, H3 Image 6 at 1). The H3 Image template now has a Text Encoder node feeding the cache, and the LTX-2.5 template a LoRA node.

## [1.0.21] - 2026-12-04

- Every training template now includes **Latent & Embed Cache** with **Reuse Disk Cache** enabled and its own cache folder, so later runs reuse the encoded latents and prompts instead of encoding the dataset again.

- Phones get a monitoring layout: a single-row top bar with an overflow menu and the assistant button, a Canvas/Telemetry switch, the canvas fitted to the screen with step, time per step, ETA and loss below it, and a full-screen chart in Telemetry.
- Tab strips no longer show a scrollbar; the global scrollbar style moved into the base layer so utilities override it.
- **Quantize / Convert Model** converts any model: one `.safetensors` file, a folder of shards or a Hugging Face repository id (weights, configuration and tokenizer are downloaded, never repository code). Shards are converted one at a time into a folder with a new index and the configuration files beside it. Stacked mixture-of-experts weights are quantized in the layout ComfyUI's `MoEExperts` loads, and a new **nvfp4 (ComfyUI)** format stores 4 bit weights with fp8 block scales. A new **Target** setting also writes the **Hugging Face (compressed-tensors)** layout that `transformers` and vLLM load (int8, fp8 or nvfp4 linear layers, with the scheme recorded in `config.json`). Single-file conversions, the existing formats and the default target are unchanged.
- Plato's Key picks each encoder's backend automatically: native for Qwen3 / Qwen3-VL, `transformers` for any other model. The `transformers` path loads only the blocks up to the deepest requested layer, keeps blocks that do not fit on the GPU on the CPU (plain PyTorch, no `accelerate`), and falls back to a repository's standard `tokenizer-compat` tokenizer when the main one needs remote code.
- The assistant talks to OpenAI through the Responses API, so reasoning models can call tools (they answered HTTP 400 on chat completions). Ollama, LM Studio and other compatible servers keep the chat API.
- `AGENTS.md`: every change must analyse its impact on the modules that share the code and keep existing workflows, files and results working.

## [1.0.20] - 2026-12-04

- Telemetry opens the target and all recorded references in one preview with media players, an interactive loss history, and skip or restore controls.
- Ignored targets open in a searchable gallery with their recorded references and per-target restore controls.
- Training notices appear in a compact status row with details preserved in the console.
- MCP tools can list, skip, and restore training targets.

## [1.0.19] - 2026-12-04

- Trainer Engine automatically selects the latest checkpoint in the same workflow tab for the same base model source and output name. An explicit path overrides this, and automatic resume can be disabled.
- Resume can resize LoRA, DoRA, LoHa, LoKr and GLoRA factors while keeping the checkpoint step. Resizing resets the optimizer. Changing adapter types is rejected before caching.
- The Checkpoints panel can delete individual weights or optimizer states after confirmation, while the engine and queue are idle.
- Telemetry exports full run metrics and supports skipping or restoring training targets from the step toolbar or target preview. The assistant can surface targets that occur repeatedly in high-loss steps.
- Plato's Key vision calibration can use images from the dataset, with an optional local folder override. Prompt previews can read text without decoding images.

- Training notices appear in the workflow and engine console, including localized notices for resume, rank and cache.
- Alt-drag now moves the duplicate and keeps the original node in place.
- The checkpoint loader reads tensors in file order where supported and parses quantization descriptors on CPU.

## [1.0.18] - 2026-12-04

### Fixed
- Missing validation references block training before caching and appear on the Validation Sampler and in the workflow log. Training uses the references configured for each validation sample.

## [1.0.17] - 2026-12-04

### Added
- Standalone inference: connect a Generative Backbone to Validation Sampler, load a trained LoRA, provide prompts and optional reference images, and inspect generated results in Data Preview. A local transformer checkpoint requires an explicit compatible VAE; Hugging Face model sources can use their family default.
- Data Preview opens generated media in a navigable full-size viewer, including results restored from a previous workflow run.
- Validation Sampler reference images can be selected individually from the workspace file manager.
- Augment & Bucket can produce a repeatable set of image variations for reuse by the latent cache. Dataset Report lists the most populated assigned buckets.

### Fixed
- Checkpoints are scoped to the selected run or output directory, preventing stale checkpoints from other workflows appearing in the list.
- Train / Validation Split keeps variants of one file together. Training reports an empty VAE input instead of substituting a different split.
- Loss Mask supports transparency in indexed PNGs. Concurrent writes to the same latent cache entry use separate temporary files.

## [1.0.16] - 2026-12-04

### Changed
- Canvas selection works as in ComfyUI: Ctrl+click (Cmd on a Mac) adds or removes a node, and Ctrl+drag on the empty canvas draws a selection box. Shift still works.

## [1.0.15] - 2026-12-04

### Added
- Masked loss: the Dataset Loader can read loss masks (a mask folder paired by name, or the alpha channel), and a new Masked Loss node weights the main loss of every latent pixel by its mask, with a weight outside the mask, a share of whole picture steps, edge feathering, inversion and area normalisation. Masks follow every geometric step of their picture (operations, augmentation, bucket fit, Pair Builder), the training card shows the mask of the current sample, and the graph check warns when masks or the node are missing their other half. Fill from a folder recognises a masks subfolder.

### Fixed
- A model's de-distillation training adapter (MiniMax-H3 Image) now works with LoKr, LoHa, GLoRA and Full (diff), not only plain LoRA. The combinations it cannot join (weight decomposition, OFT) are found before the cache is built: a named adapter stops the run at once, the model's default one is skipped with a warning.
- The run's first dataset count left out neither reference nor mask folders inside the dataset, so it counted their files as training pictures (and the step count of a run without a trainer was too high).

## [1.0.14] - 2026-12-03

### Fixed
- Assistant: a wire may name a node by its type when it is the only one; the graph check warns when a Pair Builder feeds nothing (its pairs would be unused); the recipe keeps a made reference on a side branch, so the targets are not changed by mistake.

### Added
- File manager: From URL. The server downloads a direct link (a .zip is unpacked beside itself) or a Hugging Face dataset or model repository (hf:user/name) into the open folder. It goes on when the page reloads or the browser closes, and shows in the top progress bar.

### Added
- Assistant: 'Think before answering' for local transformers models (Qwen3.5 thinking mode). The reasoning gets its own token room and is never shown or kept in the reply.

## [1.0.13] - 2026-12-03

### Fixed
- Assistant with a local model (transformers): generation now stops at the end of the model's turn, and anything it writes after a tool request or as an invented next turn is dropped. Before, it could write a whole fake conversation and claim a workflow was built without calling any tool.
- Assistant edits accept 'node.setting' keys and inserts without a place (they become new nodes for the wires to connect).

## [1.0.12] - 2026-12-03

### Added
- Assistant: add nodes and connect or disconnect wires, so it can build branches such as references made from the targets (Grayscale into a Pair Builder); recipes for common data setups; it replies in the person's language without showing its deliberation and creates no files nobody asked for.
- A picture stream can feed a guide input: the output of an image operation can be the references of a Pair Builder.

## [1.0.11] - 2026-12-03

### Added
- Assistant: insert a node on a wire of a template or tab (for example Add Noise after the Dataset Loader); read LatentFlow's guides on demand; context and longest-reply settings, older messages dropped to fit the context.

### Fixed
- Assistant: it now sees what every choice of a setting does (it described LoKr wrongly), is told to read ids before using them and to act instead of narrating.
- The Docker image includes docs/ for the assistant's guides.

## [1.0.10] - 2026-12-03

### Added
- File picker: Downloaded models lists the .safetensors files of the server's Hugging Face cache, so Model File can use a downloaded model without copying it into the workspace.

## [1.0.9]

### Added
- Undo and redo for canvas edits within a workflow tab, including deleted nodes and connections.
- Workspace file selection for Model File, local VLM model folders, dataset archives, caption metadata, and validation references.
- MCP can run a workflow up to a selected node using `target_node_id`.

### Changed
- Standalone graph runs reuse unchanged VAE and text encoder outputs and VAE decodes in the same tab.
- Input ports accept one connection. Data Preview has A and B inputs, and Merge Signals combines lists explicitly.

### Fixed
- Data Preview pages through each decoded image and shows the actual ordered references from Guide / Edit Ref.

## [1.0.8]

### Fixed
- Native training now writes requested manual checkpoints at a completed step and logs when the save finishes.
- A checkpoint request for a missing tab no longer affects other runs.

## [1.0.7]

### Changed
- Built-in workflows start with batch size and gradient accumulation set to one.
- Studio Settings has a dedicated Assistant tab. Plato's Key's Dataset Loader distinguishes text calibration from the text and image inputs used by PK-LoRA Vision.

### Fixed
- The documentation captures the correct node in each screenshot, with static artwork and room for the connectors.
- The backend package and health endpoint report the same release version.

## [1.0.6]

### Fixed
- Restored live target and reference thumbnails to the Dataset Loader and added per-target reference links to the step telemetry.
- Training and file captions are shown separately in telemetry. Predicted x₀ previews identify their type separately from the training caption, and newly recorded captions are stored without truncation.

## [1.0.5]

### Fixed
- Dataset Loader and live telemetry show all paired Inputs for the current target. Compact labels reveal file names on hover, and the preview dialog compares the target and Inputs side by side.

## [1.0.4] - 2026-12-03

### Fixed
- Docker build: no longer uses NVIDIA's CUDA apt repository, whose out-of-sync mirror broke the v1.0.3 build.

## [1.0.3] - 2026-12-03

### Changed
- Training data panel: the upload sits in step 1 and unpacks into a folder; references are Input 1, Input 2… with the name each model's encoder uses in captions (Qwen-Image 2.1 <imageN>, MiniMax-H3 Image Picture N, H3 Video <Picture N> <Video N> <Audio N>); datasets are always folders (Zip is no longer offered; old zip workflows are told to extract); the loop cursor only shows when used.
- Dropping a .zip on the canvas unpacks it and points a Dataset Loader at the folder.

### Added
- Dataset Loader 'Training data' panel: where the data is, the task (T2I, Edit/R2I, T2V, FL2V, R2V, V2V, A2V), target and reference folders picked from the workspace (or filled from a folder's subfolders), and captions; mixed image and video datasets are detected. Opening a saved workflow changes nothing.
- Default Caption, and the caption formats 'fixed_text' (one caption for every item) and 'folder_trigger' (which did nothing before).
- File manager: copy the path of the current folder or of any file or folder.
- docs/DATASETS.md.

## [1.0.2] - 2026-12-03

### Fixed
- Min-SNR gamma was never applied; it now weights the loss (default 0, off; templates keep their behaviour).
- Duration Mode 'epochs' and Save Every N Epochs now work.
- Max Grad Norm 0 clipped at 1 instead of turning clipping off.
- Flow shift worked backwards: values above 1 trained less noisy steps. It now follows the SD3 / FLUX convention (above 1: noisier steps, more structure).
- Automatic gradient checkpointing ignored the picture size and switched itself off on 48 GB cards at 1024 px, so the MOSS-Image character template ran out of memory.
- PK-LoRA default learning rate lowered to 0.0002: on held-out prompts 0.002 made the key worse than plain ridge.
- PK-LoRA training could ruin the fitted projection in its first steps (loss rising from near zero to several units): the projection now learns at a rate relative to the size of its weights.
- Reloading the page while the assistant worked lost the working state; the work now belongs to the server and the steps keep appearing after a reload.
- The loading bar stayed at 5% while a model downloaded; it now shows the download with gigabytes done.
- VLM nodes ignored the API key saved under Integrations.
- VLM nodes (captioner, curator, reward judge) failed with HTTP 400 on newer OpenAI models; the service's explanation is now part of the error.
- Choosing a model family still listed the current model of another family in the dropdown.
- The Issue Report (and the MCP health tool) asked a route that did not exist, so GPU and memory were always reported as unknown.
- AWQ nvfp4 files scale some layers' inputs (`pre_quant_scale`); the reader ignored it, so encoders read from such a file gave wrong features.
- The queue and other top bar panels opened behind the loading bar and canvas banners.
- Align replay: the first alignment, where almost all the movement is, plays slower; steps that move nothing visible are skipped; the footer states how far each step moved. Target points no longer drift between steps.
- Reloading the page during a run lost the loading / download bar, the working node and the progress on node cards.
- Fast flows left wires lit for the rest of the run: the packet countdown was cancelled when the flow moved on.
- The Align plot drew the points on a line (a few very large encoder channels decided the projection), and the points were not saved with the run.
- Template cards: the state sits beside the title and the modality, model and category chips share one line below it, instead of wrapping unevenly in the corner; footer tags no longer repeat them.
- After a run failed out of memory (or was stopped) in the middle of a model block, later trainings in the same studio failed with a checkpoint tensor count error until it was restarted.
- A failed run released none of its GPU memory until the studio was restarted.
- Image space losses with FLUX.2 needed about 14 GB for a 1024px decode, so template 13 ran out of memory on 32 GB cards; the decoder now needs about 7 GB.
- Plato's Key template calibrated towards Qwen3-32B (text only, last layer); MiniMax-H3 reads layer 50 of Qwen3-VL-32B, which the template now uses.

### Added
- Every node setting and every choice of a list is explained (nodes/help/), shown in the node reference and on the documentation site; choices a training refuses are marked from the trainer's own checks.
- LyCORIS adapters in native PyTorch: LoHa, LoKr, GLoRA, diagonal OFT and full difference, with weight decomposition for LoHa and LoKr; saved in layouts ComfyUI loads.
- MIT license.
- Assistant MCP servers as their own module: Streamable HTTP and stdio transports, Hugging Face MCP on by default (switchable), servers added and tested from the settings.
- "How to set this up" under each integration and in the assistant settings, with the steps and the official page; embedding models are left out of the chat model lists.
- Integrations: the default model of OpenAI, Claude, Ollama and LM Studio is picked from the provider's list (a name can still be typed).
- The validation panel and its banners are translated.
- Assistant sees a whole workflow as JSON (hidden defaults included) or as a drawing with problems outlined; pictures in the chat open large.
- Assistant can look at dataset images and run samples (off until allowed, since pictures go to the model); a node type names its only node and hand built settings are validated.
- Assistant: approval modes (ask, canvas changes without asking, everything automatic) and a model list read from the provider.
- Assistant interface: a draggable orb that opens a chat, approval cards for changes, history per tab or global, settings in the chat and in Studio Settings; translated.
- Assistant (backend): chat with OpenAI, Claude, Ollama, LM Studio or a local Qwen model that reads and builds workflows through tools, asks before changing anything, can search papers and the web when enabled, and takes external MCP servers from `workspace/assistant_mcp.json`.
- Validate and Run say what a workflow still needs (dataset folder, model file, media), on which node and what to do, in all five interface languages.
- Workflow tabs show their whole name on hover and in a list of all tabs; the active tab scrolls into view.
- VLM nodes: local model weights in int8, which template 02 uses for its reward judge so it fits on a 32 GB card.
- Issue forms (workflow problem, interface problem, request) and a guide to getting the Issue Report.
- Latent & Embed Cache node works in training: latents and prompt embeddings are reused from disk while the files, data operations and encoders are unchanged (the encoders are not even loaded then); cache-only mode.
- The MiniMax-H3 text encoder loads from the 4 bit (nvfp4) checkpoint, keeping the weights packed (about 16 GB).
- Align tab: download the plot as PNG and every step as CSV; the points reopen with a run from the history.
- Files quantized for ComfyUI load directly: scaled fp8, int8 (with or without ConvRot) and nvfp4; single file text encoders, including ones cut after the layer a model reads.
- `workspace/local_files.json` points downloads at files already on the machine (for example a ComfyUI models folder).
- Merge LoRA into Model and Resize LoRA nodes; templates 23 and 24.
- Model cache window in the file manager: downloaded repositories with their size, free disk space and deletion.
- Resume a training from a LoRA file or run folder (weights, optimizer state, step count) and warm start from an existing LoRA.
- Model Tools nodes: Model File, Quantize / Convert Model (ComfyUI int8 ConvRot, int8, fp8, bf16, fp16), Extract LoRA (fixed rank, Frobenius norm kept, singular value ratio) and Save Model; templates 21 and 22. FLUX.2 loads ComfyUI int8 files.
- Low memory training: templates for 12, 8 and 6 GB cards (FLUX.2 Klein 4B), text encoder compression and layer by layer offload, a GPU memory limit on the Trainer Engine, int8 ConvRot weight compression.
- Model file viewer in the file manager: structure, shapes, types and metadata of safetensors, GGUF, ONNX, PyTorch (read without executing anything) and NumPy files.
- LTX-2.5 native backend: audio-video transformer, Gemma 4 encoder and projection, video and audio encoders (template 05).
- MiniMax-H3 Video backend: FL2VA, Ref2VA with N picture / video / audio references, guide latents, audio supervision.
- Training only assistant adapters; MiniMax-H3-Image uses its de-distillation adapter by default.
- Reinforcement learning: RL Objective (Flow-GRPO) with a VLM reward judge; template 02 uses the local Qwen3-VL.
- MiniMax-H3-Image native backend: int8 ConvRot loading, transformer, autoencoder, Qwen3-VL-32B prompt encoder, six step sampler.
- Reference folders are found automatically (control_1, control_2 or ref_1, ref_2 inside the dataset).
- A window with every file of a training step for large batches.

### Changed
- File manager: an uploaded .zip stays a .zip; an Extract button on each .zip unpacks it into a folder beside it (the old automatic unpacking is an opt-in checkbox). The Dataset Loader still reads zips directly with Data Source zip.
- New tabs (+) start with a generic image training workflow already wired (Settings: New tabs start with; the toolbar's blank canvas stays empty).
- The Generative Backbone no longer shows an 'HF Repo ID': training always uses the official files of the chosen architecture, so the field misled (it showed MiniMax-H3 on FLUX workflows).
- Uploads (dataset node, file manager, drag and drop) show in the progress bar at the top of the canvas: percent, megabytes, speed, time left and the zip extraction. The dataset node now uploads in 16 MB parts, so large zips pass reverse proxy limits.
- The documentation site deploy is skipped until GitHub Pages is enabled (repository variable `PAGES_ENABLED`).
- Tagline: PyTorch first, our own training code and as few wrappers as possible (README, banner, documentation site, interface).
- Documentation: new assistant guide; index, agent guide, deployment guide and documentation site brought up to date.
- Dependency policy: training is always native PyTorch; diffusers and peft are never used; transformers is allowed only as a future optional backend to run language models.
- Installers and the Docker image no longer install `peft` and `accelerate`, which nothing used.
- Docker images are built for version tags (which also move `latest`) or on demand, no longer on every push to main.
- Template 07 trains a LoRA (a full fine-tune of the 33B model does not fit one GPU).
- Edit templates wire the references into the VAE Encoder too, and its card shows the reference latents.

### Removed
- 'Control / Ref Images (X)' on the Dataset Loader: the slot count follows the reference folders.
- MOSS-Image native backend (Qwen3.5 hybrid text encoder, transformer, sampler).
- Model tags on workflow templates.
- Qwen-Image 2.1 native backend (transformer, RGBA autoencoder, Qwen3-VL-8B prompt encoding, edit references).
- About 45 data nodes: image operations (dimension, adjust, filter, channels, compose), dataset operations, caption operations, video trim, sprite sheets, image generators.
- `docs/NODES.md`, generated from the node registry.
- FLUX.2 Klein 9B training; Perceptual (DINOv3 / DINOv2 / SigLIP / LPIPS / FFT), face mesh and Loss Mixer nodes in real training.
- Weight quantization (fp8, int8, nf4) and block swapping.
- Built-in Qwen3-VL for captioning and quality scoring; the Dataset Filter can filter by that score.
- Per node training history (UI, CSV / JSONL download, `node_metrics.jsonl` artifact); the step bar shows the files each step used.
- Automagic v2 / v3 / v4 optimizers.
- Pure PyTorch FLUX.2 Klein (transformer, autoencoder, Qwen3 encoder, tokenizer, sampler) and native LoRA / DoRA (verification status in docs/NATIVE_MODELS.md).
### Removed
- LTX-Video 2B and Qwen-Image 1.0; LTX means LTX-2.5.
- `diffusers` and `peft`, and the LTX backend that depended on them.
### Changed
- Training is blocked for every architecture: no backend actually learned from the dataset. Opt into **Simulation Mode** to exercise the graph; it saves no checkpoint.
- Removed invented metrics (SSIM, LPIPS, DINO, VLM score, auxiliary/RL losses, per-node VRAM and load times).
- Plato's Key no longer falls back to random data silently.

### Fixed
- Importing the execution package before the engine failed with a circular import.
- Optimizer, sampling interval, translated node layouts, template card overlaps, step sample bar.
- Augment & Bucket shows its own result, honours the dataset resolution, and each Data Preview shows its own upstream image.

### Security
- No default password, authenticated websocket with origin check, closed CORS, slower password guessing.

## [0.16.0] — 2026-12-02 (WIP)

### Added
- **Native MiniMax-H3-Image 33B W8A8 Int8-ConvRot256 Trainer**:
  - 50-block standalone PyTorch engine (`backend/latentflow/models/h3_native/`), Guide Latents (`overlap` / `sidecar` RoPE + `h3_source_phase_v1`), frozen Distillation/Assistant Adapter branch, Warm-Start LoRA (`init_from_lora_path`), exact Optimizer State Save/Resume (`*_state.pt`), dynamic up-to-4K latent grid (`4096×2720`), differentiable **Pose Consistency Loss** (`dx`/`dy` silhouette + multi-scale layout), and ComfyUI-compatible `.safetensors` export.
- **Declarative Model Plugin Registry** (`backend/latentflow/models/plugin_registry.py`):
  - Register any new foundation model in ~15 lines via `register_model_plugin(ModelPluginSpec(...))`; `DIT_SPECS`, `GraphCompiler`, `runner.py`, and all nodes adapt automatically.
- **Plato's Key Calibrator Node & Native Engine** (`type="platos_key"`, `platos_key_engine.py`, Template `#14`):
  - Closed-form Orthogonal Procrustes (SVD in `float64`) and Ridge / Ridge-Norm hidden-state alignment between any Donor & Target `LLM / VLM / Text Encoder`, optional PK-LoRA / visual adapter refinement, `platos_key_v1` `.safetensors` export (compatible with `ComfyUI-H3-Text-Encoders`), and live **2D Token Alignment Visualizer** (`Before ↔ Aligned` animated scatter in `TelemetryDock`).
- **Pure-PyTorch 12-Optimizer Factory** (`backend/latentflow/engine/optimizers.py`):
  - Real Pure-PyTorch implementations for all 12 `OptimizerNode` algorithms (`Automagic`, `Muon` with 5-step Newton-Schulz orthogonalization, `AdamW`, `AdamW8bit`, `AdamW4bit`, `Prodigy`, `ProdigyPlusScheduleFree`, `CAME`, `SOAP`, `Lion8bit`, `ScheduleFreeAdamW`, `Adafactor`) — auto-using `bitsandbytes` / `prodigyopt` / `schedulefree` when installed, wired across H3-Native, Universal Safetensors, and Runner trainers.
- **VLM Dataset Auto-Captioner Engine & Template (`#16`)** (`backend/latentflow/engine/vlm_captioner.py`):
  - Inspects images or uniformly sampled frames from video clips using local VLMs (`Ollama`, `LM Studio`, `vLLM`) or Cloud APIs (`OpenAI`, `Google Gemini`, `Anthropic Claude`) with a custom prompt template and trigger prefix, saving `.txt` sidecar files + `metadata.jsonl` directly to disk.
- **100% Modular 5-Language Localization & Full-App Themes**:
  - Dedicated **`⚙️ Settings`** modal with 4 full-app themes (`Obsidian Dark`, `Midnight Navy`, `Carbon OLED`, `Daylight Studio` with high-contrast light-mode palette), 6 Accent Colors, Default Node State (`Expanded` / `Minimized` / `Auto Compact`), Training Animation Modes (`Full` / `Subtle` / `Off`), tailored 3D procedural **Reactive Node Canvas** visuals for all 33 nodes, and 100% modular JSON locales across `en/es/pt/zh/ru` covering UI, all 33 nodes, all 89 ports, and all 263 parameters.
- **Dedicated Workspace File Manager, Dataset Prompt Picker & File Preview Copy/Edit**:
  - Full-screen **`Files`** workspace manager (`WorkspaceFileManager.tsx`) with 3-pane layout: Quick Access sidebar, List/Grid Gallery explorer (search, sort, multi-select, move, copy/duplicate, inline rename, new folder/file, 16 MB chunked upload + auto-unzip, bulk delete), and Live Inspector (high-res image viewer with paired `.txt` caption editor, native video/audio players, text/JSON/YAML editor with `Copy` + `Ctrl+S` save, and direct file `Download`).
  - Added **1-click `Pick Prompt from Dataset`** inside the Validation Sampler (`test_prompts`) and **`Open in File Manager`** shortcut on every path field in `NodeInspector`.
  - Upgraded `WorkspaceFilePickerModal` text preview with `Copy` and `Download` buttons.
- **UX & Telemetry Polish + Local Qwen 3.5 9B**:
  - Added live **rolling `s/step`**, **`Elapsed`**, and **`ETA`** chips to `TelemetryDock`, always-visible GPU/VRAM monitor in `TopBar`, dynamic state feedback on the **`Validate`** button (`Checking...` / `Valid ✓` / `N Warn` / `N Issues`), fixed-dimension **Sample Timeline** lightbox (so `← Prev` / `Next →` never shift + arrow keys), and smart component breakdown (`DiT / Text Encoder / VAE / Adapter`) when validating local model folders.
  - Updated local VLM Critic / Auto-Captioner default provider from `Qwen 2.5 VL` to **`Qwen 3.5 9B`** (`local_qwen35_9b` / `Qwen/Qwen3.5-9B` / `qwen3.5:9b`, with `local_qwen25_vl` kept as backward-compatible alias).
  - Expanded standalone **MCP Server** to **21 tools** (adding `browse_workspace`, `list_dataset_prompts`, `read_text_file`, `write_text_file`, and `list_custom_modules`).
- **Cloud Workspace File Browser, 16 MB Chunked Uploader & Telemetry Export**:
  - Workspace File Picker (`📁`) on every path/dir/checkpoint field with **16 MB chunked uploads** (`/api/fs/upload-chunk`) bypassing RunPod/Cloudflare 100 MB proxy caps, plus Telemetry **Export (`CSV` / `JSON` / `SVG`)** and generous canvas zoom-out (`0.08–2.5`).
- **17 Curated Model & Multi-Ref Templates + GHCR CUDA 12.8 Docker CI Fix**:
  - Clean canonical templates for every supported model (`FLUX.2-Klein 4B/9B`, `MiniMax-H3-Image`, `MiniMax-H3-Image Multi-Ref & Edit`, `MiniMax-H3-Video Ref2VA/FL2VA`, `Qwen-Image`, `Qwen-Image-2.1 RGBA`, `MOSS-Image`, `LTX-Video-2B`, `Plato's Key`, `VLM Dataset Auto-Captioner`).
  - Freed runner disk space + `--no-cache` in `Dockerfile` and `.github/workflows/docker-publish.yml` so GHCR CUDA 12.8 Docker images build cleanly for RunPod & Vast.ai.
- **Workspace Disk & Models Manager + Shared Dependency Warnings**:
  - `GET /api/storage`, `DELETE /api/storage/file`, `POST /api/storage/delete-batch`, and `POST /api/storage/clear-cache`: groups workspace files by model family (`MiniMax-H3-Image`, `MiniMax-H3-Video`, `FLUX.2-Klein`, `LTX-Video`, etc.), flags shared Text Encoders/VAEs (`shared_with`), and offers `Keep Shared` vs `Delete All` confirmation.
- **Workflow Recipe Flyout, Scoped Checkpoints & Single Rolling Optimizer State**:
  - Slide-over **`Recipe`** flyout to view all workflow parameters grouped by stage with 1-click **Copy Discord/MD**, **YAML**, and **1-Line** summary.
  - TelemetryDock **`↓ Checkpoints`** defaults to artifacts from the active workflow (`This Workflow` / `All History` toggle), and trainers write a single atomic rolling `latest_optimizer_state.pt` per run instead of duplicating states at every step.
  - Template Gallery upgraded with **live text search** + **`All` / `Image` / `Video` / `Audio` / `Other`** category tabs, plus new **Clean Image LoRA (Minimal Starter)** and **Character LoRA + Face Identity Similarity** templates (15 validated templates total).
  - Collapsible **`Modular Blocks`** sidebar + 4-viewport Playwright responsive E2E test suite (`scripts/test_responsive_playwright.py`) and 55-test pre-launch `pytest` matrix.
- **Standalone LatentFlow MCP Server** (`python -m latentflow.mcp_server`, `docs/MCP_SERVER.md`):
  - 16 JSON-RPC 2.0 stdio tools allowing Claude Code, Cursor, Antigravity, Windsurf, and Codex to inspect nodes/architectures, validate graphs, **push workflows LIVE to the browser UI**, inspect storage & checkpoints, save mid-run checkpoints, upload ref images, start/stop/enqueue runs, and read SQLite telemetry.
- **Visual Node Catalog (31 Nodes, Unique Artwork + 3D Equipment Renders)**:
  - `Noise & Timestep Scheduler` (live interactive SVG PDF plot, High/Low/Balanced/2K Shift=3/Uniform/Custom Bimodal presets, custom formula `f(t)`, plugs into `TrainerEngineNode.noise_schedule`).
  - Expanded `LR Scheduler` (`constant`, `constant_with_warmup`, `cosine`, `cosine_with_restarts`, `linear`, `wsd`, `rex`, `custom_formula`).
  - `Trigger & Alert` (Web Audio browser sounds + Discord/Slack/HTTP webhooks with `once` / `max_n_times` / `always` + cooldown).
  - `Validation Sampler` (visual multi-ref uploader), `Data Preview / Probe`, and `Dataset Forge`.
- **TensorBoard-Style `TelemetryDock` & Diagnostics**:
  - Drag/wheel zoom, EMA smoothing, Raw toggle, Log₁₀ scale, Clip 98%, `X:Step` vs `X:Time`, `Loss / Grad / LR / PSNR / ms/step / VRAM / Temp °C / Power W`.
  - Optional **Block Activity / Gradient Heatmap** (`B00–B49`, OFF by default = 0 ms overhead, persisted in SQLite `block_grads_json`).
  - Optional **Predicted `x₀` Decode Preview** (3-column `Input/Guide | Target | Predicted x₀` lightbox + loss + timestep).
  - Live **Download / Preparation Phase Progress Bar** (`downloading` / `loading` / `calibrating` with MB/s + logs).
  - One-click **`Copy Logs`** and **`Copy Issue Report`** (Markdown diagnostic bundle with GPU, VRAM, RAM, peaks, and console logs).
- **Canvas UX & Deployment**:
  - `Alt + Click & Drag` shortcut to duplicate any node on the canvas.
  - VS Code-style `TabBar` (horizontal wheel scroll, bulk tab cleanup, no vertical scrollbar), locked node widths across refresh, full JSON Export/Import preserving all edges.
  - Linux (`scripts/install.sh`), Windows PowerShell (`scripts/install.ps1` / `start.ps1`), CUDA 12.8 `Dockerfile`, and GitHub Actions GHCR workflow keeping the latest 3 image tags.
