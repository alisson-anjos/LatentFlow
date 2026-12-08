# LatentFlow Roadmap

> **Status:** Work in progress. Documentation is in English; the UI has five languages.

## Working today
- [x] Single-port FastAPI + ReactFlow + SQLite studio with optional authentication
- [x] Visual node editor with tensor-contract validation, templates, saved workflows and queue
- [x] Dataset loading, image / dataset / caption operation nodes, export
- [x] Native pure PyTorch training: FLUX.2 Klein 4B and 9B, Qwen-Image 2.1, MOSS-Image, MiniMax-H3 (Image + Video), LTX-2.5, Z-Image / Z-Image-Turbo, Ideogram 4 (LoRA, DoRA, LyCORIS, edit references)
- [x] Perceptual, face and mixed losses; quantization, DynamicVRAM async CUDA-stream block swapping (`stream_module`), and Automagic optimizers
- [x] Native Qwen3-VL captioning and curation
- [x] Per node training history, step samples in the loss chart
- [x] **Model Architect (From-Scratch Visual Builder):** 8 modular pure-PyTorch nodes (`arch_clone`, `arch_input_stem`, `arch_block_stack`, `arch_output_head`, `arch_compile`, `arch_train_scratch`, `arch_sample`, `arch_export`), 11 cloneable modern architectures + zero-VRAM `.safetensors` header inference, Omni Video+Audio DiT, Live Visualizer + Coach + Side-by-Side Comparator, and 4 base templates (36–39)

## Next, to make every shipped workflow functional
- [x] Qwen-Image 2.1 reference edit sampling reviewed on photographs
- [ ] MiniMax-H3 Image, Video Ref2VA and FL2VA (templates 01, 07, 09, 10, 15; reference: modelscope/DiffSynth-Studio, Apache-2.0)
- [x] MOSS-Image (template 12)
- [x] MiniMax-H3-Image (templates 01, 07, 15)
- [x] MiniMax-H3 Video FL2VA, Ref2VA and guide latents (templates 10, 09)
- [ ] Verify H3 video sampling
- [x] Flow-GRPO with a vision language model judge (template 02)
- [ ] DPO / ReFL / DDPO objectives
- [x] LTX-2.5 training (template 05)
- [ ] LTX-2.5 video and audio decoders for samples
- [ ] Slider LoRAs for every model (text direction and image pair modes)
- [x] LyCORIS adapters: LoHa, LoKr, GLoRA, diagonal OFT, full difference, DoRA variants
- [ ] LyCORIS remaining: IA3 (no ComfyUI loader), BOFT, norm layers, Tucker for convolutions; model tools (merge, extract, resize) for these files
- [x] Plato's Key in pure PyTorch (template 14)

## Before opening the repository
- [x] Remove the old simulated trainers
- [x] LICENSE (MIT)
- [ ] Change any deployment that still uses a default password found in git history
- [ ] Translate the new nodes
- [ ] Facial detectors other than the face mesh, DreamSim perceptual backbone
- [ ] Split the largest files (`App.tsx`, `main.py`, `engine/optimizers.py`)

## Later: beyond image and video diffusion
Once the current workflows are fully functional:
- [ ] VLM training (captioning / grounding fine-tuning)
- [ ] LLM training
- [ ] Upscaler / restoration training
- [ ] Further model types

Design rule: data nodes (transforms, captions, dataset operations) stay independent of any model family.

## Requested, not started

- **Generate Images node (experimental):** make dataset images from prompts, with an image API (OpenAI first), local
  FLUX.2 / Qwen-Image with or without a LoRA, or a ComfyUI server through its API or MCP. Prompts from a list, file or
  language model; captions saved beside each image; reference/result pairs for edit training; limits, cost estimate
  before running, resume, and the VLM dataset filter after it. Check each provider's terms for training use.
  Where a provider offers image models, the person picks which one, from the provider's own list (separate from the
  chat model), in the node and in the assistant.
- **Assistant, next steps:** diagrams from real data, image generation when the model offers it (labelled as generated).
- **Speed and memory:** selectable attention (optional accelerators for sampling first), regional `torch.compile`,
  finer block swap and checkpointing, experimental INT8 and sparse attention, multi GPU training.
- **Lab features:** comparing runs, controlled sweeps, base versus LoRA sample grids, slider LoRAs.
- **Translations** of everything added recently.
- **Qwen3.5 as the local vision language model** (captioner, curator, reward judge, assistant) with a choice of size
  (0.8B to 9B), including single file int8 checkpoints; today only its text side exists (MOSS-Image), so the local
  default is Qwen3-VL.
- **LoRAs checked in ComfyUI:** load a LoRA trained here (and the quantized, extracted and merged files of the model
  tools) in ComfyUI and compare pictures with and without it, per model family.
- **VLM / LLM inference through transformers (optional backend):** captioner, curator, reward judge and the local
  assistant can run any model transformers supports (Qwen3.5 sizes included), isolated from training; see the rule in
  `AGENTS.md`. The native PyTorch implementations stay as an option beside it.
- **Building blocks and macros:** a menu of partial workflows added to the current canvas (the data part, the core of an
  image training, of a video training, a sampler with metrics), so a beginner does not have to know which nodes to place;
  later, select nodes and save them as your own block (a macro). Templates stay the way to start a whole workflow.
- **Multi-model cascade training (shared dataset):** allow a single workflow to fan out from one `dataset_loader` (plus
  optional VLM captioning/curation) into multiple sequential `trainer_engine` stages for different backbones (e.g.
  Z-Image → Ideogram 4 → FLUX.2-Klein) or hyperparameter sweeps. Partition the graph into per-trainer subgraphs, run
  shared data prep once, isolate each stage in its own subprocess for guaranteed 100% VRAM/RAM release between models,
  reuse compatible disk latent/text caches across stages (with optional per-stage cache cleanup), support per-stage
  resume, and optionally schedule independent branches across multiple GPUs.
- **Additional native model families (pure PyTorch, zero `diffusers`):** Anima, Krea 2, and FLUX.3.
