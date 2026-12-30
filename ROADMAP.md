# LatentFlow Roadmap

> **Status:** Work in progress. Documentation is in English; the UI has five languages.

## Working today
- [x] Single-port FastAPI + ReactFlow + SQLite studio with optional authentication
- [x] Visual node editor with tensor-contract validation, templates, saved workflows and queue
- [x] Dataset loading, image / dataset / caption operation nodes, export
- [x] Native pure PyTorch training: FLUX.2 Klein 4B and 9B, Qwen-Image 2.1, MOSS-Image, MiniMax-H3 (Image + Video), LTX-2.5, MAGI-2 (W4A8 / EntroPack), Z-Image / Z-Image-Turbo, Ideogram 4 / 4.6 dev (LoRA, DoRA, LyCORIS, edit references)
- [x] Native pure-PyTorch Multi-GPU training (`pytorch_block_parallel` and `pytorch_data_parallel`), verified on 2× NVIDIA A40 across 6 model families
- [x] Dynamic training control-flow nodes (`dataset_switch`, `noise_schedule_switch`, `loss_gate`, `training_guard`), lazy `first_use` dataset encoding, portable encode cache, optional references, Model Locations, Model Atlas, and Free VRAM
- [x] Agent World Models (JEPA), Environments (`ForageArena`), Rollouts/DAgger & closed-loop PPO (templates 44–46), plus VLM-grounded Referring Segmentation (template 43)
- [x] Optional isolated `transformers` inference backend for VLM / LLM (including Qwen3.5 & Qwen4-35B-A3B W4A8 with DynamicVRAM)
- [x] Perceptual, face and mixed losses; quantization, DynamicVRAM async CUDA-stream block swapping (`stream_module`), and Automagic optimizers
- [x] Native Qwen3-VL captioning and curation
- [x] Per node training history, step samples in the loss chart
- [x] **Model Architect (From-Scratch Visual Builder):** 8 modular pure-PyTorch nodes (`arch_clone`, `arch_input_stem`, `arch_block_stack`, `arch_output_head`, `arch_compile`, `arch_train_scratch`, `arch_sample`, `arch_export`), 16 cloneable modern architectures + zero-VRAM `.safetensors` header inference, Omni Video+Audio DiT, Live Visualizer + Coach + Side-by-Side Comparator, and 4 base templates (36–39)

## Implemented locally, pending broader verification

- Inspectors support a side panel or modal. Test tooltips, diagnostics and history deletion in both. Template 47 combines curriculum switching, loss gating and a guard.
- Video preprocessing supports scene cuts, motion filtering, audio operations, references, face tracking, temporal augmentation and MP4 export. Verify aligned guides, speech isolation and audio timing on real H3 and LTX jobs.
- Validation and prior preservation have native diffusion paths. Check validation-driven stopping on long training runs.
- Language workflows include data formatting, packing, supervised LoRA, DPO, SimPO, ORPO, generation, answer verification and evaluation. Small local model tests cover the CPU path. Verify multimodal processors, NF4 and the external llama.cpp GGUF conversion with representative weights.
- ONNX depth, pose and flow controls and XYZ LoRA grids are implemented. Verify export compatibility and generated maps. Automatic aligned guide generation remains open.

## Next, to make every shipped workflow functional
- [x] Qwen-Image 2.1 reference edit sampling reviewed on photographs
- [x] MOSS-Image (template 12)
- [x] MiniMax-H3-Image (templates 01, 07, 15)
- [x] MiniMax-H3 Video FL2VA, Ref2VA and guide latents (templates 10, 09)
- [ ] Verify H3 video sampling
- [x] Flow-GRPO with a vision language model judge (template 02)
- [ ] Diffusion DPO / ReFL / DDPO objectives
- [x] LTX-2.5 training (template 05)
- [ ] LTX-2.5 video and audio decoders for samples
- [ ] Slider LoRAs for every model (text direction and image pair modes)
- [x] LyCORIS adapters: LoHa, LoKr, GLoRA, diagonal OFT, full difference, DoRA variants, IA3 (no ComfyUI loader), BOFT
- [ ] LyCORIS remaining: norm layers, Tucker for convolutions; model tools (merge, extract, resize) for these files
- [x] Plato's Key in pure PyTorch (template 14)

## Before opening the repository
- [x] Gate simulated runs behind explicit simulation mode (no weights)
- [x] LICENSE (MIT)
- [ ] Change any deployment that still uses a default password found in git history
- [x] Translate registered node names, descriptions, ports, parameter labels and parameter tooltips
- [ ] Audit remaining menu text, option help, execution errors and logs in all five locales
- [ ] Facial detectors other than the face mesh, DreamSim perceptual backbone
- [ ] Split the largest files (`App.tsx`, `main.py`, `engine/optimizers.py`)

## Later: beyond image and video diffusion
Once the current workflows are fully functional:
- [ ] VLM training (captioning / grounding fine-tuning)
- [ ] Verify KTO, GRPO, FP8 storage, base KL and router loss with real models. Add fused loss and external teacher distillation.
- [ ] Upscaler / restoration training
- [ ] Further model types

Design rule: data nodes (transforms, captions, dataset operations) stay independent of any model family.

## Further work

- **Generate Images node (experimental):** make dataset images from prompts, with an image API (OpenAI first), local
  FLUX.2 / Qwen-Image with or without a LoRA, or a ComfyUI server through its API or MCP. Prompts from a list, file or
  language model; captions saved beside each image; reference/result pairs for edit training; limits, cost estimate
  before running, resume, and the VLM dataset filter after it. Check each provider's terms for training use.
  Where a provider offers image models, the person picks which one, from the provider's own list (separate from the
  chat model), in the node and in the assistant.
- **Assistant, next steps:** diagrams from real data, image generation when the model offers it (labelled as generated).
- **Speed and memory:** benchmark existing attention backends and regional `torch.compile`,
  finer block swap and checkpointing, experimental INT8 and sparse attention, 3–8 GPU & RTX 5090 multi-GPU verification.
- **EntroPack (`E8` lattice + `tile-rANS`) quantization:** MAGI-2 LoRA/Distill training & templates `56–58` are **live** (`models/common/entropack.py`); generic `quantize.py` + `comfy_files.py` integration remains planned. See [docs/ENTROPACK_PLAN.md](docs/ENTROPACK_PLAN.md).
- **Lab features:** comparing runs, controlled sweeps, base versus LoRA sample grids, slider LoRAs.
- **Native pure-PyTorch Qwen3.5 VLM** (optional `transformers` backend already supports Qwen3.5 / Qwen4-35B-A3B; native single-file int8 VLM remains future work).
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
