# LatentFlow — Documentation Index

> **Entry point for AI coding agents and developers.** Use this index to jump straight to the exact doc, subsystem, or code module you need.

---

## 1. Quick Start & Agent Onboarding
- **[README.md](../README.md)** — Simple setup guide for **Linux/WSL2**, **Windows (PowerShell)**, **Docker**, **RunPod**, and **Vast.ai**, plus supported models.
- **[AGENTS.md](../AGENTS.md)** — Mandatory AI/developer handoff guide: coding conventions, design principles (native training backends, no external trainers), pitfall checklist, and git/environment rules.

- [Advanced workflows](ADVANCED_WORKFLOWS.md) — language pretraining, tokenization, PPO, benchmark comparisons, adapters, neural controls, video and checkpoint grids.

## 2. Core Architecture & Internals
- [Model Atlas](./MODEL_ATLAS.md) — Inspect modules, observed connections and gradients, configure live capture and interpret resource usage.
- **[ARCHITECTURE.md](./ARCHITECTURE.md)** — End-to-end system map: FastAPI backend, Graph Compiler & Validator, SQLite WAL persistence (`database.py`), WebSocket telemetry, and React + ReactFlow frontend (`frontend/src/`).
- **[MODELS_AND_GUIDE_LATENTS.md](./MODELS_AND_GUIDE_LATENTS.md)** — Supported 2026 foundation models (`MiniMax-H3-Image`, `MiniMax-H3-Video Ref2VA/FL2VA`, `FLUX.2-Klein 9B/4B`, `Qwen-Image-2.1`, `MOSS-Image`, `LTX-2.5`), **Native Int8-ConvRot W8A8 engine**, and **Guide Latents** (`overlap` / `sidecar` RoPE, `h3_source_phase_v1`, `guide_keep_aspect`, `control_latent_only`).
- **[EXTENDING_NODES_AND_BACKENDS.md](./EXTENDING_NODES_AND_BACKENDS.md)** — Step-by-step playbook for adding new Nodes, new Architecture Contracts, new Native Training Backends, custom Loss formulas, and Workflow Templates.
- **[DEPLOYMENT_AND_RUNPOD.md](./DEPLOYMENT_AND_RUNPOD.md)** — Local install (Linux & Windows), Docker CUDA 12.8 image, GitHub Actions image builds for version tags (keeps latest 3 versions), model locations (read-only ComfyUI / A1111 / SwarmUI / Hugging Face cache folders), authentication, SQLite persistence, RunPod & Vast.ai deployment.
- **[MULTI_GPU.md](./MULTI_GPU.md)** — Native pure-PyTorch multi-GPU training (`pytorch_block_parallel` & `pytorch_data_parallel`), model support matrix, 2× NVIDIA A40 benchmarks, and setup guide.
- **[DATASETS.md](./DATASETS.md)** — Preparing training data: tasks (T2I, edit, T2V, FL2V, R2V, V2V, A2V), folder layouts, captions, resuming, and skipping targets during training.
- **[GROUNDED_SEGMENTATION.md](./GROUNDED_SEGMENTATION.md)** — Train an adapter so a VLM's grounding heads (Molmo-3) drive a frozen promptable segmenter (SAM 3.1), built from generic nodes.
- **[H3_LOCAL_RESIDUAL.md](./H3_LOCAL_RESIDUAL.md)** — MiniMax-H3 local residual / track-guided video training.
- **[ASSISTANT.md](./ASSISTANT.md)** — The in-app assistant: setup, tools, approvals, external MCP servers.
- **[NATIVE_MODELS.md](./NATIVE_MODELS.md)** — Native PyTorch model implementations, weight sources, LoRA format and verification status.
- **[MAGI2_LORA.md](./MAGI2_LORA.md)** — MAGI-2 LoRA from your own videos, with sound (template 54).
- **[MAGI2_DMD2.md](./MAGI2_DMD2.md)** — MAGI-2 few-step distillation (DMD2 template 59, plus 3-stage F1 4-step Phased-DMD2 + ODE Warm-Start + Video Critic GAN + Flow-GRPO templates 60 & 61).
- **[ENTROPACK_PLAN.md](./ENTROPACK_PLAN.md)** — EntroPack (`E8` lattice + `tile-rANS`) training integration (MAGI-2) and remaining generic quantization roadmap.
- **[MODEL_ARCHITECT.md](./MODEL_ARCHITECT.md)** — Modular pure-PyTorch **Model Architect** (from-scratch Image/Video/Audio/Omni AV DiT, LLM MoE, UNet, VAE, Clone Existing Architecture + `.safetensors` header inference, Live Visualizer & Coach, Side-by-Side Comparator, Euler Sampling & Standalone Export).
- **[NODES.md](./NODES.md)** — Every node with its ports, generated from the registry (`scripts/build_node_reference.py`).
- **[MCP_SERVER.md](./MCP_SERVER.md)** — Standalone MCP Server (`python -m latentflow.mcp_server`) allowing any AI tool (Claude Code, Cursor, Antigravity, Windsurf) to build workflows, push them LIVE to the browser UI, upload refs, run trainings, and inspect telemetry.

---

## 3. Direct Code Map (By Subsystem)

### Backend (`backend/latentflow/`)
| Area | Primary Files | Purpose |
| :--- | :--- | :--- |
| **HTTP & WebSocket API** | [`main.py`](../backend/latentflow/main.py) | FastAPI app, pre-flight validation, auth, `/api/train/*`, `/api/queue/*`, `/api/runs/*`, `/api/dataset/image` (WebP ≤768px), `/api/dataset/artifact`, `/api/validation/upload-ref`, `/ws/telemetry` |
| **Assistant** | [`assistant/`](../backend/latentflow/assistant/) (`mcp/`, `providers/`, `tools/`, `conversation/`), [`api/assistant.py`](../backend/latentflow/api/assistant.py) | Modular MCP client (HF MCP + HTTP/stdio), providers, tools, prompt, conversation loop with approvals |
| **Model tools** | [`engine/model_tools/`](../backend/latentflow/engine/model_tools/) | Quantize, extract, merge and resize LoRAs |
| **Model Architect** | [`architect/`](../backend/latentflow/architect/) (`blueprint.py`, `modules.py`, `presets.py`, `trainer.py`, `codegen.py`, `graph_inspect.py`) | Pure-PyTorch modular from-scratch model compiler (DiT/MMDiT/Omni AV/Audio 1D/MoE LLM/UNet/VAE), 11 cloneable presets + `.safetensors` header inference, Euler ODE sampling, live `/api/architect/inspect` & `/api/architect/presets`, standalone export |
| **SQLite Persistence** | [`core/database.py`](../backend/latentflow/core/database.py) | WAL-mode SQLite: `runs` (graph, metrics, samples, target, per-node, logs), `run_metrics` (with `sample_name`, `sample_path`, `gpu_temp`, `gpu_power`, `block_grads_json`), `workspaces`, `app_config` |
| **Graph Compiler** | [`core/compiler.py`](../backend/latentflow/core/compiler.py), [`core/node_validator.py`](../backend/latentflow/core/node_validator.py) | Topological sort, port type checking, **blocking** direct VAE/TextEncoder/DiT tensor mismatch validation (bypassed cleanly by `TensorAdapterNode`), local path resolution |
| **Architecture Contracts** | [`core/arch_specs.py`](../backend/latentflow/core/arch_specs.py) | Canonical tensor specs + fuzzy alias resolvers for all supported native model families |
| **API Routers & Environments** | [`api/`](../backend/latentflow/api/) (`model_locations.py`, `model_files.py`, `node_history.py`, `dataset_media.py`, `workspace_downloads.py`, `workspace_archives.py`), [`environments/`](../backend/latentflow/environments/) | Modular REST endpoints and interactive agent environments (`ForageArena`) |
| **Control-Flow Engine** | [`training/conditions.py`](../backend/latentflow/training/conditions.py), [`training/control_flow.py`](../backend/latentflow/training/control_flow.py), [`nodes/control_flow.py`](../backend/latentflow/nodes/control_flow.py) | Conditional `If` routing (`dataset_switch`, `noise_schedule_switch`, `loss_gate`, `training_guard`) with 0 ms overhead when unwired |
| **Node Catalog** | [`nodes/`](../backend/latentflow/nodes/), [`execution/`](../backend/latentflow/execution/) | Node specs and, separately, what each node does when run |
| **Image operations** | [`transforms/`](../backend/latentflow/transforms/) | One file per family; registering an operation creates its node |
| **Dataset / caption nodes** | [`streams/`](../backend/latentflow/streams/) | Operations on item lists, registered the same way |
| **Native models** | [`models/`](../backend/latentflow/models/) (`flux2_native`, `qwen_image21`, `qwen3_vl`, `vision`, `face`, `common`) | Native PyTorch networks and weight loading |
| **Training** | [`training/`](../backend/latentflow/training/) (`trainer.py`, `backends/`, `aux_losses/`, `memory/`, `node_history.py`) | Model independent loop, one backend per family |
| **VLM** | [`vlm/`](../backend/latentflow/vlm/) | Native or remote captioning and scoring |
| **Fused optimizers** | [`engine/fused_optimizers/`](../backend/latentflow/engine/fused_optimizers/) | Automagic v2 / v3 / v4 |
| **Model Plugin Registry** | [`models/plugin_registry.py`](../backend/latentflow/models/plugin_registry.py) | Declarative `ModelPluginSpec` + `register_model_plugin()` — auto-syncs `DIT_SPECS` and `runner.py` dispatch so new models plug into the core in ~15 lines |
| **H3 Self Binding** | [Pilot guide](./H3_SELF_BINDING.md) | Natural to structured instruction alignment within one frozen encoder. |
| **H3 Spatial Key** | [Guide](./H3_SPATIAL_KEY.md), [`models/common/spatial_key.py`](../backend/latentflow/models/common/spatial_key.py) | Middle blocks on merged tokens, and a small key that restores the lost detail (experimental). |
| **H3 Detail Repair** | [Guide](./H3_DETAIL_REPAIR.md), [`engine/detail_melt.py`](../backend/latentflow/engine/detail_melt.py) | Pairs of sharp clips and copies with melted detail, and a LoRA that repairs them (experimental). |
| **H3 Patch Plan** | [Guide](./H3_PATCH_PLAN.md), [`models/minimax_h3/video_patches.py`](../backend/latentflow/models/minimax_h3/video_patches.py) | Fewer, larger video tokens per noise level (experimental) and Distill from Base. |
| **Plato's Key Engine** | [`engine/platos_key_engine.py`](../backend/latentflow/engine/platos_key_engine.py) | Closed-form Orthogonal Procrustes (SVD) / Ridge / Ridge-Norm alignment between any Donor & Target LLM/VLM/Text Encoder + optional PK-LoRA; exports `platos_key_v1` `.safetensors` |
| **Training Runner & Alerts** | [`engine/runner.py`](../backend/latentflow/engine/runner.py), [`engine/lr_schedule.py`](../backend/latentflow/engine/lr_schedule.py), [`engine/alerts.py`](../backend/latentflow/engine/alerts.py), [`engine/dataset_stream.py`](../backend/latentflow/engine/dataset_stream.py), [`engine/dataset_forge.py`](../backend/latentflow/engine/dataset_forge.py) | Async queue, modular LR schedules (`constant`/`cosine`/`wsd`/`rex`/`custom_formula`), `AlertEngine` (sound + Discord/Slack/HTTP webhooks with `once`/`max_n_times`/`always` + cooldown), live dataset streaming, Dataset Forge disk export |

### Frontend (`frontend/src/`)
| Area | Primary Files | Purpose |
| :--- | :--- | :--- |
| **App Shell, Auth & Flow** | [`App.tsx`](../frontend/src/App.tsx), [`components/AnimatedEdge.tsx`](../frontend/src/components/AnimatedEdge.tsx), [`components/TabBar.tsx`](../frontend/src/components/TabBar.tsx) | Auth-gated bootstrap, live workflow context tags, stage-accurate DAG light-packet animation, Export/Import JSON (`updateNodeInternals`), VS Code-style `TabBar` with bulk tab cleanup |
| **Visual Nodes & Inspector** | [`components/CustomNode.tsx`](../frontend/src/components/CustomNode.tsx), [`components/NodeArtwork.tsx`](../frontend/src/components/NodeArtwork.tsx), [`components/NodeInspector.tsx`](../frontend/src/components/NodeInspector.tsx), [`components/NoiseDistributionPlot.tsx`](../frontend/src/components/NoiseDistributionPlot.tsx) | Dedicated SVG node artworks + reactive canvas animations (`ReactiveNodeExtraArt.ts`), locked `276px` width (no F5 stretch), multi-ref `DatasetLoader` preview (`Both/Target/Guide/Off`), Visual Multi-Ref Uploader for `ValidationSampler`, live SVG PDF plot for `NoiseSchedulerNode` |
| **Telemetry & Queue** | [`components/TelemetryDock.tsx`](../frontend/src/components/TelemetryDock.tsx), [`components/QueuePopover.tsx`](../frontend/src/components/QueuePopover.tsx), [`components/TemplateGallery.tsx`](../frontend/src/components/TemplateGallery.tsx) | TensorBoard-style interactive chart (drag/wheel zoom, EMA, Log₁₀, X:Step/Time, GPU temp/power, WebP Artifact Lightbox), newest-first scrollable Validation Samples timeline (`Last 6/12/All`), live server Queue + SQLite History |

### CI/CD, Scripts & Tests
- **GitHub Actions Docker CI**: [`.github/workflows/docker-publish.yml`](../.github/workflows/docker-publish.yml) (builds & pushes CUDA 12.8 image to GHCR, automatically prunes old images keeping the latest 3).
- **Installers**: [`scripts/install.sh`](../scripts/install.sh) (Linux/WSL2), [`scripts/install.ps1`](../scripts/install.ps1) & [`scripts/start.ps1`](../scripts/start.ps1) (Windows PowerShell).
- **Tests**: [`backend/tests/`](../backend/tests/) (pytest); `scripts/verify_*.py` compare native models with references on a GPU.
- **Container**: [`Dockerfile`](../Dockerfile) & [`docker-compose.yml`](../docker-compose.yml).

- [Reporting a problem](./REPORTING_ISSUES.md): which issue form to use and how to get the Issue Report.
