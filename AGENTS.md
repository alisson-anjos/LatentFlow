# LatentFlow — AI & Developer Onboarding Guide (`AGENTS.md`)

> **Documentation Index:** Start at **[docs/INDEX.md](docs/INDEX.md)** for direct links to every subsystem, architecture spec, model/Guide-Latents doc, extension guide, and RunPod deployment playbook.
> **Read this first** before modifying or extending LatentFlow. This file captures the full architecture, conventions, invariants, and workflows so any AI agent or engineer can pick up cleanly without guessing.

---

## 1. Mission & Core Philosophy
**LatentFlow** is a 100% standalone, modular, node-based visual training & dataset-forge studio for generative AI (image, video, audio and experimental language workflows).
- **PyTorch first: our own clean, modular, optimized code, as few wrappers as possible** — inspired by best practices from *Musubi/Akendo*, *diffusion-pipe*, and *ai-toolkit* (async block-swap, disk latent caching, W8A8 `torch._int_mm` ConvRot8, Guide Latents + Reference RoPE), with **zero runtime dependency on external trainers**.
- **Trainable Architecture Lab**: Any trainable module placed in the DAG (`LoRA / DoRA / LoKr`, `Full Fine-Tune`, `Tensor Adapter / Projection`, differentiable `VAE Decoder` + perceptual/facial losses) is registered into the graph optimizer and exported as `.safetensors`.
- **Single-port deployment**: FastAPI serves REST API, WebSocket telemetry (`/ws/telemetry`), and the built React frontend (`frontend/dist`) on **port `8000`**, making local, Docker, RunPod, and Vast.ai deployments identical.

---

## 2. Repository Layout
```
backend/latentflow/
├── main.py, api/            # FastAPI app; one router module per area under api/
├── core/                    # types, registry, compiler, database, auth, node_history, hf_auth, availability
├── nodes/                   # node specs (@register_node); transforms.py and streams.py register automatically
├── execution/               # what a node does when run ("Run Up To"), one module per area
├── transforms/              # image operations: base + one file per family
├── streams/                 # dataset, caption, video, sheet and generator nodes
├── models/
│   ├── common/              # LoRA / DoRA, weight loading, downloads, shared layers
│   ├── flux2_native/        # FLUX.2 Klein
│   ├── qwen_image21/        # Qwen-Image 2.1
│   ├── qwen3_vl/            # Qwen3-VL (captioner, curator, Qwen-Image text encoder)
│   ├── vision/, face/       # perceptual backbones; face detector, mesh, blendshapes
│   └── plugin_registry.py   # model plugins and `training_ready`
├── training/                # trainer, config, data, backends/, aux_losses/, memory/, telemetry
├── vlm/                     # native or remote vision language model sessions
├── assistant/               # in-app assistant: providers/, tools/, prompt/, conversation/ (docs/ASSISTANT.md)
└── engine/                  # data pipeline, runner, optimizers (fused_optimizers/), alerts, trackers
frontend/src/                # React + ReactFlow; components/, i18n/ (en, pt, es, ru, zh), lib/
templates/                   # workflow templates      docs/   # see docs/INDEX.md and docs/NODES.md
scripts/                     # installers, verify_*.py (GPU parity), build_node_reference.py
workspace/                   # local data, gitignored
```

### Adding things
- **Image operation:** a class in `transforms/<family>.py` decorated with `@image_op`. Node, parameters and executor follow.
- **Dataset / caption node:** a class in `streams/<family>.py` decorated with `@stream_node`.
- **Auxiliary loss:** a module in `training/aux_losses/` and an entry in `stack.LOSS_NODES`.
- **Model family:** `models/<family>/`, a backend in `training/backends/`, an entry in `FAMILIES`; set
  `training_ready=True` only after parity and a real training run (record it in `docs/NATIVE_MODELS.md`).

---

## 3. Non-Negotiable Rules & Invariants
- **Training is pure PyTorch, always.** Models and training code are our own (`models/<family>/`, `training/`). See [docs/NATIVE_MODELS.md](docs/NATIVE_MODELS.md).
- **`diffusers` and `peft` are never used**, for training or for running a model.
- **`transformers` only to run language and vision language models**, and only when porting one natively is not worth it: an optional, isolated backend, loaded lazily, never imported by training code, never a required dependency, `trust_remote_code` off. Native PyTorch comes first. The optional backend is `vlm/transformers_backend.py`, listed in `TRANSFORMERS_ALLOWED` (`tests/test_no_external_model_libraries.py`).
0. **Never fake results.** Do not report metrics, shapes, checkpoints or "completed" training that was not really computed. Enable `ModelPluginSpec.training_ready` only after verifying that the dataset changes the learned weights and the exported LoRA changes model output.
1. **UI Language**: English is the default; every new interface string needs all of `en`, `pt`, `es`, `ru`, `zh` in `frontend/src/i18n/locales/`. Repository text (docs, comments) is English.
2. **Public Repo & No Secrets**: Never commit API keys, passwords, or `.env` files. Secrets live in SQLite `app_config` (masked on GET) or environment variables.
3. **Local development is authorized.** Builds, tests, training and running the Studio may run on the maintainer's local machine without a separate confirmation for local execution. A cloud GPU pod is optional.
4. **SQLite Crash Recovery Only on Startup**: `init_db()` is purely idempotent (`CREATE TABLE IF NOT EXISTS` + additive `ALTER TABLE`). `recover_interrupted_runs()` MUST only be called once at FastAPI startup in `main.py` — NEVER inside `start()` or `enqueue()`.
5. **Pre-Flight Validation**: `/api/train/start` and `/api/queue/enqueue` MUST block missing/empty local datasets and missing local model checkpoints with `400 Bad Request` (unless `allow_synthetic_demo=True`).
6. **Auth Gating in Frontend**: `App.tsx` MUST wait for `authChecked` (`/api/auth/status`) before calling any protected `/api/*` endpoint, and always verify `r.ok` + `Array.isArray(...)` so `401` responses never crash React.
7. **Node Resize & Handle Alignment**:
   - Handles sit 50/50 on the card border (`left: -13` / `right: -13`): **Diamond `◆` = Required**, **Hollow Circle `○` = Optional**, **Filled Circle `●` = Output**.
   - Never use `h-full` on `CustomNode` outer div (causes overflow when resized shorter than content); always use `min-h-full h-auto` + `useUpdateNodeInternals()` in `NodeResizer`'s `onResize`/`onResizeEnd`.
8. **Everything Non-Essential MUST Be Optional (0 ms Overhead by Default)**:
   - Extra diagnostics/previews (`decode_step_preview=False`, `preview_decoder="fast_latent_proj"` with no VAE required, `track_block_grads=False`, optional `noise_schedule` port on `TrainerEngineNode`) MUST default to OFF/zero-overhead so production training runs at full speed unless the trainer opts in.
9. **Plug-and-Play Model Extensibility (`ModelPluginRegistry`)**:
   - NEVER hardcode `if "my_model" in arch:` inside `runner.py` or `compiler.py`. Register every new model via `register_model_plugin(ModelPluginSpec(...))` in `backend/latentflow/models/plugin_registry.py` so `DIT_SPECS`, tensor-contract validation, `LR Scheduler`, `Noise & Timestep Scheduler`, `Loss Parser`, `Alerts`, `Block Heatmap`, and `SQLite` adapt automatically.
10. **Two Distinct Schedulers**:
   - `lr_scheduler` (`LR Scheduler`): controls Learning Rate over steps (`constant`, `constant_with_warmup`, `cosine`, `cosine_with_restarts`, `linear`, `wsd`, `rex`, `custom_formula`), wired via `engine/lr_schedule.py`.
   - `noise_scheduler` (`Noise & Timestep Scheduler`): controls Flow Matching / Diffusion timestep sampling $t \in [0, 1]$ (`Balanced`, `High Noise`, `Low Noise`, `2K Shift=3`, `Uniform`, `Custom Bimodal`, `custom_formula`) and plugs into `TrainerEngineNode`'s optional `noise_schedule` input port.
11. **Plato's Key & Text/VLM Modalities**:
   - `GraphPayload.modality` and `DatasetLoaderNode.modality` support `image`, `video`, `mixed`, `text`, and `vlm_image_text`.
   - `PlatosKeyNode` (`type="platos_key"`) + `engine/platos_key_engine.py` align any Donor → Target `LLM / VLM / Text Encoder` (`procrustes`, `ridge`, `ridge_norm`, `procrustes_pk_lora`) and export `platos_key_v1` `.safetensors` (`R`, `scale`, `donor_mean`, `target_mean`) compatible with `ComfyUI-H3-Text-Encoders`.
12. **Analyse the Impact of Every Change: Never Break What Already Works**:
   - Everything is modular and shared: a reader, a node, a port type, a template or a helper is used by other nodes, models, templates, saved workflows, files already written and the assistant's tools. Before changing one, find every caller (`grep` the name, the node `type`, the param name, the file format) and decide what each one needs.
   - When a change would alter what an existing caller gets, treat the new case separately instead: a new option, a new format branch, a new optional parameter with the old behaviour as its default, or a type the old path never receives. Old saved workflows, templates, checkpoints, caches and converted files must keep loading and producing the same result.
   - Prefer generic implementations that work for any model (any tensor names, shapes, shard layouts) over code for one model, but keep the model-specific paths that already work untouched.
   - Prove it: run the tests of every module the change touches, not only the new ones, and add a test for the old behaviour whenever the change goes near it. Report what was checked and what was not.

---

## 4. Daily Dev & Verification Commands
```bash
# Backend unit & E2E tests (uses isolated temp SQLite DB via tests/conftest.py)
(cd backend && .venv/bin/pytest -v)

# Frontend TypeScript check + production bundle
(cd frontend && npm run build)

# Run single-port studio locally
bash scripts/start.sh

# Run with optional Cloud Pod authentication enabled
bash scripts/start_pod.sh

# Build batteries-included CUDA 12.8 Docker image
docker build -t latentflow:latest .
```

---

## 5. How to Extend LatentFlow
- **Add a new Node** (two small pieces, no runner edits):
  1. *Spec*: subclass `BaseNode` with `@register_node` in `backend/latentflow/nodes/`. The palette, inspector and compiler pick it up automatically.
  2. *Behaviour*: add an `@executor("node_type")` function in the matching module of `backend/latentflow/execution/nodes/`. Keep reusable logic in `engine/` as pure functions; the executor only adapts it to the graph.
  `tests/test_execution.py` fails if a node has neither an executor nor an entry in its `PENDING` list.
- **Add a new Model Architecture**: see "Adding things" above. In short: tensor contract in `core/arch_specs.py`, plugin in `models/plugin_registry.py`, native PyTorch in `models/<family>/`, a backend in `training/backends/` listed in `FAMILIES`, a template in `templates/` (validated by the tests), and a parity check plus a real run recorded in `docs/NATIVE_MODELS.md`.
- **Add an assistant tool**: a `Tool` in the matching module of `assistant/tools/`; mark it `action=True` if it changes anything and give it a `check` so a call that cannot work never reaches the person.

---

## 6. Mandatory Unified Training, Telemetry, Validation & Output Contract
**NEVER build isolated training loops, custom telemetry formats, or bespoke UI panels when LatentFlow already has shared infrastructure.** Any new training mode, trainer node (like `arch_train_scratch`), or sampling node (like `arch_sample`) **MUST reuse and emit the exact same platform contracts** so the entire Studio works identically across LoRA, Full Fine-Tuning, RL, Plato's Key, and From-Scratch Model Architect:

1. **Live Telemetry (`step_metrics`) & SQLite Persistence:**
   - Emit `{"type": "step_metrics", ...}` via `ctx.emit(...)` (for graph executors — `execution/live.py:LiveGraph.event()` automatically persists to `session.metrics`, `db_insert_metric`, and `db_update_run_progress`) or `trainer.py:_report_step`.
   - Include: `step`, `max_steps`, `loss`, `grad_norm`, `lr`, `psnr`, `vram_mb`, `step_ms`, `block_grads` (per-block L2 gradient norms for the **Blocks** heatmap), `gpu_state()` (`gpu_temp`, `gpu_power`, `gpu_util`), `loss_breakdown`, `sample_name`, `sample_path`, and `per_node`.
2. **Validation Samples, Live Node Pulse & Multi-Ref Previews (`sample_preview` + `node_pulse`):**
   - Emit `{"type": "sample_preview", "step", "image", "input_image", "ref_images", "loss", "prompt", "sample_name", "sample_path"}` so periodic & on-demand previews appear automatically in the Telemetry Dock **Validation Samples** gallery and side-by-side **Lightbox** (showing all reference inputs alongside the generated output).
   - Emit `{"type": "node_pulse", "node_id": ...}` as execution transitions across stages (e.g. `Train` → `Sampler` during Euler sampling → `VAE Decoder` during RGB decode → back to `Train`) so the canvas always animates the exact active node.
   - Use `training/stages.py:StageReporter` for this: call `enter(stage, step)` **immediately before** each real computation (load data, encode text/image, adapter, forward, loss, backward, optimize, validate, checkpoint), from the worker thread that runs it. When a new node type does work in a stage, add it to `STAGES` so its node pulses. Report the measured per-node time from `drain()` in `per_node`. A training path that emits only `step_metrics` leaves the canvas still while it trains, which counts as a bug.
   - `loss_breakdown` maps each term to `{"label", "color", "raw", "weight", "weighted"}` (see `runner.py:_compute_loss_breakdown`), never to bare numbers. Validation-only events still carry the standard numeric fields (`loss`, `lr`, `grad_norm`, `step_ms`, `vram_mb`), because the Telemetry Dock formats them on every event and a missing one blanks the whole canvas.
   - Reuse the existing **Validation Samples + Multi-Ref Uploader / File Manager Picker** in `frontend/src/components/NodeInspector.tsx` (`validation_samples`, `test_prompts`, `control_input_paths`) rather than inventing new text fields.
3. **Optimizers & Multi-GPU:**
   - Always delegate optimizer creation to `latentflow.engine.optimizers.build_optimizer(...)` so `AdamW`, `AdamW8bit`, `Muon`, `CAME`, `Lion8bit`, `Adafactor`, `Prodigy`, and `Automagic2/3/4` work everywhere.
   - Expose Multi-GPU strategies (`single`, `block_parallel`, `data_parallel`) consistently.
4. **Output Paths & Caching:**
   - Always resolve relative output paths against `ctx.workspace.parent` (project root `workspace/`), NEVER against `cwd` (`backend/`), matching `training/config.py`.
   - Reuse disk caching (`workspace/cache/`) for expensive pre-encoding (VAE latents, guides, text embeddings).
5. **Zero External Model Libraries:**
   - NEVER import `diffusers` or `peft` inside `backend/latentflow/`. Always verify with `pytest tests/test_no_external_model_libraries.py`.
6. **Every New Node Has Its Own Artwork and Live Animation (Mandatory):**
   - A new node type is not finished until it has its own static icon in `frontend/src/components/NodeArtwork.tsx`, with its type added to the fallback exclusion list there, and its own canvas animation in `frontend/src/components/ReactiveNodeCanvas.tsx` or `ReactiveNodeExtraArt.ts`. The animation is a visual metaphor of what the node does, speeds up on `node_pulse` (`energy`) and stays quiet when idle. The generic wireframe diamond is only for third-party plugin nodes.
   - Animations are illustrations only: never draw numbers or labels that look like measured values (loss, IoU, accuracy) unless they come from real telemetry.
   - Check it in the running studio (Playwright or a browser): the node shows its art, pulses while its stage runs, and the page has no console errors after a reload during a live run.


## Current workflow and regression guide

- Follow `streams/video.py`, `engine/video.py` and `engine/data_pipeline.py` for video operations. Keep source timing, frame offsets, audio windows, guide transforms and cache keys consistent. Exercise trimmed input and non-default FPS with FFmpeg.
- Check `training/validation.py` and `training/control_flow.py` when changing the trainer. Keep validation examples out of optimizer batches. Template 47 exercises the switch, mixer and guard wiring.
- Language node specs live in `nodes/language.py`, handlers in `execution/nodes/language.py`, and training/metrics helpers in `training/language.py`, `training/corpus.py`, `training/language_metrics.py`, and `training/language_ppo.py`. Reusable Model Architect assembly lives in `architect/assembly.py`. Keep optional model loading isolated in `vlm/features.py`. Verify assistant masks and attention isolation with a tiny local model. GGUF conversion needs separate llama.cpp tools.
- Keep parameter help in `nodes/help/` and translate new labels, descriptions, option help and tooltips in all supported locales. Preserve placeholders, node identifiers and serialized option values. Keep API diagnostics machine-readable and localize at display time.
- The side inspector is the default. The modal uses a native dialog, so mount tooltips and notices inside its top layer. Show a graph issue once in the modal and retain node validation in the side panel. Check dismissal, focus, history deletion and failed deletion in both modes. Keep changing GPU metrics from shifting header controls.
- Run the backend suite from `backend/` with `.venv/bin/pytest -q` and build from `frontend/` with `npm run build`. Test template compilation and locale parity after registry changes. Test the built UI on loopback. Keep unauthenticated development instances private. Report separately which hardware, external tools and real training paths were exercised.
