# Extending LatentFlow: Nodes, Models & Native Backends

> Back to [Documentation Index](./INDEX.md)

---

## 0. The short way: operations and stream nodes
An image operation (`transforms/`) or dataset / caption node (`streams/`) is one decorated class; its graph node,
parameters and executor are created from it. Use the sections below for other kinds of nodes.

## 1. Adding a New Visual Node
1. **Define the Node** in `backend/latentflow/nodes/` (`data.py`, `models.py`, `training.py`, or `utility.py`) by subclassing `BaseNode` with:
   - `type`: unique snake_case identifier (e.g. `"my_custom_node"`)
   - `category`: `"Data"`, `"Models"`, `"Training"`, `"Evaluation"`, or `"Utility"`
   - `inputs` / `outputs`: list of `PortSpec(id=..., label=..., port_type=PortType..., required=...)`. The port tooltip shows its `description`; write it in `backend/latentflow/nodes/help/ports/` and add the translations to `frontend/src/i18n/locales/tooltips_<language>.json` (a test checks both)
   - `params`: list of `ParamSpec(...)` (supports `string`, `int`, `float`, `bool`, `select`, `path`, `formula`)
2. **Register it** in `backend/latentflow/nodes/registry.py`.
3. **Frontend rendering is automatic** via `GET /api/nodes` → `CustomNode.tsx` + `NodeInspector.tsx`.
4. **Add a test** in `backend/tests/` verifying catalog presence, compilation, and execution.

The docs workflow captures every registered node from the built Studio on pushes to `main`.
The generated images are included in GitHub Pages when enabled, or in the workflow's
`docs-preview` artifact. To regenerate from a running Studio, install Playwright and its
Chromium browser, then run `python scripts/capture_node_screenshots.py --url http://127.0.0.1:8000`.
The script uses a temporary browser workspace and writes the images to `docs_site/node-screenshots/`.

---

## 2. Adding a New Foundation Model Architecture (Plug-and-Play Plugin Registry)
LatentFlow uses a **declarative Model Plugin Registry** (`backend/latentflow/models/plugin_registry.py`) so adding a new model requires **zero changes to `runner.py`, `compiler.py`, or the React frontend**:

```python
from latentflow.models.plugin_registry import ModelPluginSpec, register_model_plugin

register_model_plugin(
    ModelPluginSpec(
        arch_key="NewModel-2027",
        family="NewModel",
        modality="video",                 # "image" | "video" | "mixed" | "audio_video"
        latent_channels=32,
        text_dim=4096,
        num_blocks=40,
        params_label="18B",
        default_vae_key="FLUX.2 32ch VAE (32ch 8x Patch-128)",
        default_text_encoder_key="Qwen3-VL (Layer 50 · 5120d · MiniMax-H3)",
        lora_target_modules=["qkv_proj", "out_proj", "fc1", "fc2"],
        guide_latent_modes=["overlap", "sidecar", "none"],
        trainer_hook=my_optional_native_hook,  # None = runs generic PyTorch core automatically
    )
)
```

Once registered:
1. `DIT_SPECS` and `GET /api/architectures` auto-sync — `DiTModelNode` and `GraphCompiler` validate VAE/TextEncoder tensor contracts automatically (blocking mismatches unless bridged by `TensorAdapterNode`).
2. `TrainingManager` (`engine/runner.py`) resolves `find_model_plugin(architecture)` and calls `plugin.trainer_hook(...)` if present, or falls back to the generic PyTorch engine.
3. All core modules (**LR Scheduler**, **Noise & Timestep Scheduler**, **Loss Parser**, **Optional Block Heatmap**, **Trigger & Alert**, **SQLite History**) work automatically.

---

## 3. Implementing a New 100% Standalone Native Training Backend
LatentFlow **never shells out to external trainers** (`ai-toolkit`, `musubi-tuner`, `diffusion-pipe`). All training engines live directly inside `backend/latentflow/models/<arch>_native/` and `backend/latentflow/engine/`:

1. **Create `backend/latentflow/models/<arch>_native/`**:
   - Quantized linear layers (e.g. W8A8 Int8-ConvRot or FP8) with on-the-fly backward dequantization.
   - Standalone LoRA wrapper that exports **ComfyUI-compatible `.safetensors`** (`lora_unet_*` / `diffusion_model.*` + `.alpha`).
   - Guide Latent / RoPE helper (reuse `h3_native/guide_rope.py` where applicable).
   - Disk latent & text embedding cache (reuse `h3_native/latent_cache.py`).
2. **Create `backend/latentflow/engine/<arch>_real_trainer.py`**:
   - Run heavy CUDA forward/backward/step inside `asyncio.to_thread(...)` so FastAPI's event loop stays responsive for WebSocket telemetry and `/api/train/stop`.
   - Emit structured telemetry (`step`, `max_steps`, `loss`, `lr`, `step_ms`, `vram_gb`) and save periodic ComfyUI LoRA checkpoints.
3. **Wire dispatch** in `backend/latentflow/engine/runner.py` based on `dit_node.params["architecture"]`.

---

## 4. Adding a Workflow Template
1. Add a numbered JSON file to `templates/` (e.g. `14_my_workflow.json`).
2. Note: Template files use ReactFlow camelCase edges (`sourceHandle`, `targetHandle`), which the frontend converts to snake_case (`source_handle`, `target_handle`) when calling `/api/train/start`.
3. Validate with `cd backend && .venv/bin/pytest -q`.

---

## 5. Mandatory Unified Training, Telemetry & Validation Contract
Every new training feature, graph trainer node (e.g., `arch_train_scratch`), or sampler node (e.g., `arch_sample`) **must integrate with LatentFlow's existing shared systems** instead of creating isolated UI or logging paths:

- **Unified Telemetry (`step_metrics`):** Emit `step`, `max_steps`, `loss`, `grad_norm`, `lr`, `psnr`, `vram_mb`, `step_ms`, `block_grads` (per-block gradient norms for the **Blocks** tab), `gpu_state()`, `loss_breakdown`, `sample_name`, `sample_path`, and `per_node`. Graph executors emit via `ctx.emit(...)`, which `execution/live.py` (`LiveGraph.event`) automatically persists to `session.metrics` and SQLite.
- **Unified Validation Samples & Live Node Pulse (`sample_preview` + `node_pulse`):** Emit `image`, `input_image`, `ref_images` (all reference images used to generate the sample), `prompt`, `loss`, `sample_name`, and `sample_path` so the Telemetry Dock **Validation Samples** strip and side-by-side **Lightbox** work identically across all training modes; emit `node_pulse` when switching stages (`Train` → `Sampler` → `VAE Decoder` → `Train`) so the canvas always highlights the exact active node.
- **Unified Multi-Ref Sampler UI:** Reuse `NodeInspector.tsx`'s `validation_samples` (`test_prompts` + `control_input_paths` + `/api/validation/upload-ref` + File Manager picker) for any node that generates validation samples from prompts and/or 1+ reference images.
- **Unified Optimizers & Multi-GPU:** Use `latentflow.engine.optimizers.build_optimizer(...)` (`AdamW`, `AdamW8bit`, `Muon`, `CAME`, `Lion8bit`, `Adafactor`, `Prodigy`, `Automagic2/3/4`) and support `single` / `block_parallel` / `data_parallel`.
- **Unified Workspace Paths:** Resolve relative output paths against `ctx.workspace.parent` (project root `workspace/`), matching `training/config.py`, so outputs never land inside `backend/workspace/`.
- **Strict Zero `diffusers`/`peft`:** Keep all model and training code 100% pure PyTorch under `backend/latentflow/` and verify with `pytest tests/test_no_external_model_libraries.py`.
