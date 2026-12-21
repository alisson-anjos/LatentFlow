# LatentFlow MCP Server — Control Training Workflows from Any AI Tool

> Back to [Documentation Index](./INDEX.md)

LatentFlow ships with a **100% standalone MCP Server** ([`backend/latentflow/mcp_server.py`](../backend/latentflow/mcp_server.py)) over stdio (JSON-RPC 2.0, zero extra dependencies).  
Any MCP-compatible AI coding agent (**Claude Code**, **Cursor**, **Antigravity**, **Windsurf**, **Codex**, etc.) can:

- Inspect the visual node catalog, ports, `visible_when` parameters, and model tensor contracts
- Load any of the 47 built-in templates (MiniMax-H3, FLUX.2, Qwen-2.1, MOSS, LTX-2.5, Z-Image, Ideogram 4 / 4.6 dev, Model Architect, Grounded Segmentation, Agent World Models/PPO, Curriculum Control-Flow, Plato's Key)
- Validate graphs (tensor contracts, local paths, loss formulas) before launching
- **Push workflows LIVE to the user's browser canvas** via `latentflow_push_workflow_to_ui` (`POST /api/workspaces/push` → WebSocket `workspace_pushed`) so you literally watch the AI build and edit the graph in real time!
- Upload reference images for `Validation Sampler` (`latentflow_upload_ref_image`)
- Quantize or convert models (integer W·A formats, nvfp4, fp8; GPTQ calibration) with `latentflow_convert_model`
- Manage external **Model Locations** (ComfyUI/A1111/SwarmUI), inspect **Model Architect** graphs & `.safetensors` headers, query **Model Atlas** traces/replays, free VRAM (`latentflow_free_vram`), and stop all tabs (`latentflow_stop_all_training`)
- Start, stop, or enqueue training & Plato's Key runs and read live metrics, logs, and optional Block Activity Heatmaps from SQLite

---

## Quick Configuration (Claude Code / Cursor / Antigravity / Windsurf)

Add this entry to your AI tool's MCP config JSON (`mcpServers`):

```json
{
  "mcpServers": {
    "latentflow": {
      "command": "/path/to/LatentFlow/backend/.venv/bin/python",
      "args": ["-m", "latentflow.mcp_server"],
      "env": {
        "LATENTFLOW_URL": "http://127.0.0.1:8000",
        "LATENTFLOW_PASSWORD": ""
      }
    }
  }
}
```

### Connecting to a Remote RunPod / Vast.ai Pod
Just point `LATENTFLOW_URL` to your pod proxy URL and set `LATENTFLOW_PASSWORD`:

```json
"env": {
  "LATENTFLOW_URL": "https://<pod-id>-8000.proxy.runpod.net",
  "LATENTFLOW_PASSWORD": "<your-password>"
}
```

---

## Available MCP Tools

| Tool | Purpose |
| :--- | :--- |
| `latentflow_health` | Check Studio health, active trainer status, and live GPU/VRAM telemetry |
| `latentflow_list_nodes` | Return the full catalog of visual nodes, ports, and parameters |
| `latentflow_get_node` | Read one schema by exact type, e.g. `{"type":"llm_grpo"}`. See [advanced workflows](ADVANCED_WORKFLOWS.md). |
| `latentflow_list_architectures` | Return canonical DiT, VAE, and LLM/VLM/Text Encoder tensor contracts |
| `latentflow_list_templates` | List the validated workflow templates |
| `latentflow_list_datasets` | List datasets inside the LatentFlow workspace |
| `latentflow_validate_graph` | Pre-flight DAG, tensor-contract, disk-path, and loss-formula validation |
| `latentflow_push_workflow_to_ui` | Create or update a workflow tab in SQLite and render it **LIVE** in the browser UI |
| `latentflow_upload_ref_image` | Upload a local image to Validation Sampler storage and return its path |
| `latentflow_start_training` | Start training, Plato's Key calibration, or run up to an optional `target_node_id` |
| `latentflow_enqueue_training` | Enqueue a workflow onto the FIFO queue |
| `latentflow_stop_training` | Stop an active run (by `tab_id` or all) |
| `latentflow_list_runs` | List recent runs from SQLite history |
| `latentflow_list_sample_exclusions` | List targets excluded in the workflow tab for a run |
| `latentflow_set_sample_exclusion` | Skip or restore a target using `run_id`, recorded `step`, exact target `path`, and `exclude` |
| `latentflow_get_run_detail` | Inspect full metrics (`loss`, `grad_norm`, `lr`, `psnr`, `block_grads`), `per_node`, samples, and logs |
| `latentflow_list_checkpoints` | List saved `.safetensors` LoRAs, Plato's Keys & latest rolling optimizer state (scoped to `run_id` when supplied, or to an exact `output_dir` otherwise) |
| `latentflow_get_storage` | Inspect disk space, downloaded models grouped by family, and shared TE/VAE dependency warnings |
| `latentflow_save_checkpoint_now` | Queue a checkpoint at the next completed training step without stopping the run. The completion log confirms the write, including the rolling optimizer state when enabled. |
| `latentflow_browse_workspace` | Browse folders and files inside the workspace (`datasets`, `models`, `runs`, `cache`, `custom_modules`) |
| `latentflow_list_dataset_prompts` | List paired images + `.txt` captions inside a dataset folder (ideal for picking Validation prompts) |
| `latentflow_read_text_file` | Read any text/caption/JSON/YAML/Python file inside the workspace (up to 256 KB) |
| `latentflow_write_text_file` | Create or edit a text/caption/JSON/YAML/config file inside the workspace (max 2 MB) |
| `latentflow_list_custom_modules` | List all installed ComfyUI-style custom modules (nodes, templates, locales, and assets) |
| `latentflow_convert_model` | Quantize or convert a model in one call (Model File → Quantize / Convert Model → Save Model in a new tab, run at once): W8A8…W3A8, W4A4, W4A16, int8, nvfp4, fp8, bf16, fp16; round to nearest or GPTQ |
| `latentflow_train_supersam_v12` | Build (and optionally start) the modular 4-node SuperSAM v12 Open-World 28×28 SAM-Guided Spatial Grounding graph (Donor VLM + SAM 3.1 + Open-World Grounding Dataset → Plato's Key Calibrator `v12_openworld_28x28`) in its own tab |
| `latentflow_inspect_model_file` | Tensors, shapes, dtypes, quantization formats and metadata of a workspace model file |
| `latentflow_list_model_cache` / `latentflow_list_cached_weights` | Hugging Face repositories in the download cache, and the weight files Model File can use |
| `latentflow_get_hardware` / `latentflow_get_system_live` | Detected GPUs, CUDA, CPU and RAM; live GPU/CPU/RAM/disk telemetry |
| `latentflow_list_queue` / `latentflow_cancel_queued` | Jobs waiting in the queue; remove one |
| `latentflow_list_run_history` | Runs recorded in SQLite, newest first |
| `latentflow_list_workspace_tabs` | The open workflow tabs with their graphs |
| `latentflow_list_saved_workflows` / `latentflow_save_workflow` | Workflows saved by name in `workspace/workflows` |
| `latentflow_validate_node` | Check one node's settings without a whole graph |
| `latentflow_get_node_history` | Per-run summary of one node of a tab |
| `latentflow_get_dataset_cursor` / `latentflow_reset_dataset_cursor` | Where a Dataset Loader is in its dataset; start it over |
| `latentflow_get_dataset_artifact` | Read a JSON or text artifact a data node wrote |
| `latentflow_download_to_workspace` / `latentflow_list_downloads` | Download a URL or a Hugging Face repository (`hf:user/name`) into the workspace in the background; follow progress |
| `latentflow_make_folder`, `latentflow_move_files`, `latentflow_copy_files`, `latentflow_rename_file`, `latentflow_extract_zip` | Organise workspace files (nothing is deleted through MCP) |

Tools that map onto a single Studio route are declared in [`mcp_routes.py`](../backend/latentflow/mcp_routes.py): adding one is a single entry there.


## Select a workspace file and run up to a node

1. Call `latentflow_browse_workspace` with `{"path":"models"}`. Use a file's returned
   `workspace_path` in the workflow payload. For **Model File**, set `params.path` to a
   `.safetensors` file from the server workspace.
2. Call `latentflow_start_training` with the workflow's `name`, `nodes`, `edges` and `tab_id`.
   Set `target_node_id` to the graph node you want to run, such as a **Data Preview / Probe**.
3. Use the same `tab_id` for repeated runs of the workflow. Standalone runs can reuse unchanged
   VAE encodes, text encodes and VAE decodes during the server session. Read the resulting
   logs and per-node preview data with `latentflow_get_run_detail`.
