"""MCP tools that map one-to-one onto Studio REST routes, declared as data.

Each :class:`RouteTool` names the route and which arguments go in the path, the query string or the JSON body, so
adding a tool for a new endpoint is one entry here. ``mcp_server`` lists and dispatches them next to its own tools.
Tools that compose several calls (such as :func:`convert_model`) are plain functions registered in ``COMPOSED``."""

from __future__ import annotations

import urllib.parse
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class RouteTool:
    name: str
    description: str
    method: str
    path: str  # may hold {placeholders} filled from the arguments of the same name
    properties: dict[str, Any] = field(default_factory=dict)
    required: tuple[str, ...] = ()
    query: tuple[str, ...] = ()  # arguments sent in the query string
    body: tuple[str, ...] = ()  # arguments sent in the JSON body

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "inputSchema": {"type": "object", "properties": self.properties, "required": list(self.required)}}

    def call(self, client, args: dict[str, Any]) -> Any:
        path = self.path.format(**{k: urllib.parse.quote(str(v), safe="") for k, v in args.items()})
        query = {k: _plain(args[k]) for k in self.query if args.get(k) is not None}
        if query:
            path += "?" + urllib.parse.urlencode(query)
        payload = {k: args[k] for k in self.body if k in args} if self.body else None
        return client.request_json(self.method, path, payload)


def _plain(value: Any) -> Any:
    return ("true" if value else "false") if isinstance(value, bool) else value


_S = {"type": "string"}
_PATH = {"type": "string", "description": "Path relative to the workspace (for example models/my_model)."}

ROUTE_TOOLS: tuple[RouteTool, ...] = (
    # ------------------------------------------------------------------ machine and queue
    RouteTool("latentflow_get_hardware", "GPUs, CUDA, driver, CPU and RAM detected on the Studio machine.", "GET", "/api/hardware"),
    RouteTool("latentflow_get_system_live", "Live GPU/VRAM/CPU/RAM/disk telemetry (what the Studio's status bar shows).",
              "GET", "/api/system/live"),
    RouteTool("latentflow_free_vram", "Release cached CUDA/GPU memory and idle models held by the Studio between runs.",
              "POST", "/api/system/free-vram"),
    RouteTool("latentflow_stop_all_training", "Stop all currently running training sessions across every tab.",
              "POST", "/api/train/stop-all"),
    RouteTool("latentflow_list_queue", "List the jobs waiting in the FIFO execution queue.", "GET", "/api/queue"),
    RouteTool("latentflow_cancel_queued", "Remove a waiting job from the queue (a running job is stopped with "
              "latentflow_stop_training instead).", "DELETE", "/api/queue/{job_id}", {"job_id": _S}, ("job_id",)),
    RouteTool("latentflow_list_run_history", "Finished and running runs recorded in SQLite, newest first.", "GET",
              "/api/runs/history", {"limit": {"type": "integer", "default": 50}}, query=("limit",)),
    # ------------------------------------------------------------------ workflows
    RouteTool("latentflow_list_workspace_tabs", "The workflow tabs open in the Studio, with their full graphs.", "GET",
              "/api/workspaces"),
    RouteTool("latentflow_list_saved_workflows", "Workflows the person saved by name (workspace/workflows), with graphs.",
              "GET", "/api/workflows/saved"),
    RouteTool("latentflow_save_workflow", "Save a workflow by name into workspace/workflows so it appears in the "
              "Studio's saved list.", "POST", "/api/workflows/saved",
              {"name": _S, "description": _S, "modality": {"type": "string", "default": "image"},
               "nodes": {"type": "array", "items": {"type": "object"}}, "edges": {"type": "array", "items": {"type": "object"}}},
              ("name", "nodes", "edges"), body=("name", "description", "modality", "nodes", "edges")),
    RouteTool("latentflow_validate_node", "Check one node's settings (paths, ranges, choices) without a whole graph.",
              "POST", "/api/node/validate", {"node_type": _S, "params": {"type": "object"}}, ("node_type", "params"),
              body=("node_type", "params")),
    RouteTool("latentflow_get_node_history", "Per-run summary of one node of a tab across its runs (loss, step time...).",
              "GET", "/api/node-history", {"tab_id": _S, "node_id": _S}, ("tab_id", "node_id"), query=("tab_id", "node_id")),
    RouteTool("latentflow_export_node_history", "Export full node-history records across runs for offline analysis.",
              "GET", "/api/node-history/export", {"tab_id": _S, "node_id": _S}, query=("tab_id", "node_id")),
    RouteTool("latentflow_list_models", "List the built-in model catalog with family specs and download metadata.",
              "GET", "/api/models"),
    # ------------------------------------------------------------------ model locations (external folders)
    RouteTool("latentflow_list_model_locations", "List configured read-only external model folders (ComfyUI, A1111, SwarmUI, HF cache).",
              "GET", "/api/model-locations"),
    RouteTool("latentflow_set_model_locations", "Save configured external model location folders.",
              "PUT", "/api/model-locations", {"locations": {"type": "array", "items": {"type": "object"}}}, ("locations",), body=("locations",)),
    RouteTool("latentflow_get_model_location_presets", "Detect common local ComfyUI/A1111/SwarmUI/HF model folder presets.",
              "GET", "/api/model-locations/presets"),
    RouteTool("latentflow_check_model_locations", "Check which configured external model locations exist and how many weight files they hold.",
              "POST", "/api/model-locations/check", {"locations": {"type": "array", "items": {"type": "object"}}}, body=("locations",)),
    RouteTool("latentflow_list_local_model_files", "List mapped local_files.json model overrides.",
              "GET", "/api/model-locations/files"),
    RouteTool("latentflow_set_local_model_files", "Update local_files.json model overrides.",
              "PUT", "/api/model-locations/files", {"files": {"type": "object"}}, ("files",), body=("files",)),
    RouteTool("latentflow_auto_map_model_files", "Scan configured external model locations and auto-map recognized model weights.",
              "POST", "/api/model-locations/files/auto"),
    # ------------------------------------------------------------------ model architect
    RouteTool("latentflow_list_architect_presets", "List built-in Model Architect architecture presets and component templates.",
              "GET", "/api/architect/presets"),
    RouteTool("latentflow_inspect_architect", "Inspect a Model Architect graph to get parameter counts, tensor shapes, and VRAM estimates.",
              "POST", "/api/architect/inspect", {"nodes": {"type": "array", "items": {"type": "object"}},
                                                 "edges": {"type": "array", "items": {"type": "object"}}},
              ("nodes", "edges"), body=("nodes", "edges")),
    RouteTool("latentflow_inspect_architect_file", "Zero-VRAM header inspection of a .safetensors/.gguf checkpoint into a Model Architect tree.",
              "POST", "/api/architect/inspect-file", {"path": _S}, ("path",), body=("path",)),
    # ------------------------------------------------------------------ model atlas
    RouteTool("latentflow_get_run_atlas", "Get the Model Atlas structural graph for a training run.",
              "GET", "/api/runs/{run_id}/atlas", {"run_id": _S}, ("run_id",)),
    RouteTool("latentflow_get_run_atlas_trace", "Get the latest live forward activation/gradient trace from Model Atlas for a run.",
              "GET", "/api/runs/{run_id}/atlas/trace", {"run_id": _S}, ("run_id",)),
    RouteTool("latentflow_get_run_atlas_replay", "Get recorded Model Atlas replay snapshots for a run.",
              "GET", "/api/runs/{run_id}/atlas/replay", {"run_id": _S}, ("run_id",)),
    RouteTool("latentflow_get_run_atlas_sampling", "Get the current Model Atlas trace sampling interval for a run.",
              "GET", "/api/runs/{run_id}/atlas/sampling", {"run_id": _S}, ("run_id",)),
    RouteTool("latentflow_set_run_atlas_sampling", "Set the Model Atlas trace sampling interval (every N steps, 0 to disable) for a live run.",
              "PUT", "/api/runs/{run_id}/atlas/sampling", {"run_id": _S, "every": {"type": "integer", "minimum": 0}},
              ("run_id", "every"), body=("every",)),
    # ------------------------------------------------------------------ datasets
    RouteTool("latentflow_get_dataset_cursor", "Where a Dataset Loader node is in its dataset (resumable order).", "GET",
              "/api/dataset/cursor/{node_id}", {"node_id": _S}, ("node_id",)),
    RouteTool("latentflow_reset_dataset_cursor", "Start a Dataset Loader node from the beginning of its dataset again.",
              "POST", "/api/dataset/reset-cursor/{node_id}", {"node_id": _S}, ("node_id",)),
    RouteTool("latentflow_get_dataset_artifact", "Read a dataset artifact (a JSON or text file a data node wrote).", "GET",
              "/api/dataset/artifact", {"path": _PATH}, ("path",), query=("path",)),
    # ------------------------------------------------------------------ model files
    RouteTool("latentflow_inspect_model_file", "Tensors, shapes, dtypes, quantization formats and metadata of a model "
              "file in the workspace (.safetensors, .gguf...).", "GET", "/api/model-files/inspect", {"path": _PATH},
              ("path",), query=("path",)),
    RouteTool("latentflow_list_model_cache", "Hugging Face repositories in the download cache, with their sizes.", "GET",
              "/api/model-files/cache"),
    RouteTool("latentflow_list_cached_weights", "Weight files in the Hugging Face cache that Model File can point at.",
              "GET", "/api/model-files/cached-weights"),
    # ------------------------------------------------------------------ workspace files
    RouteTool("latentflow_download_to_workspace", "Download an http(s) file or a Hugging Face repository (hf:user/name) "
              "into a workspace folder in the background; follow it with latentflow_list_downloads.", "POST",
              "/api/fs/download-url", {"url": _S, "target_dir": {"type": "string", "default": "datasets"},
                                       "extract": {"type": "boolean", "default": True}},
              ("url",), body=("url", "target_dir", "extract")),
    RouteTool("latentflow_list_downloads", "Downloads started in this Studio session and their progress.", "GET",
              "/api/fs/downloads"),
    RouteTool("latentflow_make_folder", "Create a folder inside the workspace.", "POST", "/api/fs/mkdir",
              {"parent_path": _PATH, "folder_name": _S}, ("folder_name",), body=("parent_path", "folder_name")),
    RouteTool("latentflow_move_files", "Move files or folders to another workspace folder.", "POST", "/api/fs/move",
              {"sources": {"type": "array", "items": _S}, "dest_dir": _PATH}, ("sources", "dest_dir"),
              body=("sources", "dest_dir")),
    RouteTool("latentflow_copy_files", "Copy files or folders to another workspace folder.", "POST", "/api/fs/copy",
              {"sources": {"type": "array", "items": _S}, "dest_dir": _PATH}, ("sources", "dest_dir"),
              body=("sources", "dest_dir")),
    RouteTool("latentflow_rename_file", "Rename a file or folder inside the workspace.", "POST", "/api/fs/rename",
              {"path": _PATH, "new_name": _S}, ("path", "new_name"), body=("path", "new_name")),
    RouteTool("latentflow_extract_zip", "Extract a .zip inside the workspace next to it.", "POST", "/api/fs/extract",
              {"path": _PATH, "remove_archive": {"type": "boolean", "default": False}}, ("path",),
              body=("path", "remove_archive")),
)


# ---------------------------------------------------------------------------------------------- composed tools


def convert_model(client, args: dict[str, Any]) -> Any:
    """Model File -> Quantize / Convert Model -> Save Model in its own tab, started at once."""
    quantize = {"format": args["format"], "target": args.get("target", "ComfyUI / LatentFlow"),
                "rounding": args.get("rounding", "Round to nearest")}
    for key in ("skip_layers", "calibration_data", "calibration_samples", "calibration_tokens", "embedding_tables"):
        if args.get(key) is not None:
            quantize[key] = args[key]
    nodes = [
        {"id": "model", "type": "model_file", "position": {"x": 0, "y": 0}, "params": {"path": args["source"]}},
        {"id": "quantize", "type": "model_quantize", "position": {"x": 360, "y": 0}, "params": quantize},
        {"id": "save", "type": "model_save", "position": {"x": 760, "y": 0},
         "params": {"output_path": args["output_path"], "overwrite": bool(args.get("overwrite", False)),
                    "single_file": bool(args.get("single_file", False))}},
    ]
    edges = [
        {"id": "e1", "source": "model", "source_handle": "file", "target": "quantize", "target_handle": "file"},
        {"id": "e2", "source": "quantize", "source_handle": "result", "target": "save", "target_handle": "model"},
    ]
    payload = {"name": args.get("name") or f"Convert to {args['format']}", "tab_id": args.get("tab_id") or
               f"mcp_convert_{uuid.uuid4().hex[:6]}", "modality": "image", "nodes": nodes, "edges": edges,
               "allow_synthetic_demo": False}
    client.request_json("POST", "/api/workspaces/push", {**payload, "activate": bool(args.get("show", True))})
    started = client.request_json("POST", "/api/train/start", {**payload, "target_node_id": "save"})
    return {"tab_id": payload["tab_id"], "started": started,
            "next": "Follow it with latentflow_list_runs / latentflow_get_run_detail; Save Model's log has the summary."}


_CONVERT_SCHEMA = {
    "name": "latentflow_convert_model",
    "description": "Quantize or convert a model in one call: builds Model File -> Quantize / Convert Model -> Save Model "
                   "in a new tab and runs it. Formats: W8A8/W6A8/W5A8/W4A8/W3A8 int, W4A4 int ConvRot, W4A16 int "
                   "(Hugging Face only), int8 ConvRot (ComfyUI), int8 (ComfyUI), nvfp4 (ComfyUI), fp8 e4m3, bf16, fp16. "
                   "Rounding 'GPTQ (calibrated)' runs the model on sample text (needs a folder or repository).",
    "inputSchema": {
        "type": "object", "required": ["source", "format", "output_path"],
        "properties": {
            "source": {"type": "string", "description": "A .safetensors file, a model folder or a Hugging Face repo id."},
            "format": _S,
            "target": {"type": "string", "enum": ["ComfyUI / LatentFlow", "Hugging Face (compressed-tensors)"],
                       "default": "ComfyUI / LatentFlow"},
            "rounding": {"type": "string", "enum": ["Round to nearest", "GPTQ (calibrated)"], "default": "Round to nearest"},
            "skip_layers": {"type": "string", "description": "Comma separated name parts kept in float (default list if omitted)."},
            "calibration_data": {"type": "string", "description": "GPTQ: .txt/.jsonl/.parquet, a folder or a HF dataset id."},
            "embedding_tables": {"type": "string", "enum": ["Keep in float", "int8 per row"], "default": "Keep in float",
                                 "description": "int8 per row halves large embedding / n-gram tables almost losslessly."},
            "calibration_samples": {"type": "integer", "default": 128},
            "calibration_tokens": {"type": "integer", "default": 512},
            "output_path": {"type": "string", "description": "Output file; a sharded model becomes a folder of this name."},
            "overwrite": {"type": "boolean", "default": False},
            "single_file": {"type": "boolean", "default": False,
                            "description": "Write a sharded model as one .safetensors file (as ComfyUI loads it)."},
            "name": {"type": "string", "description": "Tab name."},
            "tab_id": _S,
            "show": {"type": "boolean", "default": True, "description": "Switch the browser to the new tab."},
        },
    },
}

def train_supersam_v12(client, args: dict[str, Any]) -> Any:
    """Build the 4-node SuperSAM v12 Open-World 28x28 Spatial Grounding workflow in its own tab (and optionally start it)."""
    donor_repo = args.get("donor_model") or "allenai/Molmo3-4B"
    sam3_ckpt = args["sam3_checkpoint"]
    dataset_repo = args.get("dataset") or "Alissonerdx/SuperSAM-v12-dataset"
    source_mode = args.get("dataset_source_mode") or ("local_json" if str(dataset_repo).endswith(".json") else "hf_parquet")
    out_path = args.get("output_path") or "./workspace/platos_keys/supersam_v12_openworld_28x28.safetensors"

    nodes = [
        {
            "id": "donor_vlm",
            "type": "text_encoder",
            "position": {"x": 0, "y": 0},
            "params": {
                "encoder_arch": "Transformers (Auto)",
                "model_repo_or_path": donor_repo,
                "layer_indices": args.get("donor_layers") or "16,22,28",
            },
        },
        {
            "id": "target_sam",
            "type": "text_encoder",
            "position": {"x": 0, "y": 240},
            "params": {
                "encoder_arch": "SAM 3.1 Multiplex",
                "model_repo_or_path": sam3_ckpt,
            },
        },
        {
            "id": "ow_dataset",
            "type": "openworld_grounding_dataset",
            "position": {"x": 0, "y": 480},
            "params": {
                "source_mode": source_mode,
                "dataset_repo_or_path": dataset_repo,
                "languages": args.get("languages") or "en,pt,es,zh,ja",
                "max_samples": int(args.get("max_samples") or 0),
            },
        },
        {
            "id": "platos_key",
            "type": "platos_key",
            "position": {"x": 420, "y": 180},
            "params": {
                "export_variant": "spatial_grounding_sam3",
                "spatial_architecture": "v12_openworld_28x28",
                "spatial_base_key_path": args.get("base_key_path") or "",
                "spatial_freeze_ref_branch": bool(args.get("freeze_ref_branch", True)),
                "spatial_causal_dual_readout": bool(args.get("causal_dual_readout", True)),
                "spatial_sam_refiner_res": str(args.get("sam_refiner_res") or "28"),
                "spatial_steps": int(args.get("steps") or 3200),
                "spatial_grad_accum": int(args.get("grad_accum") or 4),
                "spatial_lr": float(args.get("lr") if args.get("lr") is not None else 0.00015),
                "spatial_validate_every": int(args.get("validate_every") or 100),
                "spatial_neg_prob": float(args.get("neg_prob") if args.get("neg_prob") is not None else 0.20),
                "spatial_multilingual_prob": float(args.get("multilingual_prob") if args.get("multilingual_prob") is not None else 0.35),
                "output_path": out_path,
            },
        },
    ]
    edges = [
        {"id": "e1", "source": "donor_vlm", "source_handle": "conditioning", "target": "platos_key", "target_handle": "donor_encoder"},
        {"id": "e2", "source": "target_sam", "source_handle": "conditioning", "target": "platos_key", "target_handle": "target_encoder"},
        {"id": "e3", "source": "ow_dataset", "source_handle": "media", "target": "platos_key", "target_handle": "media"},
    ]
    payload = {
        "name": args.get("name") or "SuperSAM v12 Open-World 28x28",
        "tab_id": args.get("tab_id") or f"mcp_supersam_v12_{uuid.uuid4().hex[:6]}",
        "modality": "image",
        "nodes": nodes,
        "edges": edges,
        "allow_synthetic_demo": False,
    }
    client.request_json("POST", "/api/workspaces/push", {**payload, "activate": bool(args.get("show", True))})
    started = None
    if bool(args.get("start", True)):
        started = client.request_json("POST", "/api/train/start", {**payload, "target_node_id": "platos_key"})
    return {
        "tab_id": payload["tab_id"],
        "started": started,
        "output_path": out_path,
        "next": "Monitor with latentflow_list_runs / latentflow_get_run_detail or latentflow_get_system_live.",
    }


_SUPERSAM_V12_SCHEMA = {
    "name": "latentflow_train_supersam_v12",
    "description": "Build (and optionally launch) the modular 4-node SuperSAM v12 Open-World 28x28 SAM-Guided Spatial Grounding "
                   "training graph: Donor VLM (Molmo-3 4B, L16+L22+L28) + Target SAM 3.1 + Open-World Grounding Dataset "
                   "(HF Parquet / local JSON) -> Plato's Key Calibrator (v12_openworld_28x28).",
    "inputSchema": {
        "type": "object",
        "required": ["sam3_checkpoint"],
        "properties": {
            "donor_model": {"type": "string", "default": "allenai/Molmo3-4B", "description": "Donor VLM HF repo or local folder."},
            "donor_layers": {"type": "string", "default": "16,22,28", "description": "Comma-separated donor hidden layers to fuse."},
            "sam3_checkpoint": {"type": "string", "description": "Path to SAM 3.1 Multiplex .safetensors checkpoint."},
            "dataset": {"type": "string", "default": "Alissonerdx/SuperSAM-v12-dataset", "description": "HF Parquet dataset repo ID or local v12_openworld_dataset.json path."},
            "dataset_source_mode": {"type": "string", "enum": ["hf_parquet", "local_json", "build_refcoco"], "default": "hf_parquet"},
            "languages": {"type": "string", "default": "en,pt,es,zh,ja"},
            "max_samples": {"type": "integer", "default": 0},
            "base_key_path": {"type": "string", "default": "", "description": "Optional base Plato's Key (.safetensors) to preserve frozen R/te_lora/Ref-Only branch."},
            "freeze_ref_branch": {"type": "boolean", "default": True},
            "causal_dual_readout": {"type": "boolean", "default": True},
            "sam_refiner_res": {"type": "string", "enum": ["28", "14"], "default": "28"},
            "steps": {"type": "integer", "default": 3200},
            "grad_accum": {"type": "integer", "default": 4},
            "lr": {"type": "number", "default": 0.00015},
            "validate_every": {"type": "integer", "default": 100},
            "neg_prob": {"type": "number", "default": 0.20},
            "multilingual_prob": {"type": "number", "default": 0.35},
            "output_path": {"type": "string", "default": "./workspace/platos_keys/supersam_v12_openworld_28x28.safetensors"},
            "start": {"type": "boolean", "default": True, "description": "Start training immediately (false only opens the graph in Studio)."},
            "name": _S,
            "tab_id": _S,
            "show": {"type": "boolean", "default": True},
        },
    },
}

COMPOSED: dict[str, tuple[dict[str, Any], Callable[[Any, dict[str, Any]], Any]]] = {
    "latentflow_convert_model": (_CONVERT_SCHEMA, convert_model),
    "latentflow_train_supersam_v12": (_SUPERSAM_V12_SCHEMA, train_supersam_v12),
}


def schemas() -> list[dict[str, Any]]:
    return [tool.schema() for tool in ROUTE_TOOLS] + [schema for schema, _ in COMPOSED.values()]


_BY_NAME = {tool.name: tool for tool in ROUTE_TOOLS}


def dispatch(client, name: str, args: dict[str, Any]) -> tuple[bool, Any]:
    """(handled, result)."""
    if name in _BY_NAME:
        return True, _BY_NAME[name].call(client, args)
    if name in COMPOSED:
        return True, COMPOSED[name][1](client, args)
    return False, None
