"""Standalone LatentFlow MCP Server (JSON-RPC 2.0 over stdio).

Allows ANY MCP-compatible AI tool (Claude Code, Cursor, Antigravity, Windsurf,
Codex, etc.) to inspect LatentFlow's node catalog & model contracts, build and
validate custom training workflows, push them LIVE to the user's browser UI,
upload validation reference images, start/stop/enqueue runs, and read live
metrics/logs/block-heatmaps from SQLite.

Zero external MCP SDK dependency required (pure Python stdlib + HTTP client).

Environment variables:
    LATENTFLOW_URL      Base URL of running LatentFlow Studio (default: http://127.0.0.1:8000)
    LATENTFLOW_PASSWORD Optional password if LATENTFLOW_AUTH_ENABLED=true on the server

Run:
    python -m latentflow.mcp_server
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from latentflow import mcp_routes


PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "latentflow-mcp", "version": "0.1.0"}


class LatentFlowClient:
    """Minimal HTTP client talking to a local or remote (RunPod/Docker) LatentFlow Studio."""

    def __init__(self, base_url: str | None = None, password: str | None = None) -> None:
        self.base_url = (base_url or os.environ.get("LATENTFLOW_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.password = password if password is not None else os.environ.get("LATENTFLOW_PASSWORD", "")
        self._cookie: str | None = None

    def _ensure_auth(self) -> None:
        if not self.password or self._cookie:
            return
        body = json.dumps({"password": self.password}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/auth/login",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                sc = resp.headers.get("Set-Cookie")
                if sc:
                    self._cookie = sc.split(";", 1)[0]
        except Exception:
            pass

    def request_json(self, method: str, path: str, payload: Any | None = None, timeout: int = 30) -> Any:
        self._ensure_auth()
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._cookie:
            headers["Cookie"] = self._cookie
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {err_body}") from exc

    def upload_multipart_file(self, path: str, file_path: str, field_name: str = "file") -> Any:
        self._ensure_auth()
        p = Path(file_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {p}")
        boundary = f"----LatentFlowMCP{uuid.uuid4().hex}"
        mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        file_bytes = p.read_bytes()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{p.name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        headers: dict[str, str] = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        if self._cookie:
            headers["Cookie"] = self._cookie
        req = urllib.request.Request(f"{self.base_url}{path}", data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "latentflow_get_node",
        "description": "Read one live node schema including ports, defaults and choice help. Use before wiring llm_grpo, checkpoint_grid or neural_control.",
        "inputSchema": {"type": "object", "properties": {"type": {"type": "string"}},
                        "required": ["type"], "additionalProperties": False},
    },
    {
        "name": "latentflow_health",
        "description": "Check LatentFlow Studio health, version, active trainer status, and live GPU/VRAM telemetry.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "latentflow_list_nodes",
        "description": "List all available LatentFlow visual nodes (ports, required/optional inputs, outputs, and params with visible_when rules).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "latentflow_list_architectures",
        "description": "List all registered DiT, VAE, and LLM/VLM/Text Encoder tensor contracts (channels, hidden dims, compression, compatibility).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "latentflow_list_templates",
        "description": "List all built-in validated workflow templates (MiniMax-H3, FLUX.2, Qwen-Image-2.1, MOSS, LTX-2.5, Z-Image, Ideogram 4/4.6, Model Architect, Grounded Segmentation, Agent World Models/PPO, Plato's Key, Dataset Forge).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "latentflow_list_datasets",
        "description": "List available datasets inside the LatentFlow workspace.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "latentflow_validate_graph",
        "description": "Validate a LatentFlow workflow graph (DAG order, port types, VAE/TextEncoder/DiT tensor contracts, disk paths, and loss formulas).",
        "inputSchema": {
            "type": "object",
            "required": ["name", "nodes", "edges"],
            "properties": {
                "name": {"type": "string"},
                "modality": {"type": "string", "enum": ["image", "video", "mixed", "text", "vlm_image_text", "audio", "world_model"], "default": "image"},
                "nodes": {"type": "array", "items": {"type": "object"}},
                "edges": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
    {
        "name": "latentflow_push_workflow_to_ui",
        "description": "Create or update a workflow tab in LatentFlow and display it LIVE in the user's open browser canvas via WebSocket.",
        "inputSchema": {
            "type": "object",
            "required": ["name", "nodes", "edges"],
            "properties": {
                "tab_id": {"type": "string", "description": "Optional tab ID to update in-place; omit to create a new tab."},
                "name": {"type": "string", "description": "Tab display name."},
                "modality": {"type": "string", "enum": ["image", "video", "mixed", "text", "vlm_image_text", "audio", "world_model"], "default": "image"},
                "activate": {"type": "boolean", "default": True, "description": "Switch the user's browser UI to this tab immediately."},
                "nodes": {"type": "array", "items": {"type": "object"}},
                "edges": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
    {
        "name": "latentflow_upload_ref_image",
        "description": "Upload a local reference image to LatentFlow's Validation Sampler storage and return its server path.",
        "inputSchema": {
            "type": "object",
            "required": ["file_path"],
            "properties": {
                "file_path": {"type": "string", "description": "Absolute local path to an image file (.png/.jpg/.webp)."},
            },
        },
    },
    {
        "name": "latentflow_start_training",
        "description": "Start training, Plato's Key calibration, or execute a graph up to a selected node. Progress streams to the Studio.",
        "inputSchema": {
            "type": "object",
            "required": ["name", "nodes", "edges"],
            "properties": {
                "tab_id": {"type": "string", "default": "tab_1"},
                "name": {"type": "string"},
                "target_node_id": {"type": "string", "description": "Optional node ID for Run Up To Here. Keep the same tab_id across runs to reuse eligible model results."},
                "modality": {"type": "string", "enum": ["image", "video", "mixed", "text", "vlm_image_text", "audio", "world_model"], "default": "image"},
                "allow_synthetic_demo": {"type": "boolean", "default": False},
                "nodes": {"type": "array", "items": {"type": "object"}},
                "edges": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
    {
        "name": "latentflow_enqueue_training",
        "description": "Add a training workflow to LatentFlow's FIFO execution queue.",
        "inputSchema": {
            "type": "object",
            "required": ["name", "nodes", "edges"],
            "properties": {
                "tab_id": {"type": "string", "default": "tab_1"},
                "name": {"type": "string"},
                "modality": {"type": "string", "enum": ["image", "video", "mixed", "text", "vlm_image_text", "audio", "world_model"], "default": "image"},
                "nodes": {"type": "array", "items": {"type": "object"}},
                "edges": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
    {
        "name": "latentflow_stop_training",
        "description": "Stop an active training run for a given tab_id (or all active runs if omitted).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tab_id": {"type": "string"},
            },
        },
    },
    {
        "name": "latentflow_list_runs",
        "description": "List recent training & calibration runs from LatentFlow's SQLite history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
    {
        "name": "latentflow_list_sample_exclusions",
        "description": "List excluded training targets in the workflow tab associated with a run.",
        "inputSchema": {"type": "object", "required": ["run_id"], "additionalProperties": False,
                        "properties": {"run_id": {"type": "string"}}},
    },
    {
        "name": "latentflow_set_sample_exclusion",
        "description": "Exclude or restore one target for the workflow tab associated with a run. Excluding requires the recorded target path and step. Files are never deleted.",
        "inputSchema": {"type": "object", "required": ["run_id", "step", "path", "exclude"], "additionalProperties": False,
                        "properties": {"run_id": {"type": "string"}, "step": {"type": "integer"},
                                       "path": {"type": "string"}, "exclude": {"type": "boolean"}}},
    },
    {
        "name": "latentflow_get_run_detail",
        "description": "Fetch full details of a run from SQLite: loss/grad/LR/PSNR metrics, optional block_grads heatmap, per_node metrics, logs, and samples.",
        "inputSchema": {
            "type": "object",
            "required": ["run_id"],
            "properties": {
                "run_id": {"type": "string"},
            },
        },
    },
    {
        "name": "latentflow_list_checkpoints",
        "description": "List saved .safetensors LoRAs, Plato's Keys, and the latest rolling optimizer state (optionally filtered by run_id or output_dir).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Optional run ID to scope checkpoints."},
                "output_dir": {"type": "string", "description": "Optional output directory to scope checkpoints."},
            },
        },
    },
    {
        "name": "latentflow_get_storage",
        "description": "Inspect workspace disk usage, downloaded models grouped by family, and shared TE/VAE dependency flags.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "latentflow_save_checkpoint_now",
        "description": "Trigger an immediate checkpoint (+ rolling optimizer state) save right after the current step without stopping training.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tab_id": {"type": "string", "description": "Optional tab_id (defaults to active running tab)."},
            },
        },
    },
    {
        "name": "latentflow_browse_workspace",
        "description": "Browse folders and files in the server workspace. Use a returned workspace_path to configure local node inputs, such as a .safetensors file for Model File.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "", "description": "Relative workspace path (e.g. 'datasets/my_set' or 'models') or read-only absolute path."},
                "offset": {"type": "integer", "default": 0, "description": "Pagination offset for large folders."},
                "limit": {"type": "integer", "default": 300, "description": "Maximum files to return."},
                "q": {"type": "string", "description": "Optional substring filter on file/folder names."},
                "sort": {"type": "string", "enum": ["name", "size", "mtime"], "description": "Sort field."},
                "order": {"type": "string", "enum": ["asc", "desc"], "description": "Sort order."},
                "only": {"type": "string", "enum": ["all", "dirs", "files", "media"], "description": "Filter entry kind."},
            },
        },
    },
    {
        "name": "latentflow_list_dataset_prompts",
        "description": "List paired image + .txt caption samples inside a workspace dataset folder (useful for inspecting datasets or picking Validation prompts).",
        "inputSchema": {
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {"type": "string", "description": "Workspace dataset path (e.g. './workspace/datasets/my_set' or 'datasets/my_set')."},
            },
        },
    },
    {
        "name": "latentflow_read_text_file",
        "description": "Read a text/caption/JSON/YAML/Python file inside the LatentFlow workspace (up to 256 KB).",
        "inputSchema": {
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {"type": "string", "description": "Relative path inside workspace (e.g. 'datasets/my_set/001.txt')."},
            },
        },
    },
    {
        "name": "latentflow_write_text_file",
        "description": "Create or update a text/caption/JSON/YAML/config file inside the LatentFlow workspace.",
        "inputSchema": {
            "type": "object",
            "required": ["path", "content"],
            "properties": {
                "path": {"type": "string", "description": "Relative path inside workspace (e.g. 'datasets/my_set/001.txt')."},
                "content": {"type": "string", "description": "UTF-8 text content to write (max 2 MB)."},
            },
        },
    },
    {
        "name": "latentflow_list_custom_modules",
        "description": "List all installed ComfyUI-style custom modules (nodes, templates, locales, and assets) discovered in custom_modules/.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    *mcp_routes.schemas(),
]


def _normalize_graph_payload(args: dict[str, Any]) -> dict[str, Any]:
    edges = []
    for idx, e in enumerate(args.get("edges") or []):
        edges.append(
            {
                "id": e.get("id") or f"e_{idx + 1}",
                "source": e["source"],
                "source_handle": e.get("source_handle") or e.get("sourceHandle"),
                "target": e["target"],
                "target_handle": e.get("target_handle") or e.get("targetHandle"),
            }
        )
    return {
        "name": args["name"],
        "tab_id": args.get("tab_id", "tab_1"),
        "modality": args.get("modality", "image"),
        "nodes": args.get("nodes") or [],
        "edges": edges,
        "allow_synthetic_demo": bool(args.get("allow_synthetic_demo", False)),
    }


def dispatch_tool(client: LatentFlowClient, name: str, args: dict[str, Any]) -> Any:
    if name == "latentflow_health":
        health = client.request_json("GET", "/api/health")
        try:
            sys_info = client.request_json("GET", "/api/system")
        except Exception:
            sys_info = {}
        return {"health": health, "system": sys_info}
    if name == "latentflow_get_node":
        for spec in client.request_json("GET", "/api/nodes"):
            if spec["type"] == args["type"]:
                return spec
        raise ValueError("Unknown node type. Check latentflow_list_nodes on this server.")
    if name == "latentflow_list_nodes":
        return client.request_json("GET", "/api/nodes")
    if name == "latentflow_list_architectures":
        return client.request_json("GET", "/api/architectures")
    if name == "latentflow_list_templates":
        return client.request_json("GET", "/api/templates")
    if name == "latentflow_list_datasets":
        return client.request_json("GET", "/api/datasets")
    if name == "latentflow_validate_graph":
        return client.request_json("POST", "/api/graph/validate", _normalize_graph_payload(args))
    if name == "latentflow_push_workflow_to_ui":
        return client.request_json("POST", "/api/workspaces/push", args)
    if name == "latentflow_upload_ref_image":
        return client.upload_multipart_file("/api/validation/upload-ref", args["file_path"])
    if name == "latentflow_start_training":
        payload = _normalize_graph_payload(args)
        if "target_node_id" in args:
            payload["target_node_id"] = args["target_node_id"]
        return client.request_json("POST", "/api/train/start", payload)
    if name == "latentflow_enqueue_training":
        return client.request_json("POST", "/api/queue/enqueue", _normalize_graph_payload(args))
    if name == "latentflow_stop_training":
        q = f"?tab_id={urllib.parse.quote(args['tab_id'])}" if args.get("tab_id") else ""
        return client.request_json("POST", f"/api/train/stop{q}")
    if name == "latentflow_list_runs":
        lim = int(args.get("limit", 20))
        return client.request_json("GET", f"/api/runs?limit={lim}")
    if name in ("latentflow_list_sample_exclusions", "latentflow_set_sample_exclusion"):
        rid = urllib.parse.quote(str(args["run_id"]), safe="")
        endpoint = f"/api/runs/{rid}/sample-exclusions"
        if name == "latentflow_list_sample_exclusions":
            return client.request_json("GET", endpoint)
        query = urllib.parse.urlencode({"step": int(args["step"]), "path": args["path"],
                                       "exclude": "true" if args["exclude"] else "false"})
        return client.request_json("PUT", f"{endpoint}?{query}")
    if name == "latentflow_get_run_detail":
        rid = urllib.parse.quote(str(args["run_id"]))
        return client.request_json("GET", f"/api/runs/{rid}")
    if name == "latentflow_list_checkpoints":
        params = {}
        if args.get("run_id"):
            params["run_id"] = str(args["run_id"])
        if args.get("output_dir"):
            params["output_dir"] = str(args["output_dir"])
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        return client.request_json("GET", f"/api/checkpoints{qs}")
    if name == "latentflow_get_storage":
        return client.request_json("GET", "/api/storage")
    if name == "latentflow_save_checkpoint_now":
        q = f"?tab_id={urllib.parse.quote(args['tab_id'])}" if args.get("tab_id") else ""
        return client.request_json("POST", f"/api/train/save-checkpoint{q}")
    if name == "latentflow_browse_workspace":
        params = {"path": str(args.get("path", ""))}
        for k in ("offset", "limit", "q", "sort", "order", "only"):
            if args.get(k) is not None:
                params[k] = str(args[k])
        return client.request_json("GET", f"/api/fs/browse?{urllib.parse.urlencode(params)}")
    if name == "latentflow_list_dataset_prompts":
        q = urllib.parse.quote(str(args.get("path", "")))
        return client.request_json("GET", f"/api/fs/dataset-prompts?path={q}")
    if name == "latentflow_read_text_file":
        q = urllib.parse.quote(str(args["path"]))
        return client.request_json("GET", f"/api/fs/preview?path={q}")
    if name == "latentflow_write_text_file":
        return client.request_json("POST", "/api/fs/write", {"path": args["path"], "content": args["content"]})
    if name == "latentflow_list_custom_modules":
        return client.request_json("GET", "/api/custom-modules")
    handled, result = mcp_routes.dispatch(client, name, args)
    if handled:
        return result
    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any], client: LatentFlowClient) -> dict[str, Any] | None:
    """Process a single MCP JSON-RPC 2.0 request and return the response dict (or None for notifications)."""
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            result = dispatch_tool(client, tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    client = LatentFlowClient()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_jsonrpc_message(msg, client)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
