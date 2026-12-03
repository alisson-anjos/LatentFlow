"""The machine and the runs: state, history, curves, logs, starting and stopping."""

from __future__ import annotations

from typing import Any

from latentflow.assistant.tools.base import Tool, text
from latentflow.assistant.tools.studio import call
from latentflow.assistant.tools.workflows import read_tab


def summarise(run: dict[str, Any]) -> dict[str, Any]:
    metrics = run.get("metrics") or []
    every = max(1, len(metrics) // 20)
    return {"run_id": run.get("run_id"), "workflow": run.get("workflow_name"), "status": run.get("status"),
            "error": run.get("error_message"), "steps": len(metrics),
            "curve": [{k: m.get(k) for k in ("step", "loss", "grad_norm", "lr", "vram_mb", "step_ms")} for m in metrics[::every]],
            "log_tail": [str(line.get("message", line))[:400] for line in (run.get("logs") or [])[-30:]]}


async def status() -> Any:
    from latentflow.engine import model_cache

    disk = model_cache.overview()
    return {"health": await call("GET", "/api/health"), "system": await call("GET", "/api/system"),
            "disk_free_gb": round(disk["free_bytes"] / 1e9, 1), "downloaded_models": [m["id"] for m in disk["models"]][:30]}


async def history(limit: int = 10) -> Any:
    runs = await call("GET", "/api/runs/history", params={"limit": limit})
    return [{k: r.get(k) for k in ("run_id", "workflow_name", "status", "current_step", "max_steps", "loss", "error_message")} for r in runs]


async def run_detail(run_id: str) -> Any:
    return summarise(await call("GET", f"/api/runs/{run_id}"))


async def start(tab_id: str) -> Any:
    graph = await read_tab(tab_id)
    return await call("POST", "/api/train/start", {**graph, "tab_id": tab_id})


async def stop(tab_id: str) -> Any:
    return await call("POST", "/api/train/stop", params={"tab_id": tab_id})


RUN_TOOLS = [
    Tool("studio_status", "GPU, memory, disk space, downloaded models and whether something is running.", {}, status),
    Tool("list_runs", "Recent runs with their state and last loss.", {"limit": {"type": "integer"}}, history),
    Tool("get_run", "One run: error, loss curve (sampled) and the end of its log.", {"run_id": text("Run id")}, run_detail, ("run_id",)),
    Tool("start_run", "Run the workflow of a tab (training uses the GPU, may download models and takes time).",
         {"tab_id": text("Tab id")}, start, ("tab_id",), action=True),
    Tool("stop_run", "Stop the run of a tab.", {"tab_id": text("Tab id")}, stop, ("tab_id",), action=True),
]
