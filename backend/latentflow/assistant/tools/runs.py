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


async def review_training_samples(run_id: str) -> Any:
    run = await call("GET", f"/api/runs/{run_id}")
    targets: dict[str, dict[str, Any]] = {}
    ema = None
    for metric in run.get("metrics") or []:
        loss = metric.get("loss")
        if not isinstance(loss, (float, int)):
            continue
        baseline = ema
        ema = loss if ema is None else 0.85 * ema + 0.15 * loss
        samples = metric.get("step_samples") or [{"path": metric.get("sample_path")}]
        seen = set()
        for sample in samples:
            path = sample.get("path")
            if not path or path in seen:
                continue
            seen.add(path)
            target = targets.setdefault(path, {"path": path, "appearances": 0, "spike_count": 0, "spike_steps": []})
            target["appearances"] += 1
            if baseline is not None and baseline > 0 and loss >= 2 * baseline:
                target["spike_count"] += 1
                if len(target["spike_steps"]) < 8:
                    target["spike_steps"].append(metric["step"])
                    target["references"] = [ref.get("path") for ref in sample.get("references") or []]
    candidates = sorted(targets.values(), key=lambda target: target["spike_count"], reverse=True)
    return {
        "run_id": run_id,
        "method": "A spike is at least twice the preceding loss EMA (0.85). Loss is for the whole step; "
                  "batch members share that signal. Review the target and references before attributing a cause. "
                  "Use view_data to inspect those files when vision access is enabled.",
        "candidates": [target for target in candidates[:20] if target["spike_count"]],
        "excluded_targets": run.get("sample_exclusions", {}),
    }


async def start(tab_id: str) -> Any:
    graph = await read_tab(tab_id)
    return await call("POST", "/api/train/start", {**graph, "tab_id": tab_id})


async def enqueue(tab_id: str) -> Any:
    graph = await read_tab(tab_id)
    return await call("POST", "/api/queue/enqueue", {**graph, "tab_id": tab_id})


async def queue() -> Any:
    return await call("GET", "/api/queue")


async def stop(tab_id: str) -> Any:
    return await call("POST", "/api/train/stop", params={"tab_id": tab_id})


RUN_TOOLS = [
    Tool("studio_status", "GPU, memory, disk space, downloaded models and whether something is running.", {}, status),
    Tool("list_runs", "Recent runs with their state and last loss.", {"limit": {"type": "integer"}}, history),
    Tool("get_run", "One run: error, loss curve (sampled) and the end of its log.", {"run_id": text("Run id")}, run_detail, ("run_id",)),
    Tool("review_training_samples", "Find targets repeatedly present during loss spikes and their reference paths for visual review.",
         {"run_id": text("Run id")}, review_training_samples, ("run_id",)),
    Tool("start_run", "Run the workflow of a tab (training uses the GPU, may download models and takes time).",
         {"tab_id": text("Tab id")}, start, ("tab_id",), action=True),
    Tool("enqueue_run", "Add the workflow of a tab to the training queue; queued runs start one after another (chain "
         "passes with @latest:<output_name> as the next pass's Warm-Start LoRA).",
         {"tab_id": text("Tab id")}, enqueue, ("tab_id",), action=True),
    Tool("list_queue", "Runs waiting in the training queue, in order.", {}, queue),
    Tool("stop_run", "Stop the run of a tab.", {"tab_id": text("Tab id")}, stop, ("tab_id",), action=True),
]
