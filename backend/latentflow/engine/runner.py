from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Awaitable

import numpy as np
from PIL import Image

from latentflow.training.atlas_replay import ReplayHistory
from latentflow.core import cancel
from latentflow.core.database import (
    db_create_run,
    db_delete_run,
    db_finish_run,
    db_insert_metric,
    db_update_run_progress,
    init_db,
)
from latentflow.core.loss_parser import compile_loss_expression
from latentflow.core.registry import NodeRegistry
from latentflow.core.types import CompiledPlan
from latentflow.engine.live_state import LiveState
from latentflow.engine.data_pipeline import items_from_files
from latentflow.engine.dataset_forge import dataset_target_size, export_forged_item
from latentflow.execution.live import LiveGraph
from latentflow.execution import ExecutionContext, execute_graph
from latentflow.execution.reuse import GraphReuse
from latentflow.engine.flow_pulse import DagPulseController
from latentflow.engine.lr_schedule import compute_scheduled_lr
from latentflow.engine.training_gate import SIMULATION_BACKEND_LABEL, is_simulation, training_block_reason
from latentflow.engine.dataset_sources import prepare_dataset_params
from latentflow.engine.dataset_stream import (
    DatasetSelection,
    load_preview_for_file,
    resolve_dataset_selection,
)
from latentflow.engine.trackers import ExperimentTracker
from latentflow.training.run_chain import REFERENCE_PREFIX, graph_output_name, warm_start_reference


WORKSPACE_ROOT = Path(__file__).resolve().parents[3] / "workspace"


def _array_to_base64_png(arr: np.ndarray) -> str:
    clipped = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(clipped, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _make_target_pattern(modality: str, size: int = 48) -> np.ndarray:
    frames = 4 if modality == "video" else 1
    strips: list[np.ndarray] = []
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    for f in range(frames):
        phase = f * 0.55
        cx = 0.5 + 0.18 * math.cos(phase)
        cy = 0.5 + 0.18 * math.sin(phase)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ring = np.exp(-((dist - 0.24) ** 2) / 0.008)
        glow = np.exp(-(dist**2) / 0.09)

        r = np.clip(0.15 + 0.75 * ring + 0.35 * glow * (0.6 + 0.4 * math.sin(phase)), 0, 1)
        g = np.clip(0.12 + 0.55 * glow + 0.45 * (1.0 - yy) * 0.6, 0, 1)
        b = np.clip(0.28 + 0.65 * (xx * 0.7 + ring * 0.6), 0, 1)
        strips.append(np.stack([r, g, b], axis=-1))

    return np.concatenate(strips, axis=1)


def _eval_dynamic_weight(params: dict[str, Any], step: int, max_steps: int, default_weight: float = 1.0) -> float:
    base_w = float(params.get("loss_weight", default_weight))
    sched = str(params.get("weight_schedule", "constant"))
    start = int(params.get("start_step", 0))
    end = int(params.get("end_step", 0))
    progress = step / max(1, max_steps)

    if step < start:
        return 0.0
    if end > 0 and step > end:
        return 0.0
    if sched == "linear_warmup":
        warmup_len = max(1, int(max_steps * 0.25))
        return round(base_w * min(1.0, (step - start + 1) / warmup_len), 4)
    if sched == "cosine_decay":
        return round(base_w * 0.5 * (1.0 + math.cos(math.pi * progress)), 4)
    return round(base_w, 4)


def _compute_loss_breakdown(
    plan: CompiledPlan, step: int, max_steps: int, base_loss: float, mse_val: float
) -> dict[str, dict[str, Any]]:
    """Only the loss that was really computed. Auxiliary loss nodes are not evaluated yet."""
    return {
        "total": {
            "label": "Total Loss",
            "color": "#2dd4bf",
            "raw": round(base_loss, 5),
            "weight": 1.0,
            "weighted": round(base_loss, 5),
        }
    }


def _build_per_node_metrics(
    plan: CompiledPlan,
    step: int,
    max_steps: int,
    loss_val: float,
    mse_val: float,
    grad_norm: float,
    lr: float,
    psnr: float,
    step_ms: float,
    ds_selection: DatasetSelection | None = None,
    file_meta: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-node badges built exclusively from measured values; other nodes say they did not run."""
    per_node: dict[str, dict[str, Any]] = {}

    def entry(label: str, value: str, key: str = "", chart: float | None = None, **details: Any) -> dict[str, Any]:
        out: dict[str, Any] = {"primary_label": label, "primary_value": value, "details": details}
        if chart is not None:
            out["chart_key"] = key
            out["chart_value"] = chart
        return out

    for nid, node in plan.nodes_by_id.items():
        ntype = node.type
        if ntype == "dataset_loader":
            total = len(ds_selection.files) if ds_selection else 0
            current = str((file_meta or {}).get("file", ""))
            per_node[nid] = entry("Items", str(total), current_file=current)
        elif ntype in ("custom_loss", "trainer_engine"):
            per_node[nid] = entry("Loss", f"{loss_val:.5f}", "loss", round(loss_val, 5))
        elif ntype == "optimizer":
            per_node[nid] = entry(
                "Grad Norm", f"{grad_norm:.4f}", "grad_norm", round(grad_norm, 4),
                algorithm=node.params.get("optimizer_type", "Automagic"), lr=f"{lr:.2e}",
            )
        elif ntype == "data_preview":
            per_node[nid] = entry("Probe", "not available", kind="text", detected_type="N/A",
                                  text="Live tensors are not captured during training. Use 'Run Up To Here'.")
        else:
            per_node[nid] = entry("Status", "not executed")

    return per_node


def _release_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


@dataclass
class RunSession:
    tab_id: str
    run_id: str
    workflow_name: str
    modality: str
    status: str = "running"
    backend_engine: str = ""
    target_image: str | None = None
    metrics: list[dict[str, Any]] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)
    logs: list[dict[str, Any]] = field(default_factory=list)
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    save_now_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    live: LiveState = field(default_factory=LiveState)

    atlas_replay: ReplayHistory = field(default_factory=ReplayHistory, repr=False)
    atlas_interval: int | None = None
    atlas_trace: dict[str, Any] | None = field(default=None, repr=False)
    model_atlas: list[dict[str, Any]] | None = field(default=None, repr=False)

    def to_snapshot(self) -> dict[str, Any]:
        return {
            **self.live.snapshot(),
            "tab_id": self.tab_id,
            "run_id": self.run_id,
            "workflow_name": self.workflow_name,
            "modality": self.modality,
            "status": self.status,
            "backend_engine": self.backend_engine,
            "target_image": self.target_image,
            "metrics": self.metrics[-120:],
            "samples": self.samples[-12:],
            "logs": self.logs[-60:],
        }


@dataclass
class QueuedJob:
    job_id: str
    tab_id: str
    workflow_name: str
    modality: str
    plan: CompiledPlan
    graph_snapshot: dict[str, Any] | None = None
    target_node_id: str | None = None
    status: str = "queued"  # queued | running | completed | stopped | error | skipped


class TrainingManager:
    """Manages concurrent per-tab runs AND sequential chained job queues with F5 recovery."""

    def __init__(self) -> None:
        self._sessions: dict[str, RunSession] = {}
        self._graph_reuse = GraphReuse()
        self._queue: list[QueuedJob] = []
        self._queue_worker_task: asyncio.Task | None = None
        self._listeners: set[Callable[[dict[str, Any]], Awaitable[None]]] = set()

    @property
    def status(self) -> str:
        return "running" if any(s.status == "running" for s in self._sessions.values()) else "idle"

    def release_between_runs(self) -> None:
        """Forget what is kept from finished runs to speed up the next ones (Free VRAM): the kept node results."""
        self._graph_reuse.clear()

    @property
    def _active_task(self) -> asyncio.Task | None:
        # Backward-compatibility helper for tests
        for s in reversed(list(self._sessions.values())):
            if s.task and not s.task.done():
                return s.task
        return None

    def list_runs(self) -> dict[str, dict[str, Any]]:
        return {tab_id: sess.to_snapshot() for tab_id, sess in self._sessions.items()}

    def list_queue(self) -> list[dict[str, Any]]:
        return [
            {
                "job_id": j.job_id,
                "tab_id": j.tab_id,
                "workflow_name": j.workflow_name,
                "modality": j.modality,
                "status": j.status,
            }
            for j in self._queue
        ]

    async def enqueue(
        self,
        plan: CompiledPlan,
        tab_id: str = "tab_default",
        graph_snapshot: dict[str, Any] | None = None,
        target_node_id: str | None = None,
    ) -> dict[str, Any]:
        init_db()
        job = QueuedJob(
            job_id=uuid.uuid4().hex[:10],
            tab_id=tab_id,
            workflow_name=plan.workflow_name,
            modality=plan.modality,
            plan=plan,
            graph_snapshot=graph_snapshot,
            target_node_id=target_node_id,
            status="queued",
        )
        self._queue.append(job)
        db_create_run(
            run_id=job.job_id,
            tab_id=tab_id,
            workflow_name=plan.workflow_name,
            modality=plan.modality,
            status="queued",
            target_node_id=target_node_id,
            max_steps=int(plan.summary.get("steps", 80)),
            summary=plan.summary,
            graph=graph_snapshot,
        )
        await self.broadcast({"type": "queue_updated", "queue": self.list_queue()})

        if self._queue_worker_task is None or self._queue_worker_task.done():
            self._queue_worker_task = asyncio.create_task(self._drain_queue())

        return {
            "job_id": job.job_id,
            "tab_id": job.tab_id,
            "position": len([j for j in self._queue if j.status == "queued"]),
            "queue": self.list_queue(),
        }

    async def cancel_queued_job(self, job_id: str) -> bool:
        before = len(self._queue)
        self._queue = [j for j in self._queue if not (j.job_id == job_id and j.status == "queued")]
        removed = len(self._queue) < before
        if removed:
            db_delete_run(job_id)
            await self.broadcast({"type": "queue_updated", "queue": self.list_queue()})
        return removed

    async def _drain_queue(self) -> None:
        while True:
            # Wait if any existing active session is still running before starting next chained job
            while any(s.status == "running" for s in self._sessions.values()):
                await asyncio.sleep(0.25)

            next_job = next((j for j in self._queue if j.status == "queued"), None)
            if next_job is None:
                break

            next_job.status = "running"
            await self.broadcast({"type": "queue_updated", "queue": self.list_queue()})
            await self.start(
                next_job.plan,
                tab_id=next_job.tab_id,
                graph_snapshot=next_job.graph_snapshot,
                target_node_id=next_job.target_node_id,
                run_id=next_job.job_id,
            )
            sess = self._sessions.get(next_job.tab_id)
            if sess and sess.task:
                try:
                    await sess.task
                except Exception:
                    pass
            next_job.status = sess.status if sess else "completed"
            if next_job.status != "completed":
                await self._skip_dependents(next_job)
            self._queue = [j for j in self._queue if j.status == "queued"]
            await self.broadcast({"type": "queue_updated", "queue": self.list_queue()})

    async def _skip_dependents(self, failed: QueuedJob) -> None:
        """Queued jobs warm-starting from ``@latest:<name>`` of a training that did not complete are skipped, so
        they never start from an older LoRA with that name (and jobs depending on a skipped one are skipped too)."""
        missing = {name} if (name := graph_output_name(failed.graph_snapshot)) else set()
        for job in self._queue:
            if job.status != "queued" or warm_start_reference(job.graph_snapshot) not in missing:
                continue
            job.status = "skipped"
            message = (f"Skipped: its Continue From LoRA is {REFERENCE_PREFIX}{warm_start_reference(job.graph_snapshot)}, "
                       f"and the training {failed.job_id} that should write it ended as '{failed.status}'.")
            db_finish_run(job.job_id, status="error", error_message=message)
            await self.broadcast({"type": "run_error", "tab_id": job.tab_id, "run_id": job.job_id, "message": message})
            if name := graph_output_name(job.graph_snapshot):
                missing.add(name)

    def add_listener(self, cb: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self._listeners.add(cb)

    def remove_listener(self, cb: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self._listeners.discard(cb)

    async def broadcast(self, event: dict[str, Any]) -> None:
        session = self._sessions.get(str(event.get("tab_id")))
        if session and event.get("run_id", session.run_id) == session.run_id:
            session.live.observe(event)
        if not self._listeners:
            return
        await asyncio.gather(*(cb(event) for cb in list(self._listeners)), return_exceptions=True)

    async def start(
        self,
        plan: CompiledPlan,
        tab_id: str = "tab_default",
        graph_snapshot: dict[str, Any] | None = None,
        target_node_id: str | None = None,
        run_id: str | None = None,
    ) -> str:
        init_db()
        if tab_id in self._sessions and self._sessions[tab_id].status == "running":
            await self.stop(tab_id=tab_id)

        resolved_run_id = run_id or uuid.uuid4().hex[:10]
        session = RunSession(
            tab_id=tab_id,
            run_id=resolved_run_id,
            workflow_name=plan.workflow_name,
            modality=plan.modality,
            status="running",
        )
        self._sessions[tab_id] = session
        db_create_run(
            run_id=resolved_run_id,
            tab_id=tab_id,
            workflow_name=plan.workflow_name,
            modality=plan.modality,
            status="running",
            target_node_id=target_node_id,
            max_steps=int(plan.summary.get("steps", 80)),
            summary=plan.summary,
            graph=graph_snapshot,
        )
        session.task = asyncio.create_task(self._run_stoppable(session, plan))
        return resolved_run_id

    async def _run_stoppable(self, session: RunSession, plan: CompiledPlan) -> None:
        try:
            with cancel.scope(session.stop_event):
                await self._execute_plan(session, plan)
        except cancel.RunStopped as stopped:
            # the interrupted frames still hold the models in their local variables
            traceback.clear_frames(stopped.__traceback__)
            await self._finish_stopped(session)
        finally:
            if session.status != "completed" or session.stop_event.is_set():
                # a failed or stopped run must not keep its models on the GPU
                _release_gpu()
                # once more after the event loop has dropped the finished worker's references
                asyncio.get_running_loop().call_later(1.0, _release_gpu)

    async def _finish_stopped(self, session: RunSession) -> None:
        session.status = "stopped"
        await self._emit_log(session, "warn", "[Stop] Run stopped.")
        db_finish_run(session.run_id, status="stopped", logs=session.logs, samples=session.samples,
                      target_image=session.target_image)
        await self.broadcast({"type": "run_stopped", "tab_id": session.tab_id, "run_id": session.run_id})

    async def _wait_stopped(self, sessions: list[RunSession], timeout: float) -> None:
        """The task is never cancelled: that would abandon a thread still using the GPU and leave the run
        recorded as running. Work stops at its next checkpoint and the task ends by itself."""
        tasks = [s.task for s in sessions if s.task and not s.task.done()]
        if not tasks:
            return
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        for session in sessions:
            if session.task in pending:
                await self._emit_log(session, "warn", "[Stop] Waiting for the current operation to reach a safe point...")

    async def stop(self, tab_id: str | None = None) -> None:
        targets = [self._sessions[tab_id]] if tab_id and tab_id in self._sessions else list(self._sessions.values())
        for sess in targets:
            sess.stop_event.set()
        await self._wait_stopped(targets, 5.0)

    async def stop_all(self) -> dict[str, Any]:
        """Hard-stop every active run, clear all queued jobs, and clean any stale running/queued DB rows."""
        cleared_queue = len(self._queue)
        for job in list(self._queue):
            try:
                db_delete_run(job.job_id)
            except Exception:
                pass
        self._queue.clear()

        if self._queue_worker_task and not self._queue_worker_task.done():
            self._queue_worker_task.cancel()
        self._queue_worker_task = None

        active = [x for x in self._sessions.values() if x.status == "running" or (x.task is not None and not x.task.done())]
        for sess in self._sessions.values():
            sess.stop_event.set()
        await self._wait_stopped(active, 5.0)
        stopped_runs = len(active)

        # Also clean any stale 'running' / 'queued' rows left in SQLite after a crash or error
        try:
            from latentflow.core.database import _DB_LOCK, _connect
            with _DB_LOCK, _connect() as conn:
                conn.execute("UPDATE runs SET status = 'stopped' WHERE status = 'running'")
                conn.execute("DELETE FROM runs WHERE status = 'queued'")
                conn.commit()
        except Exception:
            pass

        await self.broadcast({"type": "queue_updated", "queue": []})
        return {"status": "stopped_all", "stopped_runs": stopped_runs, "cleared_queue": cleared_queue}

    def clear_failure(self, tab_id: str) -> bool:
        """Forget a tab's last runtime failure so reloading does not resurrect a resolved error."""
        session = self._sessions.get(tab_id)
        if session is None or session.live.failure is None:
            return False
        session.live.failure = None
        return True

    def request_save_checkpoint(self, tab_id: str | None = None) -> list[str]:
        """Signal active run(s) to save a manual checkpoint immediately after the current step."""
        if tab_id is not None:
            session = self._sessions.get(tab_id)
            targets = [session] if session else []
        else:
            targets = list(self._sessions.values())
        signaled: list[str] = []
        for sess in targets:
            if sess.status == "running":
                sess.save_now_event.set()
                signaled.append(sess.run_id)
        return signaled

    async def _emit_log(self, session: RunSession, level: str, message: str) -> None:
        entry = {"type": "log", "tab_id": session.tab_id, "run_id": session.run_id, "level": level, "message": message}
        session.logs.append(entry)
        if len(session.logs) > 100:
            session.logs = session.logs[-100:]
        await self.broadcast(entry)

    async def _execute_plan(self, session: RunSession, plan: CompiledPlan) -> None:
        preparing_node = None
        try:
            has_trainer = any(n.type == "trainer_engine" for n in plan.nodes_by_id.values())
            ds_node = next((n for n in plan.nodes_by_id.values() if n.type == "dataset_loader"), None)
            ds_selection = None
            # Annotation tables (referring segmentation) are read by their own training path, not as a media folder.
            if ds_node and str(ds_node.params.get("data_format", "media_captions")) != "referring_annotations":
                preparing_node = ds_node.id
                ds_params = ds_node.params
                if has_trainer and str(ds_params.get("source_type", "local_folder")) != "local_folder":
                    notes: list[str] = []
                    ds_params = await asyncio.to_thread(
                        prepare_dataset_params, ds_params, WORKSPACE_ROOT / "datasets", Path, notes.append
                    )
                    for note in notes:
                        await self._emit_log(session, "info", f"[Dataset] {note}")
                try:  # the count must leave out reference and mask folders, as the Dataset Loader does
                    from latentflow.engine.masks import non_target_folders

                    def resolve(raw: str) -> Path:
                        path = Path(raw).expanduser()
                        return path if path.is_absolute() or path.exists() else WORKSPACE_ROOT.parent / path

                    hidden = await asyncio.to_thread(  # it reads the dataset folder: off the event loop
                        non_target_folders, ds_params, resolve, resolve(str(ds_params.get("source_uri") or ".")))
                    ds_params = {**ds_params, "exclude_folders": [str(f) for f in hidden]}
                except RuntimeError:
                    pass  # a missing folder is reported by the Dataset Loader itself
                # listing a big dataset (a slow or network drive) must not freeze the Studio
                ds_selection = await asyncio.to_thread(resolve_dataset_selection, ds_node.id, ds_params)
                preparing_node = None

            if has_trainer:
                max_steps = int(plan.summary.get("steps", 80))
            elif ds_selection is not None:
                max_steps = ds_selection.total_steps
            else:
                max_steps = int(plan.summary.get("steps", 1))

            lr = float(plan.summary.get("learning_rate", 1e-4))
            loss_formula = str(plan.summary.get("loss_formula", "0.85 * mse(pred, target) + 0.15 * l1(pred, target)"))
            sample_every = 1 if (ds_selection and ds_selection.files) else 8
            metrics_params: dict[str, Any] = {}
            for n in plan.nodes_by_id.values():
                if n.type == "trainer_engine":
                    sample_every = max(1, int(n.params.get("sample_every", 10)))
                elif n.type == "metrics_monitor":
                    metrics_params = dict(n.params)
                elif n.type == "vae_decoder":
                    sample_every = min(sample_every, max(1, int(n.params.get("decode_every_n_steps", 1))))
                elif n.type == "sample_generator":
                    sample_every = min(sample_every, max(1, int(n.params.get("sample_every_n_steps", 10))))

            tracker = ExperimentTracker(metrics_params, plan.workflow_name, plan.summary)
            for notice in tracker.start():
                await self._emit_log(session, "info", notice)

            use_torch = False
            device_label = "numpy-cpu"
            try:
                import torch
                use_torch = True
                device_label = f"pytorch-cuda ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "pytorch-cpu"
            except ImportError:
                pass

            simulation = has_trainer and is_simulation(plan.nodes_by_id.values())
            if simulation:
                device_label = SIMULATION_BACKEND_LABEL
            session.backend_engine = device_label
            db_update_run_progress(
                session.run_id,
                current_step=0,
                max_steps=max_steps,
                backend_engine=device_label,
                status="running",
            )
            await self.broadcast(
                {
                    "type": "run_started",
                    "tab_id": session.tab_id,
                    "run_id": session.run_id,
                    "workflow_name": plan.workflow_name,
                    "modality": plan.modality,
                    "max_steps": max_steps,
                    "execution_order": plan.execution_order,
                    "backend_engine": device_label,
                    "loss_formula": loss_formula,
                }
            )
            await self._emit_log(
                session,
                "info",
                f"[Compiler] {plan.workflow_name} | {len(plan.execution_order)} nodes ({plan.modality.upper()}) | {max_steps} steps | {device_label}",
            )
            if ds_selection and ds_selection.files:
                await self._emit_log(
                    session,
                    "info",
                    f"[Dataset] mode={ds_selection.iteration_mode} | selected={len(ds_selection.files)}/{ds_selection.total_in_folder} files | batch={ds_selection.batch_size} | cursor_start={ds_selection.start_cursor}",
                )

            # The synthetic pattern belongs to the simulation only; real runs show real data or nothing.
            target_np = _make_target_pattern(plan.modality, size=48)
            if simulation:
                session.target_image = _array_to_base64_png(target_np)
            elif ds_selection and ds_selection.files:
                session.target_image, _ = load_preview_for_file(ds_selection.files[0])
            if session.target_image:
                await self.broadcast(
                    {"type": "target_preview", "tab_id": session.tab_id, "run_id": session.run_id, "image": session.target_image}
                )

            has_platos_key = any(n.type == "platos_key" for n in plan.nodes_by_id.values())
            if has_platos_key:
                from latentflow.engine.platos_key_engine import run_platos_key_calibration
                await run_platos_key_calibration(
                    session=session,
                    plan=plan,
                    broadcast=self.broadcast,
                    emit_log=self._emit_log,
                )

            ran_task_graph = False
            if has_trainer and not simulation:
                from latentflow.engine.grounded_segmentation_workflow import (
                    is_grounded_segmentation_graph,
                    run_grounded_segmentation,
                )

                if is_grounded_segmentation_graph(plan.nodes_by_id.values()):
                    ran_task_graph = await run_grounded_segmentation(session, plan, self.broadcast, self._emit_log)

            blocked = training_block_reason(plan.nodes_by_id.values())
            if blocked:
                raise RuntimeError(blocked)

            dit_node = next((n for n in plan.nodes_by_id.values() if n.type == "dit_model"), None)
            ran_native_plugin = False
            if use_torch and has_trainer and dit_node and not simulation:
                from latentflow.models.plugin_registry import find_model_plugin

                plugin = find_model_plugin(str(dit_node.params.get("architecture", "")))
                if plugin is not None and plugin.training_ready and plugin.trainer_hook is not None:
                    ran_native_plugin = await plugin.trainer_hook(
                        session=session,
                        plan=plan,
                        dit_node=dit_node,
                        max_steps=max_steps,
                        lr=lr,
                        loss_formula=loss_formula,
                        emit_log=self._emit_log,
                        broadcast=self.broadcast,
                    )
                if not ran_native_plugin:
                    raise RuntimeError(
                        "The training backend did not accept this model configuration "
                        "(check Model Source and Local Model Path). Nothing was trained."
                    )

            if has_platos_key and not has_trainer:
                pass
            elif not has_trainer:
                await self._run_graph_pass(session, plan)
            elif ran_native_plugin or ran_task_graph:
                pass
            elif use_torch:
                await self._emit_log(
                    session,
                    "warn",
                    "[SIMULATION] A tiny stand-in network is optimised against a synthetic target. "
                    "Your model and dataset are NOT trained and no checkpoint will be saved.",
                )
                await self._run_torch_loop(session, plan, target_np, max_steps, lr, loss_formula, sample_every, tracker, ds_selection)
            else:
                raise RuntimeError("PyTorch is required.")

            tracker.close()
            last_per_node = session.metrics[-1].get("per_node") if session.metrics else None
            if session.stop_event.is_set():
                session.status = "stopped"
                db_finish_run(
                    session.run_id,
                    status="stopped",
                    logs=session.logs,
                    samples=session.samples,
                    target_image=session.target_image,
                    per_node=last_per_node,
                )
                await self.broadcast({"type": "run_stopped", "tab_id": session.tab_id, "run_id": session.run_id})
            else:
                session.status = "completed"
                db_finish_run(
                    session.run_id,
                    status="completed",
                    logs=session.logs,
                    samples=session.samples,
                    target_image=session.target_image,
                    per_node=last_per_node,
                )
                await self.broadcast({"type": "run_completed", "tab_id": session.tab_id, "run_id": session.run_id})
        except Exception as exc:
            if session.stop_event.is_set():  # an engine reporting that it was interrupted
                await self._finish_stopped(session)
                return
            session.status = "error"
            failed_node = getattr(exc, "latentflow_node_id", preparing_node)
            session.logs.append({"type": "log", "tab_id": session.tab_id, "run_id": session.run_id,
                                 "level": "error", "message": str(exc), "node_id": failed_node})
            traceback.clear_frames(exc.__traceback__)  # the failed frames still hold the models
            last_per_node = session.metrics[-1].get("per_node") if session.metrics else None
            db_finish_run(
                session.run_id,
                status="error",
                logs=session.logs,
                error_message=str(exc),
                samples=session.samples,
                target_image=session.target_image,
                per_node=last_per_node,
            )
            await self.broadcast(
                {"type": "run_error", "tab_id": session.tab_id, "run_id": session.run_id,
                 "node_id": failed_node, "message": str(exc)}
            )

    async def _run_graph_pass(self, session: RunSession, plan: CompiledPlan) -> None:
        """Run a graph without a trainer: every node executes once through its registered executor."""

        async def log(level: str, message: str) -> None:
            await self._emit_log(session, level, message)

        live = LiveGraph(session, self.broadcast,
                         on_count=lambda done, total: db_update_run_progress(session.run_id, current_step=done, max_steps=total))
        ctx = ExecutionContext(plan=plan, workspace=WORKSPACE_ROOT, log=log, should_stop=session.stop_event.is_set,
                               should_save_now=session.save_now_event.is_set, clear_save_now=session.save_now_event.clear,
                               on_progress=live.progress, on_event=live.event,
                               reuse=self._graph_reuse, reuse_scope=session.tab_id)
        started = time.perf_counter()
        results = await execute_graph(ctx, on_node_start=live.node_started)
        step_ev = {
            "type": "step_metrics", "tab_id": session.tab_id, "run_id": session.run_id,
            "step": 1, "max_steps": 1, "no_loss": True, "loss": 0.0, "grad_norm": 0.0, "lr": 0.0, "psnr": 0.0, "vram_mb": 0,
            "step_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "per_node": {node_id: result.snapshot() for node_id, result in results.items()},
        }
        if not session.metrics:
            session.metrics.append(step_ev)
        await self.broadcast(step_ev)
        shown = next((r for r in reversed(list(results.values())) if r.preview), None)
        if shown:
            sample = {"step": 1, "image": shown.preview}
            session.samples.append(sample)
            await self.broadcast({"type": "sample_preview", "tab_id": session.tab_id, "run_id": session.run_id, **sample})
        await log("info", f"[Graph] Executed {len(results)} node(s).")

    async def _run_torch_loop(
        self,
        session: RunSession,
        plan: CompiledPlan,
        target_np: np.ndarray,
        max_steps: int,
        lr: float,
        loss_formula: str,
        sample_every: int,
        tracker: ExperimentTracker,
        ds_selection: DatasetSelection | None = None,
    ) -> None:
        import torch
        import torch.nn as nn
        from pathlib import Path

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loss_fn = compile_loss_expression(loss_formula, backend="torch")
        target_t = torch.from_numpy(target_np).permute(2, 0, 1).unsqueeze(0).to(device)
        torch.manual_seed(42)
        noise_t = torch.randn_like(target_t)

        lora_node = next((n for n in plan.nodes_by_id.values() if n.type == "lora_adapter"), None)
        adapter_node = next((n for n in plan.nodes_by_id.values() if n.type == "tensor_adapter"), None)
        save_node = next((n for n in plan.nodes_by_id.values() if n.type == "save_to_disk"), None)
        ds_node = next((n for n in plan.nodes_by_id.values() if n.type == "dataset_loader"), None)
        aug_node = next((n for n in plan.nodes_by_id.values() if n.type == "dataset_augment"), None)
        has_trainer = any(n.type == "trainer_engine" for n in plan.nodes_by_id.values())

        rank = max(1, int((lora_node.params.get("rank", 16)) if lora_node else 16))
        use_trainable_adapter = bool(adapter_node and adapter_node.params.get("trainable", True))

        class MiniDiTLoRA(nn.Module):
            def __init__(self, r: int = 16, with_adapter: bool = False) -> None:
                super().__init__()
                self.in_proj = nn.Conv2d(3, 32, kernel_size=3, padding=1)
                self.tensor_adapter = (
                    nn.Sequential(
                        nn.Conv2d(32, 32, kernel_size=1),
                        nn.GELU(),
                        nn.Conv2d(32, 32, kernel_size=1),
                    )
                    if with_adapter
                    else None
                )
                self.block1 = nn.Sequential(nn.GELU(), nn.Conv2d(32, 32, kernel_size=3, padding=1))
                self.lora_down = nn.Conv2d(32, r, kernel_size=1, bias=False)
                self.lora_up = nn.Conv2d(r, 32, kernel_size=1, bias=False)
                nn.init.zeros_(self.lora_up.weight)
                self.out_proj = nn.Conv2d(32, 3, kernel_size=3, padding=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.in_proj(x)
                if self.tensor_adapter is not None:
                    h = h + self.tensor_adapter(h)
                h = h + self.block1(h) + self.lora_up(self.lora_down(h))
                return torch.sigmoid(self.out_proj(h))

        from latentflow.engine.optimizers import build_optimizer
        model = MiniDiTLoRA(r=rank, with_adapter=use_trainable_adapter).to(device)
        _opt_node = next((n for n in plan.nodes_by_id.values() if n.type == "optimizer"), None)
        runner_opt_params = dict(_opt_node.params) if _opt_node else {}
        runner_opt_params["learning_rate"] = max(lr * 40.0, 0.008)
        optimizer, _opt_label = build_optimizer(model.parameters(), runner_opt_params)
        steps_completed = 0
        forged_count = 0

        for step in range(1, max_steps + 1):
            if session.stop_event.is_set():
                break
            steps_completed = step

            t0 = time.perf_counter()
            progress = step / max(1, max_steps)
            lr_sched_cfg = next((n.params for n in plan.nodes_by_id.values() if n.type == "lr_scheduler"), {})
            curr_lr = compute_scheduled_lr(lr, step, max_steps, lr_sched_cfg)
            active_node = plan.execution_order[(step - 1) % len(plan.execution_order)]
            pulse_ctrl = DagPulseController(plan, session, self.broadcast)
            pulse_ctrl.start_wave(None, step, interval=0.06)

            real_preview: str | None = None
            file_meta: dict[str, Any] | None = None
            if ds_selection and ds_selection.files:
                file_idx = ((step - 1) * ds_selection.batch_size) % len(ds_selection.files)
                src_file = ds_selection.files[file_idx]
                # reading the file and writing the forged copy touch the disk: in a thread
                real_preview, file_meta = await asyncio.to_thread(load_preview_for_file, src_file)
                if save_node is not None:
                    def forge(src=src_file, number=forged_count) -> None:
                        item = items_from_files([src])[0]
                        if aug_node:
                            item = item.augmented(dict(aug_node.params), dataset_target_size(ds_node.params if ds_node else None))
                        export_forged_item(item, save_node.params, ds_node.params if ds_node else None, number)

                    try:
                        await asyncio.to_thread(forge)
                        forged_count += 1
                    except Exception as exc:
                        await self._emit_log(session, "warn", f"[DatasetForge] Skipped {src_file.name}: {exc}")

            optimizer.zero_grad(set_to_none=True)
            pred = model(noise_t)
            loss_val = loss_fn(pred=pred, target=target_t, noise=noise_t, latent=target_t, weight=1.0, step=step)
            loss_val.backward()
            block_grads: list[float] | None = None
            tr_cfg = next((n.params for n in plan.nodes_by_id.values() if n.type == "trainer_engine"), {})
            if bool(tr_cfg.get("track_block_grads", False)):
                block_grads = []
                for m_child in model.modules():
                    own_grads = [p.grad for p in m_child.parameters(recurse=False) if p.grad is not None]
                    if own_grads:
                        bn = math.sqrt(sum(float(g.detach().float().norm().item()) ** 2 for g in own_grads))
                        block_grads.append(round(bn, 6))
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()

            step_ms = (time.perf_counter() - t0) * 1000.0
            mse_val = float(torch.mean((pred.detach() - target_t) ** 2).item())
            psnr = float(-10.0 * math.log10(max(mse_val, 1e-8)))
            vram_mb = int(torch.cuda.memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0
            loss_f = float(loss_val.item())
            breakdown = _compute_loss_breakdown(plan, step, max_steps, loss_f, mse_val)
            tracker.log_scalars(step, {"loss": loss_f, "grad_norm": grad_norm, "lr": curr_lr, "psnr": psnr})

            cards = _build_per_node_metrics(
                plan, step, max_steps, loss_f, mse_val, grad_norm, curr_lr, psnr, step_ms, ds_selection, file_meta
            )
            if real_preview and ds_node is not None:
                # the dataset images passing by are real, even though the model is a stand-in
                cards[ds_node.id]["preview_image"] = real_preview
            step_ev = {
                "type": "step_metrics",
                "tab_id": session.tab_id,
                "run_id": session.run_id,
                "step": step,
                "max_steps": max_steps,
                "loss": round(loss_f, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": curr_lr,
                "psnr": round(psnr, 2),
                "vram_mb": vram_mb,
                "step_ms": round(step_ms, 2),
                "block_grads": block_grads or None,
                "loss_breakdown": breakdown,
                "per_node": cards,
            }
            session.metrics.append(step_ev)
            if len(session.metrics) > 200:
                session.metrics = session.metrics[-200:]
            if step == 1 or step % 4 == 0 or step == max_steps:
                db_insert_metric(
                    session.run_id,
                    step=step,
                    loss=round(loss_f, 5),
                    grad_norm=round(grad_norm, 4),
                    lr=curr_lr,
                    psnr=round(psnr, 2),
                    vram_mb=vram_mb,
                    step_ms=round(step_ms, 2),
                    loss_breakdown=breakdown,
                    block_grads=block_grads or None,
                )
                db_update_run_progress(
                    session.run_id,
                    current_step=step,
                    max_steps=max_steps,
                    loss=round(loss_f, 5),
                    psnr=round(psnr, 2),
                )
            await self.broadcast(step_ev)

            if step == 1 or step % sample_every == 0 or step == max_steps:
                sample_np = pred.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
                samp_ev = {
                    "type": "sample_preview",
                    "tab_id": session.tab_id,
                    "run_id": session.run_id,
                    "step": step,
                    "image": _array_to_base64_png(sample_np),
                }
                session.samples.append({"step": step, "image": samp_ev["image"]})
                if len(session.samples) > 16:
                    session.samples = session.samples[-16:]
                await self.broadcast(samp_ev)

            await asyncio.sleep(0.05)

        if ds_selection and steps_completed > 0:
            ds_selection.save_next_cursor(steps_completed * ds_selection.batch_size)

        if forged_count > 0 and save_node is not None:
            await self._emit_log(
                session,
                "info",
                f"[DatasetForge] Exported {forged_count} real items + captions to {save_node.params.get('output_dir', './workspace/datasets/forged_output')}",
            )
