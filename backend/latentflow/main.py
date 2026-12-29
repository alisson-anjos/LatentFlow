from __future__ import annotations

import asyncio
import json
import os
import logging
import mimetypes
import re
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import latentflow.nodes  # noqa: F401
from latentflow import __version__
import latentflow.models  # noqa: F401
from latentflow.engine.training_gate import training_block_reason
from latentflow.core.availability import annotate_template
from latentflow.ai_loop.integrations import get_public_config, save_config, test_integration
from latentflow.api import assistant, dataset_media, model_files, model_locations, node_history, workspace_archives, workspace_downloads
from latentflow.core import GraphCompiler, GraphPayload, NodeRegistry
from latentflow.core import vram
from latentflow.core.arch_specs import get_all_architecture_specs
from latentflow.core.auth import PUBLIC_API_PATHS, cors_origins, get_auth_password, is_auth_enabled, is_origin_allowed, issue_ws_ticket, verify_ws_ticket, verify_credentials, verify_request_auth
from latentflow.training.run_chain import output_root, run_output_folder
from latentflow.core.database import (
    db_clear_finished_runs,
    db_create_run,
    db_delete_run,
    db_finish_run,
    db_get_info,
    db_get_run_detail,
    db_change_sample_exclusion,
    db_insert_metric,
    db_sample_exclusions,
    db_get_run_artifact_scope,
    db_run_trainer_params,
    db_list_runs,
    db_list_workspaces,
    db_save_workspaces,
    db_update_run_progress,
    init_db,
    recover_interrupted_runs,
)
from latentflow.core import computer_browse, fs_listing
from latentflow.core.model_locations import is_location_path, resolve_readable
from latentflow.core.node_validator import IMAGE_EXTS, VIDEO_EXTS, validate_node_config
from latentflow.core.setup_check import setup_issues
from latentflow.engine import TrainingManager, detect_hardware, get_live_system_stats
from latentflow.engine.dataset_stream import get_dataset_cursor, reset_dataset_cursor
from latentflow.models import ModelRegistry

app = FastAPI(
    title="LatentFlow API",
    version=__version__,
    description="Modular node-based generative AI training studio (MiniMax-H3-Image, Qwen-Image-2.1, FLUX.2 Klein, LTX-2.5)",
)

app.include_router(dataset_media.router)
app.include_router(node_history.router)
app.include_router(model_files.router)
app.include_router(model_locations.router)
app.include_router(assistant.router)
app.include_router(workspace_archives.router)
app.include_router(workspace_downloads.router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

trainer = TrainingManager()

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_DIR = REPO_ROOT / "workspace"
TEMPLATES_DIR = REPO_ROOT / "templates"
DATASETS_DIR = WORKSPACE_DIR / "datasets"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

for _sub in ("datasets", "models", "cache", "runs"):
    _sub_path = WORKSPACE_DIR / _sub
    if not _sub_path.is_symlink():  # a symlinked folder is the user's own; never create over it
        _sub_path.mkdir(parents=True, exist_ok=True)

if is_auth_enabled():
    get_auth_password()  # prints the generated password at startup when none is configured

init_db()
recover_interrupted_runs()


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path not in PUBLIC_API_PATHS:
        try:
            verify_request_auth(request)
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    response = await call_next(request)
    if response.headers.get("content-type", "").startswith("text/html"):
        # Revalidate the entry point after deployments; bundled assets have content hashes.
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


class IntegrationTestRequest(BaseModel):
    provider: str
    override: dict[str, Any] | None = None


class NodeValidateRequest(BaseModel):
    node_type: str
    params: dict[str, Any]


class LoginRequest(BaseModel):
    password: str


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "trainer_status": trainer.status,
        "auth_enabled": is_auth_enabled(),
    }


@app.get("/api/auth/status")
def auth_status(request: Request) -> dict:
    enabled = is_auth_enabled()
    authenticated = True
    if enabled:
        try:
            verify_request_auth(request)
        except HTTPException:
            authenticated = False
    return {"auth_enabled": enabled, "authenticated": authenticated}


@app.post("/api/auth/login")
def auth_login(req: LoginRequest, response: Response) -> dict:
    token = verify_credentials(req.password)
    if not token:
        time.sleep(1.0)  # slow down password guessing
        raise HTTPException(status_code=401, detail="Invalid password or access token.")
    response.set_cookie(key="lf_token", value=token, httponly=True, samesite="lax", max_age=86400 * 7)
    return {"ok": True, "token": token}


@app.get("/api/auth/ws-ticket")
def auth_ws_ticket() -> dict:
    return {"ticket": issue_ws_ticket()}


@app.get("/api/hardware")
def get_hardware() -> dict:
    return detect_hardware()


@app.get("/api/system")
def system_summary() -> dict:
    """The machine in the flat form the Issue Report, the MCP server and the assistant read."""
    stats = get_live_system_stats()
    gpus = [{"name": g.get("name"), "memory_used_mb": g.get("vram_used_mb"), "memory_total_mb": g.get("vram_total_mb"),
             "utilization_pct": g.get("util_pct"), "temperature_c": g.get("temp_c"), "power_w": g.get("power_w")}
            for g in stats.get("gpus", [])]
    return {"gpus": gpus, "ram_used_gb": stats.get("ram", {}).get("used_gb"), "ram_total_gb": stats.get("ram", {}).get("total_gb"),
            "cpu_percent": stats.get("cpu", {}).get("pct")}


@app.get("/api/system/live")
def system_live() -> dict:
    stats = get_live_system_stats()
    studio = {gpu["index"]: gpu for gpu in vram.usage()}
    for gpu in stats.get("gpus", []):  # the part of the used memory that is the Studio's own
        own = studio.get(gpu.get("index"))
        if own:
            gpu["studio_allocated_mb"], gpu["studio_reserved_mb"] = own["allocated_mb"], own["reserved_mb"]
    stats["studio_busy"] = trainer.status == "running"
    return stats


@app.post("/api/system/free-vram")
async def free_vram() -> dict:
    """Free the GPU memory the Studio still holds from finished runs. Never restarts anything; refused while a
    run is active (its models are in use)."""
    if trainer.status == "running":
        raise HTTPException(status_code=409, detail="A run is active: stop it first.")
    return await asyncio.to_thread(vram.free, [trainer.release_between_runs])


@app.get("/api/nodes")
def list_nodes() -> list[dict]:
    return [spec.model_dump() for spec in NodeRegistry.list_specs()]


@app.get("/api/models")
def list_models() -> list[dict]:
    return [desc.model_dump() for desc in ModelRegistry.list_descriptors()]


@app.get("/api/architectures")
def list_architectures() -> dict:
    return get_all_architecture_specs()


from latentflow.core.custom_modules import (
    create_custom_modules_router,
    discover_and_load_custom_modules,
    get_custom_module_templates,
    mount_custom_module_routers,
)

# Auto-load community custom_modules/ (and workspace/custom_modules/) at startup
discover_and_load_custom_modules()
app.include_router(create_custom_modules_router())


@app.get("/api/architect/presets")
def architect_presets(scale: str = "full") -> list[dict]:
    from latentflow.architect.graph_inspect import list_preset_summaries

    return list_preset_summaries(scale=scale)


@app.post("/api/architect/inspect")
def architect_inspect(payload: dict) -> dict:
    from latentflow.architect.graph_inspect import inspect_graph

    return inspect_graph(payload.get("nodes") or [], payload.get("edges") or [], live=True)


@app.post("/api/architect/inspect-file")
def architect_inspect_file(payload: dict) -> dict:
    """Zero-VRAM header inspection of ANY local .safetensors file for the Side-by-Side Comparator."""
    from latentflow.architect.blueprint import inspect_blueprint
    from latentflow.architect.presets import infer_blueprint_from_safetensors

    raw = str(payload.get("path") or "").strip()
    scale = str(payload.get("scale") or "full")
    if not raw:
        raise HTTPException(status_code=400, detail="Provide a path to a .safetensors file.")
    p = Path(raw)
    if not p.is_absolute():
        cand = WORKSPACE_DIR / raw
        p = cand if cand.is_file() else (REPO_ROOT / raw)
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {raw}")
    from latentflow.architect.module_tree import checkpoint_structure
    from latentflow.architect.presets import describe_safetensors

    bp = infer_blueprint_from_safetensors(p, scale=scale)
    return {"preset": p.name, "path": str(p), "scale": scale, "blueprint": bp.model_dump(), "summary": inspect_blueprint(bp),
            "source_file": {**describe_safetensors(p), "structure": checkpoint_structure(p)}}


@app.get("/api/templates")
def list_templates() -> list[dict]:
    items = []
    if TEMPLATES_DIR.exists():
        for path in sorted(TEMPLATES_DIR.glob("*.json")):
            try:
                items.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
    items.extend(get_custom_module_templates())
    annotated = []
    for item in items:
        try:
            annotated.append(annotate_template(item))
        except Exception as exc:  # one malformed template must not empty the whole gallery
            logging.getLogger("latentflow").warning("Skipping template %r: %s", item.get("id") if isinstance(item, dict) else item, exc)
    return annotated


@app.get("/api/datasets")
def list_datasets() -> list[dict]:
    if not DATASETS_DIR.exists():
        return []
    result = []
    for d in sorted(DATASETS_DIR.iterdir()):
        if not d.is_dir():
            continue
        imgs = sum(1 for f in d.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        vids = sum(1 for f in d.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXTS)
        txts = sum(1 for f in d.rglob("*.txt") if f.is_file())
        result.append(
            {
                "name": d.name,
                "path": str(d),
                "images": imgs,
                "videos": vids,
                "captions": txts,
            }
        )
    return result


@app.post("/api/datasets/upload")
async def upload_dataset(
    dataset_name: str = Form("uploaded_dataset"),
    files: list[UploadFile] = File(...),
) -> dict:
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", dataset_name.strip()) or "uploaded_dataset"
    target_dir = DATASETS_DIR / safe_name
    target_dir.mkdir(parents=True, exist_ok=True)

    def save_and_count() -> tuple[int, int, int, int]:  # copies, unzips and counts: off the event loop
        saved_files = 0
        for uf in files:
            fname = Path(uf.filename or "file").name
            dest = target_dir / fname
            with dest.open("wb") as out:
                shutil.copyfileobj(uf.file, out)

            if dest.suffix.lower() == ".zip" and zipfile.is_zipfile(dest):
                with zipfile.ZipFile(dest, "r") as zf:
                    for member in zf.namelist():
                        # Prevent path traversal
                        member_path = Path(member)
                        if member_path.is_absolute() or ".." in member_path.parts:
                            continue
                        if not member.endswith("/"):
                            out_file = target_dir / member_path.name
                            with zf.open(member) as src, out_file.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                                saved_files += 1
                dest.unlink(missing_ok=True)
            else:
                saved_files += 1

        imgs = sum(1 for f in target_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        vids = sum(1 for f in target_dir.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXTS)
        txts = sum(1 for f in target_dir.rglob("*.txt") if f.is_file())
        return saved_files, imgs, vids, txts

    saved_files, imgs, vids, txts = await asyncio.to_thread(save_and_count)

    return {
        "ok": True,
        "dataset_name": safe_name,
        "path": str(target_dir),
        "saved_files": saved_files,
        "images": imgs,
        "videos": vids,
        "captions": txts,
    }


@app.post("/api/node/validate")
async def validate_single_node(req: NodeValidateRequest) -> dict:
    return await validate_node_config(req.node_type, req.params)


@app.get("/api/dataset/cursor/{node_id}")
def get_cursor(node_id: str) -> dict:
    return get_dataset_cursor(node_id)


@app.post("/api/dataset/reset-cursor/{node_id}")
def reset_cursor(node_id: str) -> dict:
    return {"ok": True, "cursor": reset_dataset_cursor(node_id)}


@app.post("/api/validation/upload-ref")
async def upload_validation_ref(file: UploadFile = File(...)) -> dict[str, Any]:
    """Uploads a reference image/video/audio for ValidationSampler and returns its saved path & lightweight WebP preview URL."""
    import uuid
    from urllib.parse import quote

    refs_dir = Path(__file__).resolve().parents[2] / "workspace" / "validation_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    orig_name = Path(file.filename or "ref.png").name
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", orig_name)
    dest = refs_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    data = await file.read()
    dest.write_bytes(data)

    ext = dest.suffix.lower()
    is_img = ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    rel_path = f"./workspace/validation_refs/{dest.name}"
    return {
        "filename": orig_name,
        "path": rel_path,
        "kind": "image" if is_img else ("video" if ext in {".mp4", ".mov", ".webm"} else "audio"),
        "preview_url": f"/api/dataset/image?path={quote(str(dest), safe='')}&max_size=256" if is_img else None,
    }


@app.get("/api/integrations")
def get_integrations() -> dict:
    return get_public_config()


@app.post("/api/integrations")
def update_integrations(payload: dict[str, dict[str, Any]]) -> dict:
    return save_config(payload)


@app.post("/api/integrations/test")
async def run_integration_test(req: IntegrationTestRequest) -> dict:
    return await test_integration(req.provider, req.override)


@app.post("/api/graph/validate")
def validate_graph(graph: GraphPayload) -> dict:
    result = GraphCompiler.validate(graph)
    result.issues.extend(setup_issues(graph.nodes))
    result.valid = not any(issue.level == "error" for issue in result.issues)
    return result.model_dump()


@app.get("/api/runs")
def list_runs() -> dict:
    return trainer.list_runs()


@app.post("/api/runs/external/start")
async def external_run_start(payload: dict[str, Any]) -> dict:
    """Register an external training script (e.g. MAGI-2 Reflow trainer) for live Studio UI telemetry."""
    import uuid
    from latentflow.engine.runner import RunSession

    init_db()
    tab_id = str(payload.get("tab_id") or "tab_magi2_reflow")
    run_id = str(payload.get("run_id") or uuid.uuid4().hex[:10])
    workflow_name = str(payload.get("workflow_name") or "MAGI-2 W4A8 Reflow 6-Step")
    modality = str(payload.get("modality") or "video")
    max_steps = int(payload.get("max_steps") or 100)
    backend_engine = str(payload.get("backend_engine") or "MAGI-2 Reflow (live)")
    session = RunSession(
        tab_id=tab_id,
        run_id=run_id,
        workflow_name=workflow_name,
        modality=modality,
        status="running",
        backend_engine=backend_engine,
    )
    trainer._sessions[tab_id] = session
    db_create_run(
        run_id=run_id,
        tab_id=tab_id,
        workflow_name=workflow_name,
        modality=modality,
        status="running",
        max_steps=max_steps,
        summary=dict(payload.get("summary") or {"steps": max_steps}),
        graph=payload.get("graph"),
    )
    event = {
        "type": "run_started",
        "tab_id": tab_id,
        "run_id": run_id,
        "workflow_name": workflow_name,
        "modality": modality,
        "max_steps": max_steps,
        "backend_engine": backend_engine,
    }
    await trainer.broadcast(event)
    return {"ok": True, "tab_id": tab_id, "run_id": run_id}


@app.post("/api/runs/external/step")
async def external_run_step(payload: dict[str, Any]) -> dict:
    tab_id = str(payload.get("tab_id") or "tab_magi2_reflow")
    session = trainer._sessions.get(tab_id)
    if session is None:
        return {"ok": False, "error": "unknown_tab"}
    run_id = str(payload.get("run_id") or session.run_id)
    step = int(payload.get("step", 0))
    max_steps = int(payload.get("max_steps", 0))
    loss = float(payload.get("loss", 0.0))
    grad_norm = float(payload.get("grad_norm", 0.0))
    lr = float(payload.get("lr", 0.0))
    psnr = float(payload.get("psnr", 0.0))
    vram_mb = int(payload.get("vram_mb", 0))
    step_ms = float(payload.get("step_ms", 0.0))
    gpu_temp = payload.get("gpu_temp")
    gpu_power = payload.get("gpu_power")
    sample_name = str(payload.get("sample_name") or "")
    loss_breakdown = dict(payload.get("loss_breakdown") or {})
    per_node = dict(payload.get("per_node") or {})
    event = {
        "type": "step_metrics",
        "tab_id": tab_id,
        "run_id": run_id,
        "step": step,
        "max_steps": max_steps,
        "loss": round(loss, 5),
        "grad_norm": round(grad_norm, 4),
        "lr": lr,
        "psnr": round(psnr, 2),
        "vram_mb": vram_mb,
        "step_ms": round(step_ms, 1),
        "sample_name": sample_name,
        "loss_breakdown": loss_breakdown,
        "per_node": per_node,
    }
    if gpu_temp is not None:
        event["gpu_temp"] = gpu_temp
    if gpu_power is not None:
        event["gpu_power"] = gpu_power
    if session.metrics:
        session.metrics[-1] = {**session.metrics[-1], "per_node": {}}
    session.metrics = (session.metrics + [event])[-200:]
    db_insert_metric(
        run_id,
        step=step,
        loss=round(loss, 5),
        grad_norm=round(grad_norm, 4),
        lr=lr,
        psnr=round(psnr, 2),
        vram_mb=vram_mb,
        step_ms=round(step_ms, 1),
        sample_name=sample_name,
        gpu_temp=gpu_temp,
        gpu_power=gpu_power,
        loss_breakdown=loss_breakdown,
    )
    db_update_run_progress(
        run_id,
        current_step=step,
        max_steps=max_steps,
        loss=round(loss, 5),
        psnr=round(psnr, 2),
        backend_engine=session.backend_engine or "MAGI-2 Reflow (live)",
    )
    await trainer.broadcast(event)
    return {"ok": True}


@app.post("/api/runs/external/log")
async def external_run_log(payload: dict[str, Any]) -> dict:
    import time as _time

    tab_id = str(payload.get("tab_id") or "tab_magi2_reflow")
    session = trainer._sessions.get(tab_id)
    if session is None:
        return {"ok": False, "error": "unknown_tab"}
    run_id = str(payload.get("run_id") or session.run_id)
    entry = {
        "type": "log",
        "tab_id": tab_id,
        "run_id": run_id,
        "level": str(payload.get("level") or "info"),
        "message": str(payload.get("message") or ""),
        "timestamp": _time.time(),
    }
    session.logs = (session.logs + [entry])[-200:]
    await trainer.broadcast(entry)
    return {"ok": True}


@app.post("/api/runs/external/finish")
async def external_run_finish(payload: dict[str, Any]) -> dict:
    tab_id = str(payload.get("tab_id") or "tab_magi2_reflow")
    session = trainer._sessions.get(tab_id)
    if session is None:
        return {"ok": False, "error": "unknown_tab"}
    status = str(payload.get("status") or "completed")
    error_message = payload.get("error_message")
    session.status = status
    db_finish_run(session.run_id, status=status, error_message=error_message)
    ev_type = "run_completed" if status == "completed" else "run_error"
    await trainer.broadcast(
        {"type": ev_type, "tab_id": tab_id, "run_id": session.run_id, "status": status, "message": error_message or status}
    )
    return {"ok": True}


@app.get("/api/runs/history")
def list_runs_history(limit: int = 50) -> list[dict]:
    return db_list_runs(limit=max(1, min(limit, 200)))


@app.delete("/api/runs/history/finished")
def clear_finished_history() -> dict:
    deleted = db_clear_finished_runs()
    return {"deleted": deleted}


class AtlasSampling(BaseModel):
    interval: int


@app.get("/api/runs/{run_id}/atlas/sampling")
@app.put("/api/runs/{run_id}/atlas/sampling")
async def atlas_sampling(run_id: str, request: Request, settings: AtlasSampling | None = None) -> dict:
    session = next((s for s in trainer._sessions.values() if s.run_id == run_id), None)
    if session is None or session.atlas_interval is None:
        raise HTTPException(status_code=404, detail="Atlas sampling unavailable")
    if request.method == "PUT":
        if session.status != "running":
            raise HTTPException(status_code=409, detail="Training is no longer active")
        if settings is None or settings.interval not in (0, 1, 10, 50, 100):
            raise HTTPException(status_code=422, detail="Invalid sampling interval")
        session.atlas_interval = settings.interval
    return {"interval": session.atlas_interval}


@app.get("/api/runs/{run_id}/atlas/replay")
async def get_atlas_replay(run_id: str, after: int = 0) -> Response:
    session = next((s for s in trainer._sessions.values() if s.run_id == run_id), None)
    if session is None:
        raise HTTPException(status_code=404, detail="Run unavailable")
    return Response(session.atlas_replay.since(after), media_type="application/json",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/runs/{run_id}/atlas/trace")
async def get_atlas_trace(run_id: str) -> dict:
    session = next((s for s in trainer._sessions.values() if s.run_id == run_id), None)
    if session is None or session.atlas_trace is None:
        raise HTTPException(status_code=404, detail="No trace available")
    return session.atlas_trace


@app.get("/api/runs/{run_id}/atlas")
async def get_model_atlas(run_id: str) -> list[dict]:
    session = next((s for s in trainer._sessions.values() if s.run_id == run_id), None)
    if session is None or session.model_atlas is None:
        raise HTTPException(status_code=404, detail="Model Atlas unavailable")
    return session.model_atlas


@app.get("/api/runs/{run_id}")
def get_run_detail(run_id: str) -> dict:
    detail = db_get_run_detail(run_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    live = next((s for s in trainer._sessions.values() if s.run_id == run_id), None)
    if live is not None:
        if live.logs and not detail.get("logs"):
            detail["logs"] = list(live.logs)
        if live.samples and not detail.get("samples"):
            detail["samples"] = list(live.samples)
        if live.metrics and not detail.get("metrics"):
            detail["metrics"] = list(live.metrics)
    return detail


@app.post("/api/alignment/export-video")
async def export_alignment_video(payload: dict) -> Response:
    import asyncio
    from latentflow.engine.alignment_video import render_alignment_video_mp4

    frames = payload.get("frames") or []
    run_id = str(payload.get("run_id") or "").strip()
    if run_id:
        detail = db_get_run_detail(run_id)
        if detail and detail.get("metrics"):
            db_frames = [
                {"step": m["step"], "alignment_points": m["alignment_points"]}
                for m in detail["metrics"]
                if m.get("alignment_points")
            ]
            if len(db_frames) > len(frames):
                frames = db_frames
    if not isinstance(frames, list) or not frames:
        raise HTTPException(status_code=400, detail="Provide at least one alignment frame.")
    by_cosine = bool(payload.get("by_cosine", False))
    show_labels = bool(payload.get("show_labels", True))
    show_trails = bool(payload.get("show_trails", True))
    show_lines = bool(payload.get("show_lines", True))
    auto_orbit = bool(payload.get("auto_orbit", True))
    query = str(payload.get("query", "") or "")
    camera_yaw = float(payload.get("camera_yaw", 0.58))
    camera_pitch = float(payload.get("camera_pitch", 0.36))
    camera_zoom = float(payload.get("camera_zoom", 1.0))
    try:
        mp4_bytes = await asyncio.to_thread(
            render_alignment_video_mp4,
            frames,
            by_cosine=by_cosine,
            show_labels=show_labels,
            show_trails=show_trails,
            show_lines=show_lines,
            auto_orbit=auto_orbit,
            query=query,
            camera_yaw=camera_yaw,
            camera_pitch=camera_pitch,
            camera_zoom=camera_zoom,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to render alignment video: {exc}") from exc
    return Response(
        content=mp4_bytes,
        media_type="video/mp4",
        headers={"Content-Disposition": 'attachment; filename="alignment_3d_hd.mp4"'},
    )


@app.get("/api/runs/{run_id}/sample-exclusions")
def get_sample_exclusions(run_id: str) -> dict:
    scope = db_get_run_artifact_scope(run_id)
    if scope is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"sample_exclusions": db_sample_exclusions(scope["tab_id"])}


@app.put("/api/runs/{run_id}/sample-exclusions")
def change_sample_exclusion(run_id: str, step: int, path: str, exclude: bool) -> dict:
    exclusions = db_change_sample_exclusion(run_id, step, path, exclude)
    if exclusions is None:
        raise HTTPException(status_code=404, detail="This target was not recorded at that step.")
    return {"sample_exclusions": exclusions}


@app.delete("/api/runs/{tab_id}/failure")
def clear_run_failure(tab_id: str) -> dict:
    return {"cleared": trainer.clear_failure(tab_id)}


@app.delete("/api/runs/{run_id}")
def delete_run_history(run_id: str) -> dict:
    removed = db_delete_run(run_id)
    return {"removed": removed}


@app.get("/api/workspaces")
def get_workspaces() -> list[dict]:
    return db_list_workspaces()


@app.put("/api/workspaces")
def save_workspaces(tabs: list[dict[str, Any]]) -> dict:
    count = db_save_workspaces(tabs)
    return {"saved": count}


@app.post("/api/workspaces/push")
async def push_workspace_to_ui(payload: dict[str, Any]) -> dict:
    """Create or update a workflow tab in SQLite and broadcast it live to connected browser UIs (used by MCP / AI tools)."""
    import uuid
    tab_id = str(payload.get("tab_id") or f"mcp_{uuid.uuid4().hex[:8]}").strip()
    name = str(payload.get("name") or "AI Generated Workflow").strip()
    modality = str(payload.get("modality") or "image").strip()
    activate = bool(payload.get("activate", True))
    raw_nodes = payload.get("nodes") or []
    raw_edges = payload.get("edges") or []

    saved_nodes: list[dict[str, Any]] = []
    for idx, n in enumerate(raw_nodes):
        if not isinstance(n, dict):
            continue
        pos = n.get("position") or {"x": 60 + (idx % 4) * 340, "y": 80 + (idx // 4) * 260}
        saved_nodes.append(
            {
                "id": str(n.get("id") or f"node_{idx + 1}"),
                "kind": n.get("kind") or "latentNode",
                "specType": n.get("specType") or n.get("type"),
                "position": {"x": float(pos.get("x", 0)), "y": float(pos.get("y", 0))},
                "params": dict(n.get("params") or {}),
                "collapsed": bool(n.get("collapsed", False)),
            }
        )

    saved_edges: list[dict[str, Any]] = []
    for idx, e in enumerate(raw_edges):
        if not isinstance(e, dict):
            continue
        saved_edges.append(
            {
                "id": str(e.get("id") or f"e_mcp_{idx + 1}"),
                "source": str(e.get("source", "")),
                "sourceHandle": e.get("sourceHandle") or e.get("source_handle"),
                "target": str(e.get("target", "")),
                "targetHandle": e.get("targetHandle") or e.get("target_handle"),
                "type": "animated",
            }
        )

    existing = db_list_workspaces()
    new_entry = {
        "tab_id": tab_id,
        "name": name,
        "modality": modality,
        "is_active": activate,
        "graph": {"nodes": saved_nodes, "edges": saved_edges},
    }
    merged: list[dict[str, Any]] = []
    replaced = False
    for row in existing:
        if row.get("tab_id") == tab_id:
            merged.append(new_entry)
            replaced = True
        else:
            r_copy = dict(row)
            if activate:
                r_copy["is_active"] = False
            merged.append(r_copy)
    if not replaced:
        merged.append(new_entry)
    db_save_workspaces(merged)

    ui_tab = {
        "id": tab_id,
        "name": name,
        "modality": modality,
        "nodes": saved_nodes,
        "edges": saved_edges,
    }
    await trainer.broadcast({"type": "workspace_pushed", "tab": ui_tab, "activate": activate})
    return {"status": "pushed", "tab_id": tab_id, "nodes": len(saved_nodes), "edges": len(saved_edges)}


@app.get("/api/db/info")
def get_db_info() -> dict:
    return db_get_info()


def _run_output_roots() -> list[Path]:
    """Output Directories that runs of this Studio trained into, also outside the workspace (a Trainer Engine
    may point anywhere); a filesystem root or the home folder itself is never scanned."""
    roots: list[Path] = []
    for params in db_run_trainer_params():
        root = output_root(params, WORKSPACE_DIR).resolve()
        if root == Path(root.anchor) or root == Path.home().resolve() or root in roots:
            continue
        roots.append(root)
    return roots


def _allowed_checkpoint_roots() -> list[Path]:
    fixed = [WORKSPACE_DIR / "runs", WORKSPACE_DIR / "platos_keys", WORKSPACE_DIR / "backups", WORKSPACE_DIR / "checkpoints"]
    resolved = [r.resolve() for r in fixed]
    # an output folder inside one already listed would list its files twice
    return fixed + [r for r in _run_output_roots() if not any(r.is_relative_to(f) for f in resolved)]


def _checkpoint_rel_path(resolved: Path, ws_root: Path) -> str:
    """How the API names a checkpoint: relative to the workspace, or absolute when it was written outside it."""
    return str(resolved.relative_to(ws_root)) if resolved.is_relative_to(ws_root) else str(resolved)


def _allowed_storage_roots() -> dict[str, Path]:
    return {
        "models": WORKSPACE_DIR / "models",
        "runs": WORKSPACE_DIR / "runs",
        "cache": WORKSPACE_DIR / "cache",
        "platos_keys": WORKSPACE_DIR / "platos_keys",
        "backups": WORKSPACE_DIR / "backups",
        "checkpoints": WORKSPACE_DIR / "checkpoints",
    }


def _checkpoint_output_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    root = WORKSPACE_DIR.parent if path.parts[:1] == (WORKSPACE_DIR.name,) else WORKSPACE_DIR
    return (root / path).resolve()


@app.get("/api/checkpoints")
def list_checkpoints(run_id: str | None = None, output_dir: str | None = None) -> list[dict[str, Any]]:
    """List saved .safetensors LoRAs, Plato's Keys, and optimizer states for 1-click download.
    Optional run_id / output_dir filters results to the active workflow/run.
    """
    ws_root = WORKSPACE_DIR.resolve()
    items: list[dict[str, Any]] = []
    run_id = (run_id or "").strip()
    output_dir = (output_dir or "").strip()
    scope = db_get_run_artifact_scope(run_id) if run_id else None
    output = _checkpoint_output_path(output_dir) if output_dir and not run_id else None
    run_folder = None
    if scope:
        trainer_params = next((dict(n.get("params") or {}) for n in scope["graph"].get("nodes", [])
                               if n.get("type") == "trainer_engine"), None)
        if trainer_params is not None:
            run_folder = run_output_folder(trainer_params, run_id, WORKSPACE_DIR).resolve()
    key_output = None
    if scope and scope["started_at"]:
        key_node = next((node for node in scope["graph"].get("nodes", []) if node["type"] == "platos_key"), None)
        if key_node:
            raw = key_node.get("params", {}).get("output_path", "./workspace/platos_keys/platos_key.safetensors")
            path = Path(raw).expanduser()
            key_output = (WORKSPACE_DIR.parent / path).resolve().with_suffix(".safetensors")
    seen_files: set[Path] = set()
    for root in _allowed_checkpoint_roots():
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if not f.is_file():
                continue
            low = f.name.lower()
            if not (low.endswith(".safetensors") or low.endswith("_state.pt")):
                continue
            try:
                st = f.stat()
                resolved = f.resolve()
                rel = _checkpoint_rel_path(resolved, ws_root)
            except Exception:
                continue
            if resolved in seen_files:
                continue
            seen_files.add(resolved)
            folder = f.parent.name
            during_run = bool(scope and scope["started_at"] and scope["started_at"] <= st.st_mtime
                              and (scope["finished_at"] is None or st.st_mtime <= scope["finished_at"]))
            if run_id and run_id not in resolved.parts[:-1]:
                # without a per-run folder the run's files sit in its Output Directory, told apart by their date
                in_run_folder = run_folder is not None and resolved.parent == run_folder and during_run
                if not (in_run_folder or (key_output == resolved and during_run)):
                    continue
            if output is not None and resolved != output and not resolved.is_relative_to(output):
                continue
            kind = (
                "optimizer_state"
                if low.endswith("_state.pt")
                else ("platos_key" if "platos_keys" in rel else "lora")
            )
            items.append(
                {
                    "filename": f.name,
                    "rel_path": rel,
                    "folder": folder,
                    "parent_dir": str(f.parent.resolve()),
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "modified_at": st.st_mtime,
                    "kind": kind,
                }
            )
    items.sort(key=lambda x: x["modified_at"], reverse=True)
    # Keep all LoRA / Plato's Key .safetensors, but ONLY the latest optimizer state per run folder
    filtered: list[dict[str, Any]] = []
    seen_opt_dirs: set[str] = set()
    for it in items:
        parent_dir = it.pop("parent_dir")
        if it["kind"] == "optimizer_state":
            if parent_dir in seen_opt_dirs:
                continue
            seen_opt_dirs.add(parent_dir)
        filtered.append(it)
    return filtered[:150]


@app.get("/api/checkpoints/download")
def download_checkpoint(path: str) -> FileResponse:
    """Safely stream a saved checkpoint (.safetensors or *_state.pt) to the browser."""
    ws_root = WORKSPACE_DIR.resolve()
    target = (ws_root / path).resolve()
    allowed = [r.resolve() for r in _allowed_checkpoint_roots()]
    if not any(target.is_relative_to(r) for r in allowed):
        raise HTTPException(status_code=403, detail="Access outside checkpoint directories is forbidden.")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {path}")
    return FileResponse(path=str(target), filename=target.name, media_type="application/octet-stream")


@app.delete("/api/checkpoints/file")
async def delete_checkpoint(path: str) -> dict[str, str]:
    if trainer.status != "idle" or trainer.list_queue():
        raise HTTPException(status_code=409, detail="Stop training and clear queued runs before deleting checkpoints.")
    target = (WORKSPACE_DIR.resolve() / path).resolve()
    if not any(target.is_relative_to(root.resolve()) for root in _allowed_checkpoint_roots()):
        raise HTTPException(status_code=403, detail="Access outside checkpoint directories is forbidden.")
    if target.suffix.lower() != ".safetensors" and not target.name.endswith("_state.pt"):
        raise HTTPException(status_code=400, detail="Choose a checkpoint or optimizer state file.")
    try:
        target.unlink()
    except (FileNotFoundError, IsADirectoryError):
        raise HTTPException(status_code=404, detail="Checkpoint file not found.")
    return {"status": "deleted"}


def _infer_shared_dependencies(rel_path: str, filename: str, owner_group: str) -> list[str]:
    """Detect if a text encoder, VAE, or auxiliary weight is shared across multiple model families."""
    text = f"{rel_path}/{filename}".replace("\\", "/").lower()
    is_aux = any(
        k in text
        for k in (
            "/text_encoders/",
            "/clip/",
            "/vae/",
            "t5",
            "gemma",
            "clip_l",
            "umt5",
            "qwen3",
            "qwen2",
            "vae",
            "ae.safetensors",
            "tokenizer",
        )
    )
    if not is_aux:
        return []

    users: list[str] = []
    if "gemma" in text:
        users = ["MiniMax-H3-Image", "MiniMax-H3-Video", "LTX-2.5"]
    elif "t5" in text:
        users = ["LTX-2.5", "FLUX.2-Klein", "Wan-2.x", "Stable Diffusion"]
    elif "qwen3" in text or "qwen2" in text or "qwen" in text:
        users = ["Qwen-Image-2.1", "FLUX.2-Klein", "Z-Image", "MiniMax-H3-Image"]
    elif "clip" in text:
        users = ["FLUX.2-Klein", "Stable Diffusion", "Z-Image"]
    elif "ae.safetensors" in text or "flux" in text and "vae" in text:
        users = ["FLUX.2-Klein", "Z-Image"]
    elif "h3" in text and "vae" in text:
        users = ["MiniMax-H3-Image", "MiniMax-H3-Video"]
    elif "vae" in text:
        users = ["MiniMax-H3-Image", "MiniMax-H3-Video", "LTX-2.5"]

    return [u for u in users if u != owner_group]


def _infer_model_family(rel_path: str, filename: str) -> str:
    """Classify a workspace file into a clean model family group for Storage Manager."""
    text = f"{rel_path}/{filename}".replace("\\", "/").lower()
    if "fl2va" in text or "h3_video" in text or "h3-video" in text or "h3video" in text:
        return "MiniMax-H3-Video"
    if "minimax" in text or "h3_" in text or "h3-" in text or "/h3/" in text:
        return "MiniMax-H3-Image"
    if "flux" in text or "klein" in text:
        return "FLUX.2-Klein"
    if "ltx" in text:
        return "LTX-2.5"
    if "qwen" in text:
        return "Qwen-Image-2.1"
    if "z-image" in text or "z_image" in text or "zimage" in text:
        return "Z-Image"
    if "wan2" in text or "wan_" in text or "wan-" in text:
        return "Wan-2.x"
    if "platos" in text or "plato" in text:
        return "Plato's Key"
    if "sdxl" in text or "sd3" in text:
        return "Stable Diffusion"
    return "Other"


class DeleteBatchRequest(BaseModel):
    paths: list[str]


@app.get("/api/storage")
def get_storage_overview() -> dict[str, Any]:
    """Return disk space info and categorized workspace files (models, checkpoints, cache, keys)."""
    ws_root = WORKSPACE_DIR.resolve()
    ws_root.mkdir(parents=True, exist_ok=True)
    du = shutil.disk_usage(ws_root)
    files: list[dict[str, Any]] = []
    category_bytes: dict[str, int] = {k: 0 for k in _allowed_storage_roots()}
    model_group_bytes: dict[str, int] = {}

    for cat, root in _allowed_storage_roots().items():
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if not f.is_file():
                continue
            try:
                st = f.stat()
                rel = str(f.resolve().relative_to(ws_root))
            except Exception:
                continue
            mgroup = _infer_model_family(rel, f.name)
            shared_with = _infer_shared_dependencies(rel, f.name, mgroup)
            category_bytes[cat] = category_bytes.get(cat, 0) + st.st_size
            model_group_bytes[mgroup] = model_group_bytes.get(mgroup, 0) + st.st_size
            files.append(
                {
                    "filename": f.name,
                    "rel_path": rel,
                    "folder": f.parent.name,
                    "category": cat,
                    "model_group": mgroup,
                    "shared_with": shared_with,
                    "size_bytes": st.st_size,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "modified_at": st.st_mtime,
                }
            )

    files.sort(key=lambda x: (x["size_bytes"], x["modified_at"]), reverse=True)
    total_ws_bytes = sum(category_bytes.values())
    model_groups = sorted(
        [
            {"name": name, "size_mb": round(b / (1024 * 1024), 2)}
            for name, b in model_group_bytes.items()
        ],
        key=lambda x: x["size_mb"],
        reverse=True,
    )
    return {
        "disk": {
            "total_gb": round(du.total / (1024**3), 2),
            "used_gb": round(du.used / (1024**3), 2),
            "free_gb": round(du.free / (1024**3), 2),
            "workspace_gb": round(total_ws_bytes / (1024**3), 2),
        },
        "categories_mb": {k: round(v / (1024 * 1024), 2) for k, v in category_bytes.items()},
        "model_groups": model_groups,
        "files": files[:300],
        "total_files": len(files),
    }


@app.post("/api/storage/delete-batch")
def delete_storage_batch(req: DeleteBatchRequest) -> dict[str, Any]:
    """Safely delete multiple workspace files (e.g. an entire model family group)."""
    ws_root = WORKSPACE_DIR.resolve()
    allowed = [r.resolve() for r in _allowed_storage_roots().values()]
    deleted = 0
    freed_bytes = 0
    for rel_path in req.paths:
        target = (ws_root / rel_path).resolve()
        if not any(target.is_relative_to(r) for r in allowed):
            raise HTTPException(status_code=403, detail=f"Forbidden path: {rel_path}")
        if target.suffix.lower() == ".db":
            raise HTTPException(status_code=403, detail="Database files cannot be deleted.")
        if target.is_file():
            freed_bytes += target.stat().st_size
            target.unlink()
            deleted += 1
    return {
        "status": "deleted",
        "deleted_files": deleted,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }


@app.delete("/api/storage/file")
def delete_storage_file(path: str) -> dict[str, Any]:
    """Safely delete a model, cache file, or checkpoint inside allowed workspace directories."""
    ws_root = WORKSPACE_DIR.resolve()
    target = (ws_root / path).resolve()
    allowed = [r.resolve() for r in _allowed_storage_roots().values()]
    if not any(target.is_relative_to(r) for r in allowed):
        raise HTTPException(status_code=403, detail="Cannot delete files outside allowed storage directories.")
    if target.suffix.lower() == ".db":
        raise HTTPException(status_code=403, detail="Database files cannot be deleted from storage manager.")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    freed_bytes = target.stat().st_size
    target.unlink()
    return {
        "status": "deleted",
        "rel_path": path,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }


@app.post("/api/storage/clear-cache")
def clear_storage_cache() -> dict[str, Any]:
    """Clear cached latent/embedding files in workspace/cache without touching models or runs."""
    cache_root = (WORKSPACE_DIR / "cache").resolve()
    if not cache_root.exists():
        return {"status": "ok", "deleted_files": 0, "freed_mb": 0.0}
    deleted = 0
    freed = 0
    for f in list(cache_root.rglob("*")):
        if f.is_file():
            try:
                freed += f.stat().st_size
                f.unlink()
                deleted += 1
            except Exception:
                pass
    return {"status": "ok", "deleted_files": deleted, "freed_mb": round(freed / (1024 * 1024), 2)}


def _resolve_workspace_subpath(rel: str | None) -> Path:
    """Safely resolve a relative path jailed strictly inside WORKSPACE_DIR."""
    if is_location_path(rel or ""):
        raise HTTPException(status_code=403, detail="Model locations are read-only.")
    ws_root = WORKSPACE_DIR.resolve()
    ws_root.mkdir(parents=True, exist_ok=True)
    raw = (rel or "").strip().replace("\\", "/")
    for prefix in ("./workspace/", "workspace/", "./workspace", "workspace"):
        if raw == prefix:
            raw = ""
            break
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    raw = raw.lstrip("/")
    target = (ws_root / raw).resolve() if raw else ws_root
    if target != ws_root and not target.is_relative_to(ws_root):
        raise HTTPException(status_code=403, detail="Access outside workspace directory is forbidden.")
    return target


class MkdirRequest(BaseModel):
    parent_path: str = ""
    folder_name: str


def _browse_start(path: str, ws_root: Path) -> Path:
    """The folder to show for a path typed in a field: the folder itself, the folder of a file, or the nearest folder
    that exists above a path not written yet (an output file). An absolute path inside the workspace is used as is;
    one outside it, which cannot be browsed, opens the workspace root."""
    raw = (path or "").strip().replace("\\", "/")
    candidate = Path(raw).expanduser() if raw else None
    if candidate is not None and candidate.is_absolute():
        resolved = candidate.resolve()
        if not (resolved == ws_root or resolved.is_relative_to(ws_root)):
            return ws_root
        target = resolved
    else:  # a relative path climbing out of the workspace is refused (403)
        target = _resolve_workspace_subpath(path)
    while target != ws_root and not target.is_dir():
        target = target.parent
        if not (target == ws_root or target.is_relative_to(ws_root)):
            return ws_root
    return target


def _follow_workspace_link(path: str, ws_root: Path) -> str:
    """The real folder behind a workspace path that is a link leading out of the workspace (``workspace/models``
    linked to a ComfyUI folder), so it can be shown as a model location when it is one; any other path unchanged."""
    raw = (path or "").strip().replace("\\", "/")
    if not raw or Path(raw).expanduser().is_absolute():
        return path
    for prefix in ("./workspace/", "workspace/"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    if ".." in Path(raw).parts:  # climbing out by "..": refused by the workspace browser, never followed
        return path
    try:
        target = (ws_root / raw.lstrip("/")).resolve()
    except (OSError, RuntimeError, ValueError):
        return path
    return path if target == ws_root or target.is_relative_to(ws_root) else str(target)


def _resolved_inside(path: Path, root: Path) -> bool:
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return resolved == root or resolved.is_relative_to(root)


@app.get("/api/fs/browse")
def browse_workspace_fs(path: str = "", offset: int = 0, limit: int | None = None, q: str = "", sort: str = "name",
                        order: str = "asc", only: str = "") -> dict[str, Any]:
    """Browse directories and files inside WORKSPACE_DIR, a model location or (read-only) another folder of the
    machine. With `limit` the listing is paged (folders first, then files; `next_offset` asks for the next page,
    `q` filters by name, `sort` is name / size / date); without it the first 200 folders and 300 files come back, as
    they always did. `total_dirs`, `total_files` and `counts` are always for the whole folder."""
    params = fs_listing.page_params(offset, limit, q, sort, order, only)
    ws_root = WORKSPACE_DIR.resolve()
    # Ensure standard workspace subdirs exist so cloud users always see clean shortcuts
    for std in ("models", "datasets", "runs", "platos_keys", "cache"):
        std_path = ws_root / std
        if not std_path.is_symlink():
            std_path.mkdir(parents=True, exist_ok=True)

    # the rest of the machine opens only for an absolute path typed or picked outside the workspace; a workspace path
    # (even one that is a link) is never turned into it
    typed = Path((path or "").strip()).expanduser()
    outside = typed.is_absolute() and not _resolved_inside(typed, ws_root)
    shortcuts, external = model_locations.browse(_follow_workspace_link(path, ws_root), [
        {"label": "Workspace", "rel": ""},
        {"label": "Models", "rel": "models"},
        {"label": "Datasets", "rel": "datasets"},
        {"label": "Runs / LoRAs", "rel": "runs"},
        {"label": "Plato's Keys", "rel": "platos_keys"},
        {"label": "Cache", "rel": "cache"},
    ], params, computer=outside)
    if external is not None:  # a read-only model location: absolute paths
        return external
    target = _browse_start(path, ws_root)

    rel_curr = "" if target == ws_root else str(target.relative_to(ws_root)).replace("\\", "/")
    parent_rel = None if target == ws_root else (
        "" if target.parent == ws_root else str(target.parent.relative_to(ws_root)).replace("\\", "/")
    )

    prefix = f"{rel_curr}/" if rel_curr else ""

    def keep(entry: os.DirEntry) -> bool:  # a link must lead to somewhere inside the workspace, as before
        return not entry.is_symlink() or Path(entry.path).resolve().is_relative_to(ws_root)

    def make(entry: os.DirEntry, st: os.stat_result, is_dir: bool) -> dict[str, Any]:
        if entry.is_symlink():
            rel = str(Path(entry.path).resolve().relative_to(ws_root)).replace("\\", "/")
        else:
            rel = prefix + entry.name
        item: dict[str, Any] = {"name": entry.name, "rel_path": rel, "workspace_path": f"./workspace/{rel}",
                                "modified_at": st.st_mtime}
        return item if is_dir else {**item, "size_mb": round(st.st_size / (1024 * 1024), 2)}

    try:
        found_dirs, found_files = fs_listing.scan(target, keep)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to list directory: {exc}")
    listing = fs_listing.page(found_dirs, found_files, params, make)

    notice = computer_browse.explain(path)  # an absolute path outside that could not be opened
    return {
        **({"notice": notice} if notice else {}),
        "current_rel": rel_curr,
        "workspace_path": "./workspace" if not rel_curr else f"./workspace/{rel_curr}",
        "parent_rel": parent_rel,
        "shortcuts": shortcuts,
        **listing,
    }


@app.post("/api/fs/mkdir")
def create_workspace_folder(req: MkdirRequest) -> dict[str, Any]:
    """Create a new folder inside WORKSPACE_DIR."""
    parent = _resolve_workspace_subpath(req.parent_path)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", req.folder_name.strip()).strip("._")
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid folder name.")
    new_dir = (parent / safe_name).resolve()
    ws_root = WORKSPACE_DIR.resolve()
    if not new_dir.is_relative_to(ws_root):
        raise HTTPException(status_code=403, detail="Forbidden folder path.")
    new_dir.mkdir(parents=True, exist_ok=True)
    rel = str(new_dir.relative_to(ws_root)).replace("\\", "/")
    return {"status": "created", "rel_path": rel, "workspace_path": f"./workspace/{rel}"}


@app.delete("/api/fs/delete")
def delete_workspace_entry(path: str) -> dict[str, Any]:
    """Safely delete a file or subfolder inside WORKSPACE_DIR (never allows deleting workspace root or DB)."""
    import shutil

    ws_root = WORKSPACE_DIR.resolve()
    target = _resolve_workspace_subpath(path)
    if target == ws_root or not target.is_relative_to(ws_root):
        raise HTTPException(status_code=403, detail="Cannot delete workspace root.")
    rel = str(target.relative_to(ws_root)).replace("\\", "/")
    protected = {"models", "datasets", "runs", "cache", "platos_keys", "latentflow.db", "latentflow.db-wal", "latentflow.db-shm"}
    if rel in protected:
        raise HTTPException(status_code=403, detail=f"Protected workspace entry: {rel}")
    if not target.exists():
        raise HTTPException(status_code=404, detail="Path not found.")
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    return {"status": "deleted", "rel_path": rel}


class MoveEntriesRequest(BaseModel):
    sources: list[str]
    dest_dir: str = ""


@app.post("/api/fs/move")
def move_workspace_entries(req: MoveEntriesRequest) -> dict[str, Any]:
    """Safely move one or more files/subfolders to another folder inside WORKSPACE_DIR."""
    import shutil

    ws_root = WORKSPACE_DIR.resolve()
    dest = _resolve_workspace_subpath(req.dest_dir)
    if not dest.exists() or not dest.is_dir() or not dest.is_relative_to(ws_root):
        raise HTTPException(status_code=400, detail="Destination folder not found.")

    protected = {"models", "datasets", "runs", "cache", "platos_keys", "latentflow.db", "latentflow.db-wal", "latentflow.db-shm"}
    moved = 0
    errors: list[str] = []
    for raw_src in req.sources:
        try:
            src = _resolve_workspace_subpath(raw_src)
            if src == ws_root or not src.exists() or not src.is_relative_to(ws_root):
                errors.append(f"{raw_src}: not found")
                continue
            rel = str(src.relative_to(ws_root)).replace("\\", "/")
            if rel in protected:
                errors.append(f"{rel}: protected folder")
                continue
            if src.is_dir() and (dest == src or dest.is_relative_to(src)):
                errors.append(f"{rel}: cannot move folder into itself")
                continue
            target = dest / src.name
            if target.resolve() == src.resolve():
                continue
            if target.exists():
                errors.append(f"{src.name}: already exists in destination")
                continue
            shutil.move(str(src), str(target))
            moved += 1
        except Exception as exc:
            errors.append(f"{raw_src}: {exc}")

    return {"status": "ok", "moved": moved, "errors": errors}


@app.get("/api/fs/preview")
def preview_workspace_file(path: str):
    """Preview an image/video/audio (streamed binary) or text/caption/JSON file inside WORKSPACE_DIR, a model location
    or, read-only, any other folder of the machine that may be browsed."""
    ws_root = WORKSPACE_DIR.resolve()
    # read-only; its name and suffix come from the path asked for (HF blobs have none)
    external = resolve_readable(path)
    if external is None:  # elsewhere on the machine only dataset media and captions open
        computer = computer_browse.resolve(path)
        external = computer if computer and computer_browse.readable_file(computer.requested) else None
    target = external.resolved if external else _resolve_workspace_subpath(path)
    if not target.exists() or not target.is_file() or not (external or target.is_relative_to(ws_root)):
        raise HTTPException(status_code=404, detail="File not found.")
    shown = external.requested if external else target
    ext = shown.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg", ".mp4", ".webm", ".mov", ".wav", ".mp3", ".flac", ".ogg"}:
        if not external:
            return FileResponse(str(target))
        # a file the person never imported: an SVG from it must not run script on the Studio's origin
        headers = {"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data:",
                   "X-Content-Type-Options": "nosniff"} if ext == ".svg" else None
        return FileResponse(str(target), media_type=mimetypes.guess_type(shown.name)[0], headers=headers)
    if ext in {".txt", ".json", ".jsonl", ".md", ".yaml", ".yml", ".toml", ".py", ".log", ".csv", ".sh", ".ini", ".cfg"}:
        raw_bytes = target.stat().st_size
        max_chars = 262144  # 256 KB
        with target.open("rb") as handle:
            data = handle.read(max_chars * 4 + 4)  # never the whole file: at most 4 bytes per character
        # as text mode would read it: undecodable bytes dropped, universal newlines
        full = data.decode("utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
        truncated = len(full) > max_chars or raw_bytes > len(data)
        return {
            "kind": "text",
            "name": shown.name,
            "content": full[:max_chars],
            "truncated": truncated,
            "size_bytes": raw_bytes,
        }
    raise HTTPException(status_code=400, detail=f"Preview not supported for {ext or 'this file type'}.")


@app.get("/api/fs/download")
def download_workspace_file(path: str):
    """Download any file inside WORKSPACE_DIR as an attachment."""
    ws_root = WORKSPACE_DIR.resolve()
    target = _resolve_workspace_subpath(path)
    if not target.exists() or not target.is_file() or not target.is_relative_to(ws_root):
        raise HTTPException(status_code=404, detail="File not found.")
    if target.suffix.lower() == ".db":
        raise HTTPException(status_code=403, detail="Cannot download database file directly.")
    return FileResponse(str(target), filename=target.name)


class RenameEntryRequest(BaseModel):
    path: str
    new_name: str


@app.post("/api/fs/rename")
def rename_workspace_entry(req: RenameEntryRequest) -> dict[str, Any]:
    """Safely rename a file or subfolder inside WORKSPACE_DIR."""
    ws_root = WORKSPACE_DIR.resolve()
    src = _resolve_workspace_subpath(req.path)
    if src == ws_root or not src.exists() or not src.is_relative_to(ws_root):
        raise HTTPException(status_code=404, detail="Source path not found.")
    rel = str(src.relative_to(ws_root)).replace("\\", "/")
    protected = {"models", "datasets", "runs", "cache", "platos_keys", "latentflow.db", "latentflow.db-wal", "latentflow.db-shm"}
    if rel in protected:
        raise HTTPException(status_code=403, detail=f"Protected workspace entry: {rel}")

    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", req.new_name.strip()).strip(".")
    if not safe_name or safe_name.endswith(".db"):
        raise HTTPException(status_code=400, detail="Invalid new name.")
    dst = (src.parent / safe_name).resolve()
    if not dst.is_relative_to(ws_root):
        raise HTTPException(status_code=403, detail="Forbidden target path.")
    if dst.exists() and dst != src:
        raise HTTPException(status_code=409, detail=f"'{safe_name}' already exists.")
    src.rename(dst)
    new_rel = str(dst.relative_to(ws_root)).replace("\\", "/")
    return {"status": "renamed", "rel_path": new_rel, "workspace_path": f"./workspace/{new_rel}", "name": dst.name}


class WriteTextFileRequest(BaseModel):
    path: str
    content: str


@app.post("/api/fs/write")
def write_workspace_text_file(req: WriteTextFileRequest) -> dict[str, Any]:
    """Create or save a text/config/caption file inside WORKSPACE_DIR (max 2 MB)."""
    ws_root = WORKSPACE_DIR.resolve()
    if len(req.content.encode("utf-8")) > 2 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Text file exceeds 2 MB limit.")
    target = _resolve_workspace_subpath(req.path)
    if target == ws_root or not target.is_relative_to(ws_root):
        raise HTTPException(status_code=403, detail="Forbidden file path.")
    ext = target.suffix.lower()
    allowed_exts = {".txt", ".json", ".jsonl", ".md", ".yaml", ".yml", ".toml", ".py", ".log", ".csv", ".sh", ".ini", ".cfg"}
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail=f"Writing not allowed for extension '{ext or '(none)'}'.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(req.content, encoding="utf-8")
    rel = str(target.relative_to(ws_root)).replace("\\", "/")
    return {
        "status": "saved",
        "rel_path": rel,
        "workspace_path": f"./workspace/{rel}",
        "size_bytes": target.stat().st_size,
    }


@app.post("/api/fs/copy")
def copy_workspace_entries(req: MoveEntriesRequest) -> dict[str, Any]:
    """Safely copy/duplicate one or more files/subfolders to another folder inside WORKSPACE_DIR."""
    import shutil

    ws_root = WORKSPACE_DIR.resolve()
    dest = _resolve_workspace_subpath(req.dest_dir)
    if not dest.exists() or not dest.is_dir() or not dest.is_relative_to(ws_root):
        raise HTTPException(status_code=400, detail="Destination folder not found.")

    copied = 0
    errors: list[str] = []
    for raw_src in req.sources:
        try:
            src = _resolve_workspace_subpath(raw_src)
            if src == ws_root or not src.exists() or not src.is_relative_to(ws_root):
                errors.append(f"{raw_src}: not found")
                continue
            if src.is_dir() and (dest == src or dest.is_relative_to(src)):
                errors.append(f"{src.name}: cannot copy folder into itself")
                continue
            target = dest / src.name
            # Auto-suffix if copying into same folder or name collides
            if target.exists():
                stem = src.stem if src.is_file() else src.name
                suf = src.suffix if src.is_file() else ""
                idx = 1
                while (dest / f"{stem}_copy{idx if idx > 1 else ''}{suf}").exists():
                    idx += 1
                target = dest / f"{stem}_copy{idx if idx > 1 else ''}{suf}"
            if src.is_dir():
                shutil.copytree(str(src), str(target))
            else:
                shutil.copy2(str(src), str(target))
            copied += 1
        except Exception as exc:
            errors.append(f"{raw_src}: {exc}")

    return {"status": "ok", "copied": copied, "errors": errors}


@app.get("/api/fs/dataset-prompts")
def list_dataset_prompts(path: str = "") -> dict[str, Any]:
    """List paired image + .txt caption samples inside a workspace dataset folder for 1-click Validation Prompt picking."""
    ws_root = WORKSPACE_DIR.resolve()
    clean = path.strip()
    for prefix in ("./workspace/", "workspace/", "/workspace/LatentFlow/workspace/"):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
    target = _resolve_workspace_subpath(clean)
    if target.is_file():
        target = target.parent
    if not target.exists() or not target.is_dir():
        return {"folder": clean, "items": []}

    img_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
    items: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    try:
        entries = sorted(target.iterdir(), key=lambda p: p.name.lower())
        by_stem_img: dict[str, Path] = {}
        for e in entries:
            if e.is_file() and e.suffix.lower() in img_exts:
                by_stem_img[e.stem] = e

        for e in entries:
            if not e.is_file() or e.suffix.lower() != ".txt":
                continue
            caption = e.read_text(encoding="utf-8", errors="ignore").strip()
            if not caption:
                continue
            img = by_stem_img.get(e.stem)
            rel_txt = str(e.resolve().relative_to(ws_root)).replace("\\", "/")
            rel_img = str(img.resolve().relative_to(ws_root)).replace("\\", "/") if img else None
            items.append(
                {
                    "name": img.name if img else e.name,
                    "rel_path": rel_txt,
                    "image_rel_path": rel_img,
                    "caption": caption[:2000],
                }
            )
            seen_stems.add(e.stem)
            if len(items) >= 60:
                break
    except Exception:
        pass

    rel_folder = "" if target == ws_root else str(target.relative_to(ws_root)).replace("\\", "/")
    return {"folder": rel_folder, "items": items}


SAVED_WORKFLOWS_DIR = WORKSPACE_DIR / "workflows"


class SaveWorkflowRequest(BaseModel):
    name: str
    description: str = ""
    modality: str = "image"
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []


@app.get("/api/workflows/saved")
def list_saved_workflows() -> list[dict[str, Any]]:
    """List user-saved custom workflows stored as JSON in ./workspace/workflows/."""
    SAVED_WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for p in sorted(SAVED_WORKFLOWS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            st = p.stat()
            items.append(
                {
                    "id": p.stem,
                    "filename": p.name,
                    "name": str(data.get("name") or p.stem),
                    "description": str(data.get("description") or ""),
                    "modality": str(data.get("modality") or "image"),
                    "node_count": len(data.get("nodes") or []),
                    "edge_count": len(data.get("edges") or []),
                    "updated_at": data.get("updated_at") or st.st_mtime,
                    "nodes": data.get("nodes") or [],
                    "edges": data.get("edges") or [],
                }
            )
        except Exception:
            continue
    return items


@app.post("/api/workflows/saved")
def save_custom_workflow(req: SaveWorkflowRequest) -> dict[str, Any]:
    """Save a custom-named workflow JSON into ./workspace/workflows/."""
    import time as _time

    clean_name = req.name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Workflow name is required.")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", clean_name.lower()).strip("._")[:80] or "workflow"
    SAVED_WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)
    dst = (SAVED_WORKFLOWS_DIR / f"{slug}.json").resolve()
    if not dst.is_relative_to(SAVED_WORKFLOWS_DIR.resolve()):
        raise HTTPException(status_code=403, detail="Invalid workflow path.")

    now = _time.time()
    payload = {
        "id": slug,
        "name": clean_name,
        "description": req.description.strip(),
        "modality": req.modality or "image",
        "updated_at": now,
        "nodes": req.nodes,
        "edges": req.edges,
    }
    dst.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "status": "saved",
        "id": slug,
        "filename": dst.name,
        "name": clean_name,
        "workspace_path": f"./workspace/workflows/{dst.name}",
        "updated_at": now,
    }


@app.delete("/api/workflows/saved/{workflow_id}")
def delete_saved_workflow(workflow_id: str) -> dict[str, Any]:
    """Delete a user-saved custom workflow from ./workspace/workflows/."""
    safe_id = re.sub(r"[^a-zA-Z0-9._-]+", "", workflow_id)
    target = (SAVED_WORKFLOWS_DIR / f"{safe_id}.json").resolve()
    if not target.is_relative_to(SAVED_WORKFLOWS_DIR.resolve()) or not target.exists():
        raise HTTPException(status_code=404, detail="Saved workflow not found.")
    target.unlink()
    return {"status": "deleted", "id": safe_id}


def _extract_zip_into(archive: Path, dest_dir: Path) -> int:
    """Unpack an uploaded .zip into its folder (members that would land outside it are skipped) and delete it; the
    number of files written. Blocking: callers run it in a thread so a big archive does not freeze the Studio."""
    extracted = 0
    root = dest_dir.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_dst = (dest_dir / member.filename).resolve()
            if not member_dst.is_relative_to(root):
                continue
            member_dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, member_dst.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            extracted += 1
    archive.unlink(missing_ok=True)
    return extracted


@app.post("/api/fs/upload")
async def upload_workspace_files(
    target_dir: str = Form(""),
    extract_zip: bool = Form(True),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    """Upload files (models, checkpoints, images, videos, captions, or .zip datasets) directly into WORKSPACE_DIR."""
    dest_dir = _resolve_workspace_subpath(target_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    ws_root = WORKSPACE_DIR.resolve()

    saved: list[dict[str, Any]] = []
    extracted_count = 0

    for up in files:
        raw_name = Path(up.filename or "upload.bin").name
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name)
        if not safe_name or safe_name.endswith(".db"):
            continue
        dst = (dest_dir / safe_name).resolve()
        if not dst.is_relative_to(ws_root):
            raise HTTPException(status_code=403, detail="Forbidden upload path.")

        total_bytes = 0
        with dst.open("wb") as out:
            while True:
                chunk = await up.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                total_bytes += len(chunk)

        if extract_zip and dst.suffix.lower() == ".zip":
            try:
                extracted_count += await asyncio.to_thread(_extract_zip_into, dst, dest_dir)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to extract zip {safe_name}: {exc}")
        else:
            rel = str(dst.relative_to(ws_root)).replace("\\", "/")
            saved.append(
                {
                    "filename": safe_name,
                    "rel_path": rel,
                    "workspace_path": f"./workspace/{rel}",
                    "size_mb": round(total_bytes / (1024 * 1024), 2),
                }
            )

    rel_dir = "" if dest_dir == ws_root else str(dest_dir.relative_to(ws_root)).replace("\\", "/")
    return {
        "status": "uploaded",
        "target_workspace_path": "./workspace" if not rel_dir else f"./workspace/{rel_dir}",
        "saved": saved,
        "extracted_count": extracted_count,
    }


@app.post("/api/fs/upload-chunk")
async def upload_workspace_chunk(
    upload_id: str = Form(...),
    target_dir: str = Form(""),
    filename: str = Form(...),
    chunk_index: int = Form(...),
    total_chunks: int = Form(...),
    extract_zip: bool = Form(True),
    chunk: UploadFile = File(...),
) -> dict[str, Any]:
    """Chunked upload endpoint (e.g. 16 MB chunks) to bypass Cloudflare/RunPod 100 MB HTTP proxy limits."""
    if total_chunks < 1 or chunk_index < 0 or chunk_index >= total_chunks:
        raise HTTPException(status_code=400, detail="Invalid chunk_index / total_chunks.")
    dest_dir = _resolve_workspace_subpath(target_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    ws_root = WORKSPACE_DIR.resolve()

    safe_uid = re.sub(r"[^a-zA-Z0-9_-]+", "", upload_id)[:48] or "upload"
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename).name)
    if not safe_name or safe_name.endswith(".db"):
        raise HTTPException(status_code=400, detail="Invalid or forbidden filename.")

    dst = (dest_dir / safe_name).resolve()
    tmp = (dest_dir / f".{safe_uid}_{safe_name}.part").resolve()
    if not dst.is_relative_to(ws_root) or not tmp.is_relative_to(ws_root):
        raise HTTPException(status_code=403, detail="Forbidden upload path.")

    mode = "wb" if chunk_index == 0 else "ab"
    with tmp.open(mode) as out:
        while True:
            buf = await chunk.read(2 * 1024 * 1024)
            if not buf:
                break
            out.write(buf)

    if chunk_index < total_chunks - 1:
        return {
            "status": "chunk_received",
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
        }

    # Final chunk received — finalize file (and optionally auto-extract .zip)
    tmp.replace(dst)
    final_size_mb = round(dst.stat().st_size / (1024 * 1024), 2)
    extracted_count = 0
    saved: list[dict[str, Any]] = []

    if extract_zip and dst.suffix.lower() == ".zip":
        try:
            extracted_count = await asyncio.to_thread(_extract_zip_into, dst, dest_dir)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to extract zip {safe_name}: {exc}")
    else:
        rel = str(dst.relative_to(ws_root)).replace("\\", "/")
        saved.append(
            {
                "filename": safe_name,
                "rel_path": rel,
                "workspace_path": f"./workspace/{rel}",
                "size_mb": final_size_mb,
            }
        )

    rel_dir = "" if dest_dir == ws_root else str(dest_dir.relative_to(ws_root)).replace("\\", "/")
    return {
        "status": "uploaded",
        "target_workspace_path": "./workspace" if not rel_dir else f"./workspace/{rel_dir}",
        "saved": saved,
        "extracted_count": extracted_count,
    }


@app.get("/api/queue")
def get_queue() -> list[dict]:
    return trainer.list_queue()


async def _preflight_validate_graph(effective_graph: GraphPayload) -> None:
    validation = GraphCompiler.validate(effective_graph)
    issues = [i.model_dump() for i in validation.issues]
    errors = [i.message for i in validation.issues if i.level == "error"]

    # the person's own files and paths, then sources that can only be checked online
    for issue in setup_issues(effective_graph.nodes):
        issues.append(issue.model_dump())
        if issue.level == "error":
            errors.append(issue.message)
    for node in effective_graph.nodes:
        if node.type == "dataset_loader" and not node.params.get("allow_synthetic_demo") \
                and node.params.get("source_type") in ("huggingface", "google_drive"):
            res = await validate_node_config("dataset_loader", node.params)
            if res.get("status") == "error":
                msg = f"Dataset Loader ({node.id}): {res.get('message', 'Invalid dataset source.')}"
                errors.append(msg)
                issues.append({"level": "error", "node_id": node.id, "message": msg})

    blocked = training_block_reason(effective_graph.nodes)
    if blocked:
        errors.append(blocked)
        trainer_id = next(n.id for n in effective_graph.nodes if n.type == "trainer_engine")
        issues.append({"level": "error", "node_id": trainer_id, "message": blocked})

    if errors:
        raise HTTPException(
            status_code=400,
            detail={
                "message": f"Pre-flight check failed: {'; '.join(errors)}",
                "issues": issues,
            },
        )


@app.post("/api/queue/enqueue")
async def enqueue_training(graph: GraphPayload) -> dict:
    effective_graph = (
        GraphCompiler.slice_upstream(graph, graph.target_node_id)
        if graph.target_node_id
        else graph
    )
    await _preflight_validate_graph(effective_graph)
    plan = GraphCompiler.compile(effective_graph)
    return await trainer.enqueue(
        plan,
        tab_id=effective_graph.tab_id,
        graph_snapshot=effective_graph.model_dump(),
        target_node_id=graph.target_node_id,
    )


@app.delete("/api/queue/{job_id}")
async def cancel_queued(job_id: str) -> dict:
    removed = await trainer.cancel_queued_job(job_id)
    return {"removed": removed, "queue": trainer.list_queue()}


@app.post("/api/train/start")
async def start_training(graph: GraphPayload) -> dict:
    effective_graph = (
        GraphCompiler.slice_upstream(graph, graph.target_node_id)
        if graph.target_node_id
        else graph
    )
    await _preflight_validate_graph(effective_graph)
    plan = GraphCompiler.compile(effective_graph)
    run_id = await trainer.start(
        plan,
        tab_id=effective_graph.tab_id,
        graph_snapshot=effective_graph.model_dump(),
        target_node_id=graph.target_node_id,
    )
    return {"run_id": run_id, "tab_id": effective_graph.tab_id, "summary": plan.summary, "execution_order": plan.execution_order}


@app.post("/api/train/stop")
async def stop_training(tab_id: str | None = None) -> dict:
    await trainer.stop(tab_id=tab_id)
    return {"status": "stopped", "tab_id": tab_id}


@app.post("/api/train/stop-all")
async def stop_all_training() -> dict:
    """Stop every running training session, clear the entire FIFO queue, and clean stale queued/running DB rows."""
    return await trainer.stop_all()


@app.post("/api/train/save-checkpoint")
async def force_save_checkpoint(tab_id: str | None = None) -> dict:
    """Trigger an immediate manual checkpoint (+ optimizer state) save after the current step finishes."""
    run_ids = trainer.request_save_checkpoint(tab_id=tab_id)
    if not run_ids:
        raise HTTPException(status_code=404, detail="No active running session to save checkpoint.")
    return {"status": "save_queued", "tab_id": tab_id or "all", "run_ids": run_ids}


@app.websocket("/ws/telemetry")
async def telemetry_socket(ws: WebSocket) -> None:
    try:
        if not verify_ws_ticket(ws.query_params.get("ticket", "")):
            if not is_origin_allowed(ws):
                raise HTTPException(status_code=403, detail="Origin not allowed.")
            verify_request_auth(ws)
    except HTTPException:
        await ws.close(code=1008)
        return
    await ws.accept()

    async def send_event(event: dict) -> None:
        await ws.send_json(event)

    trainer.add_listener(send_event)
    try:
        await ws.send_json({"type": "connected", "trainer_status": trainer.status})
        while True:
            if await ws.receive_text() == "ping":
                # the page's heartbeat: an answer proves the connection still delivers
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        trainer.remove_listener(send_event)


# Module routers go after every core route, so core routes always win.
mount_custom_module_routers(app)

# Serve built React frontend in single-port Docker / Cloud Pod mode
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
