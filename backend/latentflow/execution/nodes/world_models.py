"""World model executors: Episode Dataset, World Model Probe, and the world-model path of Train Model From Scratch."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from latentflow.core.types import GraphNode
from latentflow.engine.episodes import EpisodeSet, load_episodes, parse_keys
from latentflow.execution.core import ExecutionContext, NodeResult, executor, image_data_url, in_thread


def _out_path(ctx: ExecutionContext, raw: str) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (ctx.workspace.parent / p).resolve()


def _require_episodes(inputs: dict[str, Any], who: str) -> EpisodeSet:
    d = inputs.get("dataset")
    if not isinstance(d, EpisodeSet):
        raise RuntimeError(f"{who}: connect an Episode Dataset.")
    return d


@executor("episode_dataset")
async def episode_dataset(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    p = node.params
    folders = [ctx.resolve_path(f) for f in parse_keys(str(p.get("folder") or ""))]
    missing = [str(f) for f in folders if not Path(f).is_dir()]
    if not folders or missing:
        raise RuntimeError(f"Episode Dataset: folder not found ('{', '.join(missing) or p.get('folder')}').")
    folder = folders
    ds = await in_thread(lambda: load_episodes(
        folder, observations=str(p.get("observations") or ""), action=str(p.get("action") or ""),
        imitate=str(p.get("imitate") or ""), signal=str(p.get("signal") or ""), targets=str(p.get("targets") or ""),
        probes=str(p.get("probes") or ""), layout=str(p.get("layout") or "time_batch"),
        val_fraction=float(p.get("val_fraction") if p.get("val_fraction") is not None else 0.125),
        max_files=int(p.get("max_files") or 0), seed=int(p.get("seed") or 0)))
    info = ds.summary()
    info["sensors_line"] = ds.sensor_spec()
    return NodeResult(
        values={"dataset": ds},
        label=f"{info['train_sequences']} + {info['val_sequences']} sequences",
        value=f"{info['train_steps']:,} train steps · sensors: {info['sensors_line']}",
        details=info,
    )


async def train_world_model_node(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext, model) -> NodeResult:
    """Train Model From Scratch, world-model path: same telemetry, pulses and checkpoint contract as the DiT path."""
    import time as _time

    from latentflow.architect.world_model_trainer import train_world_model
    from latentflow.training.stages import resolve_stage_node
    from latentflow.training.telemetry import gpu_state

    data = _require_episodes(inputs, "Train Model From Scratch (world model)")
    p = node.params
    out_dir = _out_path(ctx, str(p.get("output_dir") or f"./workspace/models/{model.blueprint.name}"))
    loop = asyncio.get_running_loop()
    log_every = max(1, int(p.get("log_every") or 10))
    state = {"last_emit": 0.0, "last_gpu": {}, "last_gpu_ts": 0.0, "last_loss": 0.0}

    def emit(ev: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(asyncio.create_task, ctx.emit(ev))

    def on_metrics(info: dict[str, Any]) -> None:
        step, total, loss = int(info["step"]), int(info["max_steps"]), float(info["loss"])
        state["last_loss"] = loss
        now = _time.perf_counter()
        if step == 1 or step == total or step % log_every == 0 or now - state["last_emit"] >= 0.25:
            state["last_emit"] = now
            if now - state["last_gpu_ts"] >= 1.5 or not state["last_gpu"]:
                try:
                    state["last_gpu"] = gpu_state()
                except Exception:
                    state["last_gpu"] = {}
                state["last_gpu_ts"] = now
            diag = info.get("diagnostics", {})
            emit({
                "type": "step_metrics", **{k: v for k, v in info.items() if k != "diagnostics"}, **state["last_gpu"],
                "psnr": 0.0,
                "backend_engine": f"{model.blueprint.name} world model ({info.get('optimizer')})",
                "per_node": {node.id: {
                    "primary_label": f"Step {step}/{total}",
                    "primary_value": f"loss {loss:.4f} | latent std {diag.get('latent_std', 0):.2f} | pred cos {diag.get('pred_cos', 0):.2f}",
                    "chart_value": loss,
                }},
                "world_model": diag,
            })
        if step == 1 or step % log_every == 0 or step == total:
            terms = " ".join(f"{k}={v['raw']:.4f}" for k, v in info.get("loss_breakdown", {}).items())
            loop.call_soon_threadsafe(asyncio.create_task, ctx.log(
                "info", f"[World Model] step {step}/{total} | loss={loss:.4f} ({terms}) | grad={info['grad_norm']:.3f} | {info['step_ms']:.0f}ms"))

    def on_sample(step: int, sp: Path, _refs=None, label: str | None = None) -> None:
        from PIL import Image
        with Image.open(sp) as im:
            url = image_data_url(im.convert("RGB"))
        emit({"type": "sample_preview", "step": step, "image": url, "input_image": None, "ref_images": None,
              "loss": state["last_loss"], "prompt": f"{model.blueprint.name} — {label or 'validation'} — step {step}",
              "sample_name": sp.name, "sample_path": str(sp), "lr": 0.0, "grad_norm": 0.0, "step_ms": 0.0, "vram_mb": 0.0})

    def on_stage(stage: str) -> None:
        key = {"training": "optimize", "validate": "validate"}.get(stage, stage)
        emit({"type": "node_pulse", "node_id": resolve_stage_node(ctx.plan, key) or node.id, "step": 1, "stage": key})

    def on_checkpoint(step: int, path: Path, manual: bool) -> None:
        loop.call_soon_threadsafe(asyncio.create_task, ctx.log(
            "info", f"[Checkpoint] {'Manual save' if manual else 'Scheduled checkpoint'} at step {step} -> {path}"))

    weights = {"prediction": float(p.get("wm_w_prediction", 1.0)), "sigreg": float(p.get("wm_w_sigreg", 0.1)),
               "policy": float(p.get("wm_w_policy", 1.0)), "heads": float(p.get("wm_w_heads", 1.0))}
    summary = await in_thread(lambda: train_world_model(
        model, data, out_dir, steps=int(p.get("steps") or 1000), batch_size=int(p.get("batch_size") or 32),
        seq_len=int(p.get("wm_seq_len") or 0) or None, lr=float(p.get("lr") or 3e-4),
        weight_decay=float(p.get("weight_decay") or 0.01), optimizer_type=str(p.get("optimizer_type") or "AdamW"),
        precision=str(p.get("precision") or "bf16"), grad_checkpointing=bool(p.get("grad_checkpointing", False)),
        weights=weights, log_every=log_every, sample_every=int(p.get("sample_every") or 0),
        save_every=int(p.get("save_every") or 0), keep_last_checkpoints=int(p.get("keep_last_checkpoints", 3)),
        on_metrics=on_metrics, on_sample=on_sample, on_stage=on_stage, on_checkpoint=on_checkpoint,
        should_stop=ctx.should_stop, should_save_now=ctx.should_save_now, clear_save_now=ctx.clear_save_now))
    preview = None
    if summary.get("samples"):
        from PIL import Image
        with Image.open(summary["samples"][-1]) as im:
            preview = image_data_url(im.convert("RGB"))
    val = summary.get("validation", {})
    return NodeResult(
        values={"model": model, "file": Path(summary["weights_path"])},
        label=f"{model.blueprint.name} ({summary['steps_completed']} steps)",
        value=(f"loss {summary['initial_loss']:.3f} → {summary['final_loss']:.3f} · val pred {val.get('prediction', float('nan')):.4f}"
               f" · eff. rank {val.get('_effective_rank', float('nan')):.1f}"),
        preview=preview,
        details=summary,
    )


@executor("world_model_probe")
async def world_model_probe(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    from latentflow.architect.world_model import WorldModelArchitecture
    from latentflow.architect.world_model_probe import probe_report, render_report

    model = inputs.get("model")
    if not isinstance(model, WorldModelArchitecture):
        raise RuntimeError("World Model Probe: connect a world model (Compile & Inspect Model or Train Model From Scratch).")
    data = _require_episodes(inputs, "World Model Probe")
    p = node.params
    keys = parse_keys(str(p.get("probe_keys") or "")) or data.roles.get("probes", [])
    missing = [k for k in keys if k not in data.dims]
    if missing:
        raise RuntimeError(f"World Model Probe: the dataset has no loaded key {', '.join(missing)} (add it to the dataset's probe keys).")
    event = str(p.get("event_key") or "").strip()
    if event and event not in data.dims:
        raise RuntimeError(f"World Model Probe: event key '{event}' is not loaded by the dataset (add it to its probe keys).")
    report = await in_thread(lambda: probe_report(
        model, data, keys, event_key=event, ahead_steps=int(p.get("ahead_steps") or 0),
        windows=int(p.get("windows") or 512), ridge=float(p.get("ridge") if p.get("ridge") is not None else 10.0)))
    names = {keys[0]: parse_keys(str(p.get("probe_names") or ""))} if keys and p.get("probe_names") else {}
    if keys and names.get(keys[0]) and len(names[keys[0]]) != data.dims[keys[0]]:
        names = {}
    out = _out_path(ctx, str(p.get("output_path") or "./workspace/samples/world_model_probe.png"))
    out.parent.mkdir(parents=True, exist_ok=True)
    await in_thread(lambda: render_report(report, names, out, f"{model.blueprint.name}: what it knows"))
    from PIL import Image
    with Image.open(out) as im:
        preview = image_data_url(im.convert("RGB"))
    best = max((max(v["from_belief_now"]) for v in report["probes"].values()), default=float("nan"))
    extra = f" · surprise AUROC {report['surprise_auroc']:.2f}" if "surprise_auroc" in report else ""
    return NodeResult(values={"metrics": report}, label="probe report", value=f"best belief R² {best:.2f}{extra}",
                      preview=preview, details=report)


def _require_environment(inputs: dict[str, Any], who: str):
    from latentflow.engine.environments import EnvironmentFactory

    env = inputs.get("environment")
    if not isinstance(env, EnvironmentFactory):
        raise RuntimeError(f"{who}: connect an Environment.")
    return env


def _optional_world_model(inputs: dict[str, Any], who: str, required: bool):
    from latentflow.architect.world_model import WorldModelArchitecture

    model = inputs.get("model")
    if model is None and not required:
        return None
    if not isinstance(model, WorldModelArchitecture):
        raise RuntimeError(f"{who}: connect a world model (Compile & Inspect Model or Train Model From Scratch).")
    return model


@executor("environment")
async def environment(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    import json

    from latentflow.engine.environments import EnvironmentFactory

    p = node.params
    plugin = str(p.get("plugin") or "").strip()
    if not plugin:
        raise RuntimeError("Environment: set the plugin (file.py:ClassName or module:ClassName).")
    target, _, cls = plugin.rpartition(":")
    if target.endswith(".py"):
        plugin = f"{ctx.resolve_path(target)}:{cls}"
    try:
        options = json.loads(str(p.get("options") or "{}") or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Environment: options are not valid JSON ({exc}).") from exc
    if not isinstance(options, dict):
        raise RuntimeError("Environment: options must be a JSON object.")
    device = str(p.get("device") or "cuda")
    factory = await in_thread(lambda: EnvironmentFactory(plugin, options, batch=int(p.get("batch") or 64),
                                                         seed=int(p.get("seed") or 0), device=device))
    info = await in_thread(factory.describe)
    sensors = ", ".join(f"{k}:{v}" for k, v in info["observations"].items())
    return NodeResult(values={"environment": factory}, label=cls or plugin,
                      value=f"actions {info['action_dim']} · sensors: {sensors}" + (" · expert" if info["has_expert"] else ""),
                      details={**info, "sensors_line": sensors})


@executor("environment_rollout")
async def environment_rollout(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    from latentflow.engine.environments import rollout

    who = "Run in Environment"
    factory = _require_environment(inputs, who)
    p = node.params
    driver = str(p.get("driver") or "model")
    model = _optional_world_model(inputs, who, required=driver != "expert")
    if model is not None:
        model.to(factory.device).eval()
    record = str(p.get("record_folder") or "").strip()
    record_dir = _out_path(ctx, record) if record else None
    episodes, steps, seed0 = int(p.get("episodes") or 1), int(p.get("steps") or 600), int(p.get("seed") or 0)
    loop = asyncio.get_running_loop()
    runs = []
    for e in range(episodes):
        if ctx.should_stop():
            break

        def progress(done: int, total: int, info: dict, e=e) -> None:
            loop.call_soon_threadsafe(asyncio.create_task, ctx.progress(node.id, e * total + done, episodes * total))

        sc = await in_thread(lambda e=e: rollout(
            factory, model, steps=steps, driver=driver, model_share=float(p.get("model_share") or 0.0),
            action_noise=float(p.get("action_noise") or 0.0), seed=seed0 + e, record_dir=record_dir,
            episode_name=f"ep{seed0 + e:06d}", on_progress=progress, should_stop=ctx.should_stop))
        runs.append(sc)
        await ctx.log("info", f"[Environment] batch {e + 1}/{episodes}: reward {sc['reward_per_step']:.4f}/step"
                      + (f" ({sc['reward_per_minute']:.3f}/min)" if sc.get("reward_per_minute") is not None else "")
                      + (f" · {sc['environment']}" if sc.get("environment") else ""))
    if not runs:
        raise RuntimeError(f"{who}: stopped before the first batch finished.")
    mean = lambda k: sum(r[k] for r in runs) / len(runs)
    report: dict[str, Any] = {"driver": driver, "batches": len(runs), "reward_per_step": mean("reward_per_step"), "runs": runs}
    if all(r.get("reward_per_minute") is not None for r in runs):
        report["reward_per_minute"] = mean("reward_per_minute")
    env_keys = set.intersection(*(set(r.get("environment", {})) for r in runs))
    report["environment"] = {k: sum(r["environment"][k] for r in runs) / len(runs) for k in sorted(env_keys)}
    if record_dir is not None:
        report["record_folder"] = str(record_dir)
    score = (f"{report['reward_per_minute']:.3f} reward/min" if "reward_per_minute" in report
             else f"{report['reward_per_step']:.4f} reward/step")
    extra = " · ".join(f"{k} {v:.2f}" for k, v in list(report["environment"].items())[:3])
    return NodeResult(values={"metrics": report}, label=f"{driver} · {len(runs)} batch(es)",
                      value=score + (f" · {extra}" if extra else "") + (" · recorded" if record_dir else ""),
                      details=report)


@executor("train_policy_in_environment")
async def train_policy_in_environment(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    import time as _time

    from latentflow.architect.world_model_rl import train_policy_in_environment as train_rl
    from latentflow.training.telemetry import gpu_state

    who = "Train Policy in Environment"
    factory = _require_environment(inputs, who)
    model = _optional_world_model(inputs, who, required=True)
    p = node.params
    out_dir = _out_path(ctx, str(p.get("output_dir") or f"./workspace/models/{model.blueprint.name}_rl"))
    loop = asyncio.get_running_loop()
    state = {"last_gpu": {}, "last_gpu_ts": 0.0, "last_loss": 0.0}

    def emit(ev: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(asyncio.create_task, ctx.emit(ev))

    def on_metrics(info: dict[str, Any]) -> None:
        if "evaluation" in info:
            ev = info["evaluation"]
            parts = [f"{k} {v:.3f}" for k, v in ev.get("environment", {}).items()]
            rpm = ev.get("reward_per_minute")
            loop.call_soon_threadsafe(asyncio.create_task, ctx.log(
                "info", f"[RL] evaluation at iteration {info['step']}: "
                        + (f"reward {rpm:.3f}/min" if rpm is not None else f"reward {ev['reward_per_step']:.4f}/step")
                        + (" · " + " · ".join(parts) if parts else "")))
            return
        now = _time.perf_counter()
        if now - state["last_gpu_ts"] >= 1.5:
            try:
                state["last_gpu"] = gpu_state()
            except Exception:
                state["last_gpu"] = {}
            state["last_gpu_ts"] = now
        state["last_loss"] = float(info["loss"])
        rpm = info.get("reward_per_minute")
        score = f"reward {rpm:.3f}/min" if rpm is not None else f"reward {info['reward_per_step']:.4f}/step"
        emit({"type": "step_metrics", **info, **state["last_gpu"], "psnr": 0.0,
              "backend_engine": f"{model.blueprint.name} PPO in {factory.cls.__name__}",
              "per_node": {node.id: {"primary_label": f"Iteration {info['step']}/{info['max_steps']}",
                                     "primary_value": f"{score} | std {info['action_std']:.2f}",
                                     "chart_value": rpm if rpm is not None else info["reward_per_step"]}}})
        loop.call_soon_threadsafe(asyncio.create_task, ctx.log(
            "info", f"[RL] iteration {info['step']}/{info['max_steps']} | {score} | policy={info['ppo_policy']:.4f} "
                    f"value={info['ppo_value']:.4f} kl={info['ppo_kl']:.4f} std={info['action_std']:.2f} | {info['step_ms']:.0f}ms"))

    def on_sample(step: int, sp: Path, _refs=None, label: str | None = None) -> None:
        from PIL import Image
        with Image.open(sp) as im:
            url = image_data_url(im.convert("RGB"))
        emit({"type": "sample_preview", "step": step, "image": url, "input_image": None, "ref_images": None,
              "loss": state["last_loss"], "prompt": f"{model.blueprint.name} — {label or 'evaluation'} — iteration {step}",
              "sample_name": sp.name, "sample_path": str(sp), "lr": 0.0, "grad_norm": 0.0, "step_ms": 0.0, "vram_mb": 0.0})

    def on_checkpoint(step: int, path: Path, manual: bool) -> None:
        loop.call_soon_threadsafe(asyncio.create_task, ctx.log("info", f"[Checkpoint] best so far at iteration {step} -> {path}"))

    num = lambda k, d: float(p.get(k)) if p.get(k) is not None else d
    summary = await in_thread(lambda: train_rl(
        model, factory, out_dir, iterations=int(p.get("iterations") or 200), rollout_steps=int(p.get("rollout_steps") or 128),
        gamma=num("gamma", 0.99), gae_lambda=num("gae_lambda", 0.95), ppo_epochs=int(p.get("ppo_epochs") or 4),
        minibatch=int(p.get("minibatch") or 4096), clip=num("clip", 0.2), lr=num("lr", 1e-4), value_lr=num("value_lr", 1e-3),
        entropy=num("entropy", 0.0), init_log_std=num("init_log_std", -1.0), imitation_weight=num("imitation_weight", 0.0),
        reward_scale=num("reward_scale", 1.0), eval_every=int(p.get("eval_every") if p.get("eval_every") is not None else 25),
        eval_steps=int(p.get("eval_steps") or 600), seed=int(factory.seed), resume=str(p.get("resume") or "no"),
        on_metrics=on_metrics, on_sample=on_sample, on_checkpoint=on_checkpoint, should_stop=ctx.should_stop))
    preview = None
    if summary.get("samples"):
        from PIL import Image
        with Image.open(summary["samples"][-1]) as im:
            preview = image_data_url(im.convert("RGB"))
    f0, f1 = summary["first_eval"], summary["final_eval"]
    k = "reward_per_minute" if f0.get("reward_per_minute") is not None else "reward_per_step"
    return NodeResult(values={"model": model, "metrics": summary},
                      label=f"{model.blueprint.name} PPO ({summary['iterations']} it)",
                      value=f"eval {k.replace('_', ' ')}: {f0[k]:.3f} → {f1[k]:.3f}", preview=preview, details=summary)
