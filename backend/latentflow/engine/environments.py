"""Environments: any batched simulator, game or robot rig an agent can act in, loaded as a plugin.

A plugin is a Python class named as "path/to/file.py:ClassName" or "package.module:ClassName". Its contract:

    class MyEnv:
        def __init__(self, batch: int, seed: int, device: str, **options): ...
        action_dim: int                                   # size of one action
        dt: float                                         # optional: seconds per step (for per-minute scores)
        def reset(self) -> None: ...                      # start new episodes for every row
        def observe(self) -> dict[str, Tensor]:           # what the agent perceives now, each (B, ...)
        def step(self, action: Tensor) -> dict[str, Tensor]:
            # apply (B, action_dim) for one agent step; return anything per step, each (B, ...). Recognised keys:
            # "reward" (B,) and "done" (B,) (rows that ended are reset by the environment itself)
        def expert(self) -> Tensor:                       # optional: (B, action_dim), what an expert would do now
        def summary(self) -> dict[str, float]:            # optional: the environment's own closed-loop scores

The agent acts once per step(); an environment that runs several physics frames per action does so inside step().
Episodes recorded here are what Episode Dataset reads (layout "time_batch"): the observation keys, "action" (the
action taken), "expert" (when the plugin has expert()) and every key step() returns.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch


def load_environment_class(spec: str):
    target, _, cls = str(spec).strip().rpartition(":")
    if not target or not cls:
        raise ValueError(f"environment plugin must be 'file.py:ClassName' or 'module:ClassName' (got '{spec}')")
    if target.endswith(".py"):
        path = Path(target).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"environment plugin file not found: {path}")
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))    # a plugin may import its own neighbouring modules
        name = f"latentflow_env_{path.stem}"
        mod_spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(mod_spec)
        sys.modules[name] = mod
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    if not hasattr(mod, cls):
        raise AttributeError(f"{target} has no class '{cls}'")
    return getattr(mod, cls)


class EnvironmentFactory:
    """What the Environment node outputs: builds fresh instances, so every consumer starts from a clean world."""

    def __init__(self, plugin: str, options: dict[str, Any] | None = None, batch: int = 16, seed: int = 0,
                 device: str = "cuda"):
        self.plugin, self.options, self.batch, self.seed, self.device = plugin, dict(options or {}), batch, seed, device
        self.cls = load_environment_class(plugin)

    def make(self, seed: int | None = None, batch: int | None = None):
        env = self.cls(batch=batch or self.batch, seed=self.seed if seed is None else seed, device=self.device,
                       **self.options)
        for need in ("reset", "observe", "step"):
            if not callable(getattr(env, need, None)):
                raise TypeError(f"{self.plugin}: the environment has no {need}() method")
        if not isinstance(getattr(env, "action_dim", None), int):
            raise TypeError(f"{self.plugin}: the environment must set an integer action_dim")
        return env

    def describe(self) -> dict[str, Any]:
        env = self.make()
        env.reset()
        obs = env.observe()
        return {"plugin": self.plugin, "action_dim": env.action_dim, "dt": getattr(env, "dt", None),
                "has_expert": callable(getattr(env, "expert", None)),
                "observations": {k: int(v[0].numel()) for k, v in obs.items()}}


class WorldModelAgent:
    """Drives a world model in an environment: encode what it perceives, update its belief over the last
    context_len steps (with the previous actions), act from the belief plus the reflex path."""

    def __init__(self, model, batch: int, device: str):
        if getattr(model, "policy", None) is None:
            raise RuntimeError("this world model has no policy head (enable Policy Head on the output head)")
        self.m = model
        self.L = max(2, int(model.blueprint.stem.context_len))
        self.prev_act = torch.zeros(batch, model.action_dim, device=device)
        self.zs: list[torch.Tensor] = []
        self.acts: list[torch.Tensor] = []
        self.surprise = torch.zeros(batch, device=device)

    @torch.no_grad()
    def act(self, obs: dict[str, torch.Tensor], done: torch.Tensor | None = None) -> torch.Tensor:
        if done is not None and bool(done.any()):           # rows that restarted forget their past
            keep = (~done.bool()).float()[:, None]
            self.zs = [z * keep for z in self.zs]
            self.acts = [a * keep for a in self.acts]
            self.prev_act = self.prev_act * keep
        names = [s.name for s in self.m.sensors]
        missing = [n for n in names if n not in obs]
        if missing:
            raise KeyError(f"the environment gives no observation '{', '.join(missing)}' (it gives {', '.join(obs)})")
        dev_type = "cuda" if self.prev_act.is_cuda else "cpu"
        with torch.autocast(dev_type, torch.bfloat16, enabled=dev_type == "cuda"):
            z = self.m.encode({n: obs[n].reshape(obs[n].shape[0], -1).float() for n in names})
            if self.zs:                                  # surprise: how wrong last step's prediction was
                hb_prev = self._last_belief
                pred = self.m.predict(hb_prev[:, None], self.prev_act[:, None])[:, 0, 0]
                self.surprise = (pred.float() - z.float()).pow(2).mean(-1)
            self.zs = (self.zs + [z])[-self.L:]
            self.acts = (self.acts + [self.prev_act.clone()])[-self.L:]
            hb, _ = self.m.belief(torch.stack(self.zs, 1), torch.stack(self.acts, 1))
            self._last_belief = hb[:, -1]
            a = self.m.act(hb[:, -1], z).float().clamp(-1, 1)
        self.prev_act = a
        return a


def _to_cpu(v: torch.Tensor) -> torch.Tensor:
    v = v.detach()
    return (v.half() if v.is_floating_point() else v.float().half()).cpu()


def rollout(factory: EnvironmentFactory, model=None, *, steps: int, driver: str = "model", model_share: float = 1.0,
            action_noise: float = 0.0, seed: int = 0, record_dir: Path | None = None, episode_name: str = "ep000",
            on_progress: Callable[[int, int, dict], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Run one batch of episodes. driver: model (the world model acts), expert (the plugin's expert acts) or
    mix (a model_share of the rows act by the model, the rest by the expert). Returns scores; with record_dir,
    also writes one time_batch .safetensors file (+ json) that Episode Dataset reads."""
    env = factory.make(seed=seed)
    env.reset()
    B, dev = factory.batch, factory.device
    has_expert = callable(getattr(env, "expert", None))
    if driver in ("expert", "mix") and not has_expert:
        raise RuntimeError(f"driver '{driver}' needs an environment with expert(); {factory.plugin} has none")
    if driver in ("model", "mix") and model is None:
        raise RuntimeError(f"driver '{driver}' needs a world model")
    agent = WorldModelAgent(model, B, dev) if model is not None and driver != "expert" else None
    g = torch.Generator(device="cpu").manual_seed(seed)
    by_model = (torch.rand(B, generator=g) < (model_share if driver == "mix" else float(driver == "model"))).to(dev)
    rec: dict[str, list[torch.Tensor]] = {}
    reward_sum = torch.zeros(B, device=dev)
    surprise_sum, ms, done = 0.0, [], None
    for i in range(steps):
        obs = env.observe()
        exp = env.expert() if has_expert else None
        a = None
        if agent is not None:
            t0 = time.perf_counter()
            a = agent.act(obs, done)
            ms.append((time.perf_counter() - t0) * 1000)
            surprise_sum += float(agent.surprise.mean())
        if exp is not None:
            a = exp.float() if a is None else torch.where(by_model[:, None], a, exp.float())
        if action_noise > 0:
            a = a + action_noise * torch.randn_like(a)
        a = a.clamp(-1, 1)
        out = env.step(a)
        done = out.get("done")
        if "reward" in out:
            reward_sum += out["reward"].float().reshape(B)
        if record_dir is not None:
            for k, v in obs.items():
                rec.setdefault(k, []).append(_to_cpu(v))
            rec.setdefault("action", []).append(_to_cpu(a))
            if exp is not None:
                rec.setdefault("expert", []).append(_to_cpu(exp))
            for k, v in out.items():
                rec.setdefault(k, []).append(_to_cpu(v))
        if on_progress and (i % 10 == 0 or i == steps - 1):
            on_progress(i + 1, steps, {"reward_per_step": float(reward_sum.mean()) / (i + 1)})
        if should_stop and should_stop():
            break
    n = i + 1
    dt = getattr(env, "dt", None)
    scores: dict[str, Any] = {"steps": n, "rows": B, "driver": driver,
                              "reward_per_step": float(reward_sum.mean()) / n,
                              "reward_std_err": float(reward_sum.std() / max(1, B) ** 0.5) / n if B > 1 else 0.0}
    if dt:
        scores["reward_per_minute"] = scores["reward_per_step"] * 60.0 / float(dt)
    if ms:
        scores["ms_per_decision"] = sum(ms) / len(ms)
        scores["mean_surprise"] = surprise_sum / n
    if callable(getattr(env, "summary", None)):
        scores["environment"] = {k: float(v) for k, v in env.summary().items()}
    if record_dir is not None:
        from safetensors.torch import save_file
        record_dir.mkdir(parents=True, exist_ok=True)
        tensors = {k: torch.stack(v).contiguous() for k, v in rec.items()}
        tensors["driven_by_model"] = by_model.to(torch.uint8).cpu()
        save_file(tensors, str(record_dir / f"{episode_name}.safetensors"))
        (record_dir / f"{episode_name}.json").write_text(json.dumps({"dt": dt, "T": n, "B": B, "scores": scores}))
        scores["file"] = str(record_dir / f"{episode_name}.safetensors")
    return scores
