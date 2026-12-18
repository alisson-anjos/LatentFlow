"""Reinforcement learning of a world model's policy inside an Environment (PPO on the frozen belief).

The world model's encoder and predictor stay frozen: they already turn what the agent perceives into a belief.
Only the policy head, the reflex path (and its gate) and a new value head learn from reward, so the belief and
latent of every rollout step can be stored and reused for several PPO epochs. Optional imitation of the
environment's expert keeps the policy near it while reward takes over (like DAPG). The value head is saved next to
the model as value_head.safetensors; the model's own files keep the standard world-model format.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

from latentflow.engine.environments import EnvironmentFactory, WorldModelAgent, rollout

from .world_model import WorldModelArchitecture
from .world_model_trainer import render_curves, save_checkpoint


class ValueHead(nn.Module):
    def __init__(self, belief_dim: int, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(belief_dim + latent_dim, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                                 nn.Linear(256, 1))

    def forward(self, hb, z):
        return self.net(torch.cat([hb, z], -1)).squeeze(-1)


def _policy_params(model: WorldModelArchitecture) -> list[nn.Parameter]:
    ps = list(model.policy.parameters())
    if model.reflex is not None:
        ps += list(model.reflex.parameters()) + [model.reflex_gate]
    return ps


def _load_resume(out_dir: Path, resume: str, model, value, log_std, opt, dev) -> dict[str, Any] | None:
    """Continue a stopped run from output_dir/checkpoints/<last|best>: policy weights, value head, exploration
    spread, optimizer state, iteration count, best score and history."""
    if resume in ("", "no", None):
        return None
    folder = out_dir / "checkpoints" / resume
    if not (folder / "rl_state.pt").is_file():
        raise FileNotFoundError(f"nothing to resume in {folder} (needs model.safetensors, value_head.safetensors and rl_state.pt)")
    from safetensors.torch import load_file
    model.load_state_dict(load_file(str(folder / "model.safetensors"), device=str(dev)))
    value.load_state_dict(load_file(str(folder / "value_head.safetensors"), device=str(dev)))
    state = torch.load(folder / "rl_state.pt", map_location=dev, weights_only=False)
    with torch.no_grad():
        log_std.copy_(state["log_std"].to(dev))
    opt.load_state_dict(state["optimizer"])
    return state


def train_policy_in_environment(
    model: WorldModelArchitecture,
    factory: EnvironmentFactory,
    output_dir: str | Path,
    *,
    iterations: int = 200,
    rollout_steps: int = 128,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    ppo_epochs: int = 4,
    minibatch: int = 4096,
    clip: float = 0.2,
    lr: float = 1e-4,
    value_lr: float = 1e-3,
    entropy: float = 0.0,
    init_log_std: float = -1.0,
    imitation_weight: float = 0.0,
    reward_scale: float = 1.0,
    eval_every: int = 25,
    eval_steps: int = 600,
    seed: int = 0,
    resume: str = "no",
    on_metrics: Callable[[dict[str, Any]], None] | None = None,
    on_sample: Callable[[int, Path, Any, str], None] | None = None,
    on_checkpoint: Callable[[int, Path, bool], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    if model.policy is None:
        raise RuntimeError("this world model has no policy head (enable Policy Head on the output head)")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = factory.device
    model.to(dev)
    model.eval()                                   # frozen encoder/predictor (and no dropout)
    for p in model.parameters():
        p.requires_grad_(False)
    pol = _policy_params(model)
    for p in pol:
        p.requires_grad_(True)
    value = ValueHead(model.belief_dim, int(model.blueprint.stem.latent_dim)).to(dev)
    log_std = nn.Parameter(torch.full((model.action_dim,), float(init_log_std), device=dev))
    opt = torch.optim.AdamW([{"params": pol + [log_std], "lr": lr},
                             {"params": value.parameters(), "lr": value_lr}], weight_decay=0.0)
    state = _load_resume(out_dir, resume, model, value, log_std, opt, dev)
    start = int(state.get("iteration", 0)) if state else 0

    env = factory.make(seed=seed + start)
    env.reset()
    B = factory.batch
    has_expert = callable(getattr(env, "expert", None))
    if imitation_weight > 0 and not has_expert:
        raise RuntimeError(f"imitation weight > 0 needs an environment with expert(); {factory.plugin} has none")
    agent = WorldModelAgent(model, B, dev)
    dt = getattr(env, "dt", None)

    def baseline_eval(tag: int) -> dict[str, Any]:
        return rollout(factory, model, steps=eval_steps, seed=seed + 7919, driver="model")

    if state:
        history, first_eval, best = state["history"], state["first_eval"], float(state["best"])
    else:
        history = []
        first_eval = baseline_eval(0)
        best = first_eval["reward_per_step"]
        history.append({"step": 0, "eval_reward_per_min": first_eval.get("reward_per_minute", first_eval["reward_per_step"]) or 1e-6,
                        **{f"eval_{k}": max(v, 1e-6) for k, v in first_eval.get("environment", {}).items()}})

    def snapshot(tag: str, iteration: int) -> Path:
        """Model + value head + PPO state (exploration spread, optimizer, iteration, best, history): resumable."""
        from safetensors.torch import save_file
        path = save_checkpoint(model, out_dir, tag, {"rl_iteration": str(iteration)})
        save_file(value.state_dict(), str(path.parent / "value_head.safetensors"))
        torch.save({"iteration": iteration, "log_std": log_std.detach().cpu(), "optimizer": opt.state_dict(),
                    "best": best, "history": history, "first_eval": first_eval}, path.parent / "rl_state.pt")
        return path
    samples: list[str] = []
    obs = env.observe()
    done = None
    t_start = time.perf_counter()
    it = start
    if start >= iterations:
        raise RuntimeError(f"the resumed run already did {start} iterations; set Iterations above that to continue")
    for it in range(start + 1, iterations + 1):
        t0 = time.perf_counter()
        buf = {k: [] for k in ("hb", "z", "a", "logp", "r", "v", "done", "exp")}
        with torch.no_grad():
            for _ in range(rollout_steps):
                exp = env.expert().float() if has_expert and imitation_weight > 0 else None
                mean = agent.act(obs, done)            # policy mean (clamped) from the current belief
                hb, z = agent._last_belief.float(), agent.zs[-1].float()
                mu = model.act(hb, z).float()
                std = log_std.exp()
                a = mu + std * torch.randn_like(mu)
                logp = (-((a - mu) ** 2) / (2 * std ** 2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
                applied = a.clamp(-1, 1)
                agent.prev_act = applied                # the belief sees the action really taken
                out = env.step(applied)
                r = out.get("reward", torch.zeros(B, device=dev)).float().reshape(B) * reward_scale
                done = out.get("done")
                d = done.float().reshape(B) if done is not None else torch.zeros(B, device=dev)
                buf["hb"].append(hb); buf["z"].append(z); buf["a"].append(a); buf["logp"].append(logp)
                buf["r"].append(r); buf["v"].append(value(hb, z)); buf["done"].append(d)
                if exp is not None:
                    buf["exp"].append(exp)
                obs = env.observe()
            # bootstrap from the belief the next observation gives (without stepping the agent's memory twice)
            agent_snapshot = (list(agent.zs), list(agent.acts), agent.prev_act.clone())
            agent.act(obs, done)
            v_last = value(agent._last_belief.float(), agent.zs[-1].float())
            agent.zs, agent.acts, agent.prev_act = agent_snapshot
            T = rollout_steps
            adv = torch.zeros(T, B, device=dev)
            last = torch.zeros(B, device=dev)
            for t in reversed(range(T)):
                nv = v_last if t == T - 1 else buf["v"][t + 1]
                nonterm = 1.0 - buf["done"][t]
                delta = buf["r"][t] + gamma * nv * nonterm - buf["v"][t]
                last = delta + gamma * gae_lambda * nonterm * last
                adv[t] = last
            ret = adv + torch.stack(buf["v"])
        flat = lambda k: torch.stack(buf[k]).reshape(T * B, *buf[k][0].shape[1:])
        HB, Z, A, LP, RET, ADV = flat("hb"), flat("z"), flat("a"), flat("logp"), ret.reshape(-1), adv.reshape(-1)
        EXP = flat("exp") if buf["exp"] else None
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        stats = {"policy": 0.0, "value": 0.0, "imitation": 0.0, "kl": 0.0, "clipfrac": 0.0}
        n_mb = 0
        N = T * B
        mb = min(minibatch, N)
        for _ in range(ppo_epochs):
            perm = torch.randperm(N, device=dev)
            for s in range(0, N - mb + 1, mb):
                idx = perm[s:s + mb]
                mu = model.act(HB[idx], Z[idx]).float()
                std = log_std.exp()
                lp = (-((A[idx] - mu) ** 2) / (2 * std ** 2) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
                ratio = (lp - LP[idx]).exp()
                pg = -torch.min(ratio * ADV[idx], ratio.clamp(1 - clip, 1 + clip) * ADV[idx]).mean()
                vl = (value(HB[idx], Z[idx]) - RET[idx]).pow(2).mean()
                ent = (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum()
                loss = pg + 0.5 * vl - entropy * ent
                if EXP is not None:
                    il = (mu.clamp(-1, 1) - EXP[idx]).pow(2).mean()
                    loss = loss + imitation_weight * il
                    stats["imitation"] += float(il)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol + [log_std] + list(value.parameters()), 1.0)
                opt.step()
                with torch.no_grad():
                    log_std.clamp_(-4.0, 0.5)
                stats["policy"] += float(pg); stats["value"] += float(vl)
                stats["kl"] += float((LP[idx] - lp).mean()); stats["clipfrac"] += float(((ratio - 1).abs() > clip).float().mean())
                n_mb += 1
        stats = {k: v / max(1, n_mb) for k, v in stats.items()}
        rew = float(torch.stack(buf["r"]).mean()) / reward_scale
        info = {"step": it, "max_steps": iterations, "loss": stats["policy"] + 0.5 * stats["value"],
                "reward_per_step": rew, "reward_per_minute": rew * 60.0 / dt if dt else None,
                "action_std": float(log_std.exp().mean()), "step_ms": (time.perf_counter() - t0) * 1000,
                "lr": lr, "grad_norm": 0.0, "optimizer": "PPO", **{f"ppo_{k}": v for k, v in stats.items()},
                "loss_breakdown": {
                    "policy": {"label": "PPO policy", "color": "#fb923c", "raw": stats["policy"], "weight": 1.0, "weighted": stats["policy"]},
                    "value": {"label": "Value", "color": "#38bdf8", "raw": stats["value"], "weight": 0.5, "weighted": 0.5 * stats["value"]},
                    **({"imitation": {"label": "Imitation", "color": "#a78bfa", "raw": stats["imitation"], "weight": imitation_weight,
                                      "weighted": imitation_weight * stats["imitation"]}} if EXP is not None else {}),
                }}
        if on_metrics:
            on_metrics(info)
        if eval_every and (it % eval_every == 0 or it == iterations):
            ev = baseline_eval(it)
            score = ev.get("reward_per_minute", ev["reward_per_step"])
            point = {"step": it, "eval_reward_per_min": max(score or 0.0, 1e-6),
                     "train_reward_per_min": max(info["reward_per_minute"] or rew, 1e-6)}
            point.update({f"eval_{k}": max(v, 1e-6) for k, v in ev.get("environment", {}).items()})
            history.append(point)
            if on_metrics:
                on_metrics({**info, "evaluation": ev})
            sp = render_curves(history, out_dir / f"rl_{it:06d}.png", f"{model.blueprint.name} in the environment - eval reward/min (log)")
            samples.append(str(sp))
            if on_sample:
                on_sample(it, sp, None, f"eval reward {score:.3f}/min")
            if ev["reward_per_step"] > best:
                best = ev["reward_per_step"]
                path = snapshot("best", it)
                if on_checkpoint:
                    on_checkpoint(it, path, False)
        snapshot("last", it)                          # a stop loses at most the iteration in progress
        if should_stop and should_stop():
            break
    for p in model.parameters():
        p.requires_grad_(True)
    final = save_checkpoint(model, out_dir, "final", {"rl_iterations": str(it)})
    from safetensors.torch import save_file
    save_file(value.state_dict(), str(final.parent / "value_head.safetensors"))
    last_eval = baseline_eval(it)
    return {"iterations": it, "weights_path": str(final), "samples": samples, "first_eval": first_eval,
            "final_eval": last_eval, "best_reward_per_step": best, "seconds": time.perf_counter() - t_start}
