"""What does a trained world model know? Linear probes on its latent and belief, surprise and anticipation.

    probes      ridge regression from the latent z_t (what it perceives now) and from the belief h_t (what it
                remembers and expects) to named quantities it was never trained on (for example where another agent
                really is); R^2 on validation episodes. Probing the belief at t for the value at t + k measures
                anticipation.
    surprise    the one-step prediction error per step; with an event key (1 where something happened) the AUROC tells
                whether the model is surprised exactly when events happen.
"""

from __future__ import annotations

import random
from typing import Any

import torch

from latentflow.engine.episodes import EpisodeSet

from .world_model import WorldModelArchitecture
from .world_model_trainer import episode_batch


def _ridge_r2(xtr, ytr, xva, yva, lam: float) -> list[float]:
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True).clamp(min=1e-6)
    xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
    xtr = torch.cat([xtr, torch.ones(len(xtr), 1, device=xtr.device)], 1)
    xva = torch.cat([xva, torch.ones(len(xva), 1, device=xva.device)], 1)
    eye = torch.eye(xtr.shape[1], device=xtr.device)
    eye[-1, -1] = 0
    wgt = torch.linalg.solve(xtr.T @ xtr + lam * eye, xtr.T @ ytr)
    pred = xva @ wgt
    ss_res = ((yva - pred) ** 2).sum(0)
    ss_tot = ((yva - yva.mean(0, keepdim=True)) ** 2).sum(0).clamp(min=1e-9)
    return (1 - ss_res / ss_tot).tolist()


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    """Area under the ROC curve (rank formulation); nan when one class is missing."""
    pos, neg = score[label > 0.5], score[label <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = torch.argsort(torch.argsort(torch.cat([pos, neg]))).float() + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def collect(model: WorldModelArchitecture, data: EpisodeSet, split: str, keys: list[str], *, windows: int,
            length: int, batch: int, device: torch.device, seed: int, ahead: int = 0) -> dict[str, torch.Tensor]:
    """Latents, beliefs, one-step surprise and the named keys, plus each key `ahead` steps later."""
    rng = random.Random(seed)
    zs, hs, sur = [], [], []
    ys: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    ys_ahead: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    was = model.training
    model.eval()
    for _ in range(max(1, windows // batch)):
        b = episode_batch(model, data, batch, length, split, device, rng, extras=keys)
        z = model.encode({s.name: b[s.name] for s in model.sensors})
        act = b.get("action")
        prev = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1) if act is not None else None
        hb, _ = model.belief(z, prev, b.get("signal"))
        pred = model.predict(hb, act)[:, :-1, 0]
        err = ((pred.float() - z[:, 1:].float()) ** 2).mean(-1)                  # surprise at t+1, (B, T-1)
        cut = z.shape[1] - 1 - ahead
        zs.append(z[:, :cut].reshape(-1, z.shape[-1]))
        hs.append(hb[:, :cut].reshape(-1, hb.shape[-1]))
        sur.append(err[:, :cut].reshape(-1))                                     # surprise on arriving at t+1
        for k in keys:
            src = b.get(f"raw:{k}")
            if src is not None:
                ys[k].append(src[:, 1:1 + cut].reshape(-1, src.shape[-1]) if False else src[:, :cut].reshape(-1, src.shape[-1]))
                ys_ahead[k].append(src[:, ahead:ahead + cut].reshape(-1, src.shape[-1]))
    model.train(was)
    out = {"z": torch.cat(zs).float(), "h": torch.cat(hs).float(), "surprise": torch.cat(sur).float()}
    for k in keys:
        if ys[k]:
            out[k] = torch.cat(ys[k]).float()
            out[f"{k}@ahead"] = torch.cat(ys_ahead[k]).float()
    return out


def probe_report(model: WorldModelArchitecture, data: EpisodeSet, probe_keys: list[str], *, event_key: str = "",
                 ahead_steps: int = 0, windows: int = 512, ridge: float = 10.0, device: str | torch.device = "cuda",
                 seed: int = 0) -> dict[str, Any]:
    device = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    model = model.to(device)
    L = model.blueprint.stem.context_len
    keys = list(dict.fromkeys(probe_keys + ([event_key] if event_key else [])))
    bs = 32
    tr = collect(model, data, "train", keys, windows=windows, length=L, batch=bs, device=device, seed=seed, ahead=ahead_steps)
    va = collect(model, data, "val" if data.seqs["val"] else "train", keys, windows=max(bs, windows // 2), length=L,
                 batch=bs, device=device, seed=seed + 1, ahead=ahead_steps)
    report: dict[str, Any] = {"probes": {}, "ahead_steps": ahead_steps, "windows": windows}
    for k in probe_keys:
        if k not in tr:
            continue
        report["probes"][k] = {
            "from_latent_now": _ridge_r2(tr["z"], tr[k], va["z"], va[k], ridge),
            "from_belief_now": _ridge_r2(tr["h"], tr[k], va["h"], va[k], ridge),
        }
        if ahead_steps:
            report["probes"][k]["from_belief_ahead"] = _ridge_r2(tr["h"], tr[f"{k}@ahead"], va["h"], va[f"{k}@ahead"], ridge)
    report["surprise_mean"] = float(va["surprise"].mean())
    if event_key and event_key in va:
        ev = collect(model, data, "val" if data.seqs["val"] else "train", [event_key], windows=max(bs, windows // 2),
                     length=L, batch=bs, device=device, seed=seed + 1, ahead=1)
        report["surprise_auroc"] = auroc(ev["surprise"], ev[f"{event_key}@ahead"][:, 0])
        report["event_rate"] = float((va[event_key][:, 0] > 0.5).float().mean())
    return report


def render_report(report: dict[str, Any], names: dict[str, list[str]], out_path, title: str):
    """Bars of validation R^2 per probe dimension: latent now, belief now and belief ahead."""
    from PIL import Image, ImageDraw

    rows = []
    for k, v in report["probes"].items():
        labels = names.get(k) or [f"{k}[{i}]" for i in range(len(v["from_latent_now"]))]
        for i, lab in enumerate(labels):
            rows.append((lab, v["from_latent_now"][i], v["from_belief_now"][i],
                         v.get("from_belief_ahead", [None] * len(labels))[i]))
    W, rh, pad = 760, 22, 170
    H = 70 + rh * max(1, len(rows)) + 40
    im = Image.new("RGB", (W, H), (17, 20, 27))
    d = ImageDraw.Draw(im)
    d.text((12, 10), title, fill=(229, 231, 235))
    extra = f"surprise AUROC {report['surprise_auroc']:.3f}" if "surprise_auroc" in report else ""
    d.text((12, 28), f"R^2 on validation (0 = no information, 1 = exact). {extra}", fill=(156, 163, 175))
    cols = [((45, 212, 191), "latent now"), ((129, 140, 248), "belief now"), ((251, 146, 60), f"belief +{report['ahead_steps']} steps")]
    for j, (c, lab) in enumerate(cols):
        d.rectangle([pad + 160 * j, 46, pad + 160 * j + 10, 56], fill=c)
        d.text((pad + 160 * j + 14, 44), lab, fill=c)
    x0, x1 = pad, W - 20
    for i, (lab, a, b, c) in enumerate(rows):
        y = 70 + rh * i
        d.text((12, y + 4), lab[:24], fill=(229, 231, 235))
        for j, v in enumerate((a, b, c)):
            if v is None:
                continue
            vv = max(0.0, min(1.0, v))
            d.rectangle([x0, y + 2 + 6 * j, x0 + (x1 - x0) * vv, y + 6 + 6 * j], fill=cols[j][0])
    im.save(out_path)
    return out_path
