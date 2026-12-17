"""Episode sequence datasets for agents and world models (any simulator, robot log or game recording).

One or more folders (comma-separated) of `.safetensors` files, one or more episodes each. Every tensor is a time series:
    layout "time_batch":  (T, B, ...)  B parallel episodes of T steps (vectorised simulators)
    layout "time":        (T, ...)     one episode of T steps
Extra dimensions are flattened, so a sensor of shape (T, B, 32, 32) becomes 1024 values per step. Tensors whose first
dimension is not T (for example a wall layout) are ignored. Episodes are split into train and validation by file, so
validation never shares an episode with training.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open


def parse_keys(text: str) -> list[str]:
    return [k.strip() for k in str(text or "").replace(";", ",").split(",") if k.strip()]


@dataclass
class EpisodeSet:
    """In-memory episodes: `seqs[split]` is a list of dicts name -> (T, dim) float16 CPU tensors."""

    keys: list[str]
    dims: dict[str, int]
    seqs: dict[str, list[dict[str, torch.Tensor]]] = field(default_factory=lambda: {"train": [], "val": []})
    files: dict[str, list[str]] = field(default_factory=lambda: {"train": [], "val": []})
    dt: float | None = None
    roles: dict[str, list[str]] = field(default_factory=dict)   # observations, action, imitate, signal, targets, probes

    def n_steps(self, split: str = "train") -> int:
        return sum(next(iter(s.values())).shape[0] for s in self.seqs[split])

    def sample(self, batch_size: int, length: int, split: str = "train", device: str | torch.device = "cpu",
               rng: random.Random | None = None) -> dict[str, torch.Tensor]:
        """Random windows of `length` steps -> name -> (batch_size, length, dim) float32 on `device`."""
        rng = rng or random
        pool = [s for s in self.seqs[split] if next(iter(s.values())).shape[0] >= length]
        if not pool:
            raise ValueError(f"no {split} episode is at least {length} steps long")
        out: dict[str, list[torch.Tensor]] = {k: [] for k in self.keys}
        for _ in range(batch_size):
            s = rng.choice(pool)
            T = next(iter(s.values())).shape[0]
            t0 = rng.randint(0, T - length)
            for k in self.keys:
                out[k].append(s[k][t0:t0 + length])
        return {k: torch.stack(v).to(device=device, dtype=torch.float32, non_blocking=True) for k, v in out.items()}

    def summary(self) -> dict:
        return {
            "train_sequences": len(self.seqs["train"]), "val_sequences": len(self.seqs["val"]),
            "train_steps": self.n_steps("train"), "val_steps": self.n_steps("val"),
            "train_files": len(self.files["train"]), "val_files": len(self.files["val"]),
            "dims": dict(self.dims), "roles": dict(self.roles), "dt": self.dt,
        }

    def sensor_spec(self) -> str:
        """'lum:4107, senses:6' for the observation keys, ready for a world model's sensors field."""
        return ", ".join(f"{k}:{self.dims[k]}" for k in self.roles.get("observations", []))


def load_episodes(folder: str | Path | list, *, observations: str, action: str = "", imitate: str = "", signal: str = "",
                  targets: str = "", probes: str = "", layout: str = "time_batch", val_fraction: float = 0.125,
                  max_files: int = 0, seed: int = 0) -> EpisodeSet:
    roots = [Path(f) for f in folder] if isinstance(folder, (list, tuple)) else [Path(f) for f in parse_keys(str(folder))]
    files = [f for root in roots for f in sorted(root.glob("*.safetensors"))]
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"no .safetensors episodes in {', '.join(map(str, roots))}")
    roles = {"observations": parse_keys(observations), "action": parse_keys(action), "imitate": parse_keys(imitate),
             "signal": parse_keys(signal), "targets": parse_keys(targets), "probes": parse_keys(probes)}
    if not roles["observations"]:
        raise ValueError("name at least one observation key")
    for r in ("action", "imitate", "signal"):
        if len(roles[r]) > 1:
            raise ValueError(f"'{r}' takes a single key")
    keys = list(dict.fromkeys(k for r in roles.values() for k in r))

    order = list(range(len(files)))
    random.Random(seed).shuffle(order)
    n_val = int(round(len(files) * val_fraction)) if len(files) > 1 else 0
    n_val = min(max(n_val, 1 if val_fraction > 0 and len(files) > 1 else 0), len(files) - 1)
    val_idx = set(order[:n_val])

    ds = EpisodeSet(keys=keys, dims={}, roles=roles)
    for i, f in enumerate(files):
        split = "val" if i in val_idx else "train"
        with safe_open(str(f), framework="pt") as h:
            names = set(h.keys())
            missing = [k for k in keys if k not in names]
            if missing:
                raise KeyError(f"{f.name} has no tensor named {', '.join(missing)} (it has {', '.join(sorted(names))})")
            arrs = {k: h.get_tensor(k) for k in keys}
            meta = h.metadata() or {}
        T = arrs[keys[0]].shape[0]
        if any(a.shape[0] != T for a in arrs.values()):
            raise ValueError(f"{f.name}: the named tensors do not share the same number of steps")
        if layout == "time_batch":
            B = arrs[keys[0]].shape[1] if arrs[keys[0]].dim() > 1 else 1
            per = {k: (a.reshape(T, B, -1) if a.dim() > 1 else a.reshape(T, 1, 1)) for k, a in arrs.items()}
            for b in range(B):
                ds.seqs[split].append({k: v[:, b].to(torch.float16).contiguous() for k, v in per.items()})
        else:
            ds.seqs[split].append({k: a.reshape(T, -1).to(torch.float16).contiguous() for k, a in arrs.items()})
        ds.files[split].append(f"{f.parent.name}/{f.name}")
        if ds.dt is None:
            side = f.with_suffix(".json")
            try:
                import json
                ds.dt = float(json.loads(side.read_text()).get("dt")) if side.exists() else float(meta.get("dt", "nan"))
            except Exception:
                ds.dt = None
    first = ds.seqs["train"][0] if ds.seqs["train"] else ds.seqs["val"][0]
    ds.dims = {k: int(v.shape[1]) for k, v in first.items()}
    return ds
