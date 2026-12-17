"""Agent world model (JEPA) built from an ArchitectureBlueprint with modality "world_model".

One network for an embodied agent, trained from scratch in pure PyTorch:

    sensors (any number of named vectors per step)
      -> sensor tokens (each sensor cut into patches, one linear embedding per sensor) + a CLS token
      -> encoder stack (bidirectional, inside one step)          -> latent z_t  (projector + BatchNorm)
    z_t + embedding(previous action)
      -> predictor stack (causal over time)                       -> belief h_t  (memory of the history)
      -> optional plastic memory (fast weights, three-factor rule) adds what was learned in this episode
    heads on h_t:
      dynamics(h_t, a_t)  -> z_{t+1} ... z_{t+H}   (prediction / anticipation)
      policy(h_t)         -> a_t                    (movement, imitation target)
      + reflex(z_t)       -> a_t                    (gated shortcut from the current latent, like a giant fibre)
      any extra target    -> named heads            (whatever else is taught: probes, events, orders)

Losses (`WorldModelArchitecture.losses`):
    prediction  mean squared error of the predicted latents at every horizon
    sigreg      Sketched Isotropic Gaussian Regulariser (LeJEPA / LeWM): random 1-D projections of the latents are
                pushed towards N(0, 1) with an Epps-Pulley characteristic-function test; this alone prevents collapse
    policy      mean squared error to the imitation target (optional)
    heads       mean squared error per extra target (optional)

The plastic memory follows differentiable plasticity (Miconi et al., 2018) with a mushroom-body shape: the belief is
expanded into many sparse "Kenyon" units (fixed random projection, top-k); a fast weight matrix from those units to the
belief starts at zero every episode and changes during the episode by  dW = eta * m_t * (k_t outer v_t) - decay * W,
where m_t is a learned modulatory ("dopamine") signal. Backprop learns eta per connection, the modulator and the
values, so at play time the agent keeps learning without backprop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blueprint import ArchitectureBlueprint, BlockStackSpec
from .modules import DiTModularBlock, make_norm


@dataclass
class SensorSpec:
    name: str
    dim: int


def parse_sensors(text: str) -> list[SensorSpec]:
    """'lum:4107, senses:6' -> [SensorSpec('lum', 4107), SensorSpec('senses', 6)]."""
    out: list[SensorSpec] = []
    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        name, _, dim = part.partition(":")
        if not dim.strip().isdigit() or int(dim) <= 0:
            raise ValueError(f"sensor '{part}' must be written name:dim, e.g. lum:4107")
        out.append(SensorSpec(name.strip(), int(dim)))
    if not out:
        raise ValueError("a world model needs at least one sensor (name:dim)")
    return out


def parse_heads(text: str) -> list[SensorSpec]:
    """Extra taught targets, same syntax as sensors ('probe:9, caught:1'); empty means none."""
    return parse_sensors(text) if str(text or "").strip() else []


def sigreg(z: torch.Tensor, num_projections: int = 256, knots: int = 17, t_max: float = 3.0) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regulariser. z (N, D). Mean over random directions of the weighted squared distance
    between the empirical characteristic function of the projected samples and that of N(0, 1)."""
    z = z.float()
    n, d = z.shape
    a = torch.randn(d, num_projections, device=z.device)
    a = a / a.norm(dim=0, keepdim=True)
    x = z @ a                                                         # (N, M)
    t = torch.linspace(0.0, t_max, knots, device=z.device)            # symmetric integrand: integrate on [0, t_max], x2
    xt = x.unsqueeze(-1) * t                                          # (N, M, K)
    re = torch.cos(xt).mean(0)
    im = torch.sin(xt).mean(0)
    target = torch.exp(-0.5 * t * t)
    err = (re - target) ** 2 + im ** 2                                # (M, K)
    w = torch.exp(-0.5 * t * t)
    stat = torch.trapezoid(err * w, t, dim=-1) * 2.0                  # (M,)
    return stat.mean()


def effective_rank(z: torch.Tensor) -> float:
    """exp(entropy of the normalised singular values): ~D for a well spread latent, ~1 for a collapsed one."""
    z = z.float() - z.float().mean(0, keepdim=True)
    s = torch.linalg.svdvals(z)
    p = s / s.sum().clamp(min=1e-9)
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()))


class SensorTokenizer(nn.Module):
    """Each named sensor vector is cut into patches of `patch` values (zero padded); one linear map per sensor plus a
    learned embedding per patch position, so a 4107-value retina becomes ~33 tokens and a 6-value sense one token."""

    def __init__(self, sensors: list[SensorSpec], hidden: int, patch: int):
        super().__init__()
        self.sensors, self.patch = sensors, max(1, patch)
        self.n_tok = [math.ceil(s.dim / self.patch) if s.dim > self.patch else 1 for s in sensors]
        self.proj = nn.ModuleDict()
        self.pos = nn.ParameterDict()
        for s, n in zip(sensors, self.n_tok):
            width = self.patch if s.dim > self.patch else s.dim
            self.proj[s.name] = nn.Linear(width, hidden)
            self.pos[s.name] = nn.Parameter(torch.randn(1, n, hidden) * 0.02)
        self.total_tokens = sum(self.n_tok)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """obs[name]: (N, dim) -> tokens (N, total_tokens, hidden)."""
        toks = []
        for s, n in zip(self.sensors, self.n_tok):
            x = obs[s.name].float()
            if s.dim > self.patch:
                pad = n * self.patch - s.dim
                if pad:
                    x = F.pad(x, (0, pad))
                x = x.view(x.shape[0], n, self.patch)
            else:
                x = x.view(x.shape[0], 1, s.dim)
            toks.append(self.proj[s.name](x) + self.pos[s.name])
        return torch.cat(toks, 1)


class PlasticMemory(nn.Module):
    """Mushroom-body-like fast-weight memory with a learned three-factor plasticity rule (see the module docstring)."""

    def __init__(self, dim: int, n_kc: int = 2048, top_frac: float = 0.05):
        super().__init__()
        self.n_kc, self.k = n_kc, max(1, int(n_kc * top_frac))
        self.register_buffer("expand", torch.randn(dim, n_kc) / math.sqrt(dim))   # fixed random projection
        self.value = nn.Linear(dim, dim)
        self.modulator = nn.Sequential(nn.Linear(dim + 1, dim // 2), nn.SiLU(), nn.Linear(dim // 2, 1))
        self.log_eta = nn.Parameter(torch.full((1,), math.log(0.1)))
        self.alpha = nn.Parameter(torch.zeros(n_kc, dim))                         # per-connection plasticity
        self.decay_logit = nn.Parameter(torch.tensor(-4.0))
        self.out_gate = nn.Parameter(torch.full((1,), 0.1))                       # small at init, but learning

    def kenyon(self, h: torch.Tensor) -> torch.Tensor:
        a = h.float() @ self.expand                                               # (B, n_kc)
        thr = a.topk(self.k, dim=-1).values[..., -1:]
        return F.relu(a - thr) / math.sqrt(self.k)

    def forward(self, h: torch.Tensor, signal: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """h (B, T, D) beliefs in time order; signal (B, T) an extra modulatory input (e.g. surprise or reward).
        Returns (h + read-out of the fast weights, modulator m (B, T)). Fast weights start at zero for each sequence."""
        B, T, D = h.shape
        W = torch.zeros(B, self.n_kc, D, device=h.device, dtype=torch.float32)
        decay = torch.sigmoid(self.decay_logit)
        eta = self.log_eta.exp()
        sig = signal if signal is not None else torch.zeros(B, T, device=h.device)
        outs, mods = [], []
        for t in range(T):
            ht = h[:, t].float()
            k = self.kenyon(ht)                                                   # (B, n_kc)
            read = torch.einsum("bk,bkd->bd", k, W + self.alpha.unsqueeze(0) * W)
            outs.append(ht + torch.tanh(self.out_gate) * read)
            m = torch.tanh(self.modulator(torch.cat([ht, sig[:, t:t + 1].float()], -1)))   # (B, 1)
            mods.append(m[:, 0])
            v = torch.tanh(self.value(ht))
            W = (1 - decay) * W + eta * m.unsqueeze(-1) * torch.einsum("bk,bd->bkd", k, v)
        return torch.stack(outs, 1).to(h.dtype), torch.stack(mods, 1)


class WorldModelArchitecture(nn.Module):
    """Sensors -> encoder -> latent; causal predictor -> belief; dynamics, policy and taught heads (module docstring)."""

    def __init__(self, blueprint: ArchitectureBlueprint):
        super().__init__()
        self.blueprint = blueprint
        self.grad_checkpointing = False
        st, hd = blueprint.stem, blueprint.head
        h, D = st.hidden_size, st.latent_dim
        self.sensors = parse_sensors(st.sensors)
        self.heads_spec = parse_heads(hd.extra_heads)
        self.action_dim, self.horizon = st.action_dim, max(1, hd.pred_horizon)

        self.tokenizer = SensorTokenizer(self.sensors, h, st.sensor_patch)
        self.cls = nn.Parameter(torch.randn(1, 1, h) * 0.02)
        stacks = list(blueprint.stacks)
        if not stacks:
            stacks = [BlockStackSpec(name="encoder", num_layers=4, hidden_size=h, modulation="none")]
        if len(stacks) == 1:
            stacks.append(BlockStackSpec(name="predictor", num_layers=4, hidden_size=h, modulation="none"))
        enc_spec, pred_specs = stacks[0], stacks[1:]

        def blocks(spec: BlockStackSpec, causal: bool) -> nn.ModuleList:
            spec = spec.model_copy(update={"modulation": "none", "hidden_size": spec.hidden_size or h})
            return nn.ModuleList(DiTModularBlock(spec, layer_idx=i, use_rope=False, causal=causal)
                                 for i in range(spec.num_layers))

        enc_h = enc_spec.hidden_size or h
        self.enc_in = nn.Identity() if enc_h == h else nn.Linear(h, enc_h)
        self.encoder = blocks(enc_spec, causal=False)
        self.enc_norm = make_norm("rmsnorm", enc_h)
        self.projector = nn.Sequential(nn.Linear(enc_h, enc_h), nn.BatchNorm1d(enc_h), nn.GELU(), nn.Linear(enc_h, D))

        ph = pred_specs[0].hidden_size or h
        self.ctx = max(2, st.context_len)
        self.z_in = nn.Linear(D, ph)
        self.a_in = nn.Linear(self.action_dim, ph) if self.action_dim > 0 else None
        self.time_pos = nn.Parameter(torch.randn(1, self.ctx, ph) * 0.02)
        self.predictor = nn.ModuleList()
        self.pred_bridges = nn.ModuleList()
        cur = ph
        for spec in pred_specs:
            sh = spec.hidden_size or cur
            self.pred_bridges.append(nn.Identity() if sh == cur else nn.Linear(cur, sh))
            self.predictor.append(blocks(spec, causal=True))
            cur = sh
        self.belief_dim = cur
        self.pred_norm = make_norm("rmsnorm", cur)
        self.memory = PlasticMemory(cur, n_kc=st.memory_units, top_frac=0.05) if st.plastic_memory else None

        act_h = cur + (cur if self.a_in is not None else 0)
        self.a_dyn = nn.Linear(self.action_dim, cur) if self.action_dim > 0 else None
        self.dynamics = nn.Sequential(nn.Linear(act_h, cur * 2), nn.SiLU(), nn.Linear(cur * 2, D * self.horizon))
        self.policy = (nn.Sequential(nn.Linear(cur, cur), nn.SiLU(), nn.Linear(cur, self.action_dim))
                       if self.action_dim > 0 and hd.policy_head else None)
        # Reflex shortcut (like the fly's giant fibre escape pathway): the current latent straight to movement, no
        # history, added to the slow policy through a learned gate that starts closed.
        self.reflex = (nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, self.action_dim))
                       if self.policy is not None and st.reflex_path else None)
        self.reflex_gate = nn.Parameter(torch.zeros(1)) if self.reflex is not None else None
        self.extra = nn.ModuleDict({s.name: nn.Sequential(nn.Linear(cur, cur), nn.SiLU(), nn.Linear(cur, s.dim))
                                    for s in self.heads_spec})

    # ---- pieces -------------------------------------------------------------------------------------------------
    def encode(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """obs[name] (B, T, dim) or (N, dim) -> latents (B, T, D) or (N, D)."""
        first = obs[self.sensors[0].name]
        seq = first.dim() == 3
        if seq:
            B, T = first.shape[:2]
            obs = {k: v.reshape(B * T, *v.shape[2:]) for k, v in obs.items()}
        x = self.tokenizer(obs)
        x = self.enc_in(torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1))
        for blk in self.encoder:
            x = self._run(blk, x)
        z = self.projector(self.enc_norm(x[:, 0]))
        return z.view(B, T, -1) if seq else z

    def belief(self, z: torch.Tensor, prev_action: torch.Tensor | None, signal: torch.Tensor | None = None):
        """z (B, T, D), prev_action (B, T, A) the action taken before each step -> belief (B, T, H), modulator."""
        T = z.shape[1]
        x = self.z_in(z)
        if self.a_in is not None and prev_action is not None:
            x = x + self.a_in(prev_action.float())
        pos = self.time_pos[:, :T] if T <= self.ctx else F.interpolate(
            self.time_pos.transpose(1, 2), size=T, mode="linear").transpose(1, 2)
        x = x + pos
        for bridge, stack in zip(self.pred_bridges, self.predictor):
            x = bridge(x)
            for blk in stack:
                x = self._run(blk, x)
        hb = self.pred_norm(x)
        mod = None
        if self.memory is not None:
            hb, mod = self.memory(hb, signal)
        return hb, mod

    def predict(self, hb: torch.Tensor, action: torch.Tensor | None) -> torch.Tensor:
        """belief (B, T, H) + action taken at each step (B, T, A) -> predicted latents (B, T, horizon, D)."""
        x = hb
        if self.a_dyn is not None and action is not None:
            x = torch.cat([hb, self.a_dyn(action.float())], -1)
        out = self.dynamics(x)
        return out.view(*hb.shape[:2], self.horizon, -1)

    def act(self, hb: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Movement from the belief (slow, with memory) plus the gated reflex on the current latent (fast)."""
        a = self.policy(hb)
        if self.reflex is not None:
            a = a + torch.tanh(self.reflex_gate) * self.reflex(z)
        return a

    def _run(self, blk: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
        return blk(x)

    # ---- training -----------------------------------------------------------------------------------------------
    def losses(self, batch: dict[str, torch.Tensor], weights: dict[str, float]) -> dict[str, torch.Tensor]:
        """batch: sensors (B, T, dim), 'action' (B, T, A), optional 'imitate' (B, T, A), 'signal' (B, T) and extra
        head targets (B, T, dim). Returns the weighted terms, their sum under 'total' and diagnostics (no grad)."""
        obs = {s.name: batch[s.name] for s in self.sensors}
        z = self.encode(obs)                                               # (B, T, D)
        B, T, D = z.shape
        act = batch.get("action")
        prev = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], 1) if act is not None else None
        hb, mod = self.belief(z, prev, batch.get("signal"))
        H = self.horizon
        out: dict[str, torch.Tensor] = {}
        pred = self.predict(hb, act)                                       # (B, T, H, D)
        terms = []
        per_h = []
        for k in range(1, H + 1):
            if T - k <= 0:
                break
            tgt = z[:, k:]
            if weights.get("stop_grad_target", 0.0):
                tgt = tgt.detach()
            e = F.mse_loss(pred[:, : T - k, k - 1].float(), tgt.float())
            terms.append(e)
            per_h.append(e.detach())
        out["prediction"] = torch.stack(terms).mean() * weights.get("prediction", 1.0)
        out["sigreg"] = sigreg(z.reshape(B * T, D), int(weights.get("sigreg_projections", 256))) * weights.get("sigreg", 0.1)
        if self.policy is not None and weights.get("policy", 0.0) > 0:
            target = batch.get("imitate", act)
            if target is not None:
                out["policy"] = F.mse_loss(self.act(hb, z).float(), target.float()) * weights["policy"]
        for s in self.heads_spec:
            if s.name in batch and weights.get("heads", 0.0) > 0:
                out[f"head:{s.name}"] = F.mse_loss(self.extra[s.name](hb).float(), batch[s.name].float()) * weights["heads"]
        out["total"] = sum(v for k, v in out.items())
        with torch.no_grad():
            zf = z.reshape(B * T, D).float()
            out["_latent_std"] = zf.std(0).mean()
            out["_pred_cos"] = F.cosine_similarity(pred[:, :-1, 0].reshape(-1, D).float(), z[:, 1:].reshape(-1, D).float(), -1).mean()
            for k, e in enumerate(per_h, 1):
                out[f"_pred_h{k}"] = e
            if mod is not None:
                out["_dopamine"] = mod.abs().mean()
        return out

    # ---- shared helpers expected by the Model Architect ---------------------------------------------------------
    def exact_param_counts(self) -> dict[str, int | float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": int(total), "total_params_m": round(total / 1e6, 2),
                "trainable_params": int(trainable), "trainable_params_m": round(trainable / 1e6, 2)}

    def warm_start_from_safetensors(self, path) -> dict[str, int]:
        """Copy every tensor whose name and shape match (for growing or changing a trained world model)."""
        from safetensors.torch import load_file

        src = load_file(str(path))
        own = self.state_dict()
        hit = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
        self.load_state_dict(hit, strict=False)
        return {"copied": len(hit), "skipped": len(src) - len(hit), "model_tensors": len(own)}

    def enable_gradient_checkpointing(self, on: bool = True) -> None:
        self.grad_checkpointing = on
