# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the LICENSE file in this folder.
# Modified for LatentFlow: trainable adapters on frozen weights that are loaded one layer at a time.

"""The MAGI-2 transformer (482B parameters, video and sound), built for training small adapters on it.

One sequence of video, audio and text rows runs through 40 layers with four residual streams. The frozen weights stay
on disk or in RAM: a layer is on the GPU only while it runs. For the backward pass every layer runs a second time from
its saved input (``_Streamed``), so memory does not grow with the depth. Module names follow the released checkpoints.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from latentflow.models.common.adapters import AdapterLinear
from latentflow.models.magi2.config import Magi2Config
from latentflow.models.magi2.experts import ExpertBank, routed_experts, swiglu7
from latentflow.models.magi2.sequence import Layout, build_layout, time_features

NUM_MODALITY = 3  # video, audio, text


def rms_norm(x: Tensor, weight: Tensor | None, sizes: list[int], dtype: torch.dtype) -> Tensor:
    """``weight`` [m * dim]: one per modality (or one for all) over rows sorted by modality."""
    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6)
    if weight is None:
        return t.to(dtype)
    w = weight.float().view(-1, x.shape[-1])
    if w.shape[0] > 1:
        w = torch.cat([w[i].expand(n, -1) for i, n in enumerate(sizes)])
        w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
    return (t * w).to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.dtype = dtype
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: Tensor, sizes: list[int]) -> Tensor:
        return rms_norm(x, self.weight, sizes, self.dtype or x.dtype)


class GroupedLinear(nn.Module):
    """A linear layer without bias and with one weight per modality. Each weight is a layer of its own (``proj``, or
    ``proj_0`` to ``proj_2``), so every adapter type can wrap it."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.in_features, self.out_features, self.num_modality, self.dtype = in_features, out_features, num_modality, dtype
        for name in self.names():
            setattr(self, name, nn.Linear(in_features, out_features, bias=False, dtype=dtype))

    def names(self) -> list[str]:
        return ["proj"] if self.num_modality == 1 else [f"proj_{i}" for i in range(self.num_modality)]

    def set_weight(self, weight: Tensor) -> None:
        """``weight`` [m * out, in], as it is stored."""
        if weight.shape != (self.num_modality * self.out_features, self.in_features):
            raise RuntimeError(f"MAGI-2: a weight has shape {list(weight.shape)}, expected "
                               f"{[self.num_modality * self.out_features, self.in_features]}")
        for name, part in zip(self.names(), weight.split(self.out_features)):
            layer = getattr(self, name)
            layer = layer.base if isinstance(layer, AdapterLinear) else layer
            layer.weight = nn.Parameter(part.to(self.dtype), requires_grad=False)

    def forward(self, x: Tensor, sizes: list[int] | None = None) -> Tensor:
        if self.num_modality == 1:
            return self.proj(x)
        return torch.cat([getattr(self, name)(rows) for name, rows in zip(self.names(), x.split(sizes)) if rows.shape[0]])


def apply_rope(x: Tensor, rope: Tensor) -> Tensor:
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    a, b, rest = x[..., :half], x[..., half:2 * half], x[..., 2 * half:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, rest], -1).to(torch.bfloat16)


def attention_with_sinks(q: Tensor, k: Tensor, v: Tensor, sinks: Tensor) -> Tensor:
    """q [rows, H, D], k and v [rows, G, D]. A sink takes part in every row's softmax and carries no value, so it only
    scales the result by ``sigmoid(logsumexp - sink)``. On CUDA the logsumexp comes from FlashAttention, which has no
    gradient for it: there the gradient passes through the attention but not through this scale."""
    heads, repeat = q.shape[1], q.shape[1] // k.shape[1]
    q = q.transpose(0, 1).contiguous()
    k, v = (t.repeat_interleave(repeat, dim=1).transpose(0, 1).contiguous() for t in (k, v))
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        result = torch.ops.aten._scaled_dot_product_flash_attention(q[None], k[None], v[None], 0.0, False, False)
        out, logsumexp = result[0][0], result[1][0].detach()
        scale = torch.sigmoid(logsumexp.float() - sinks.float().view(heads, 1))[..., None]
        return (out.float() * scale).transpose(0, 1).to(q.dtype)
    scores = q.float() @ k.float().transpose(1, 2) * q.shape[-1] ** -0.5
    sinks = sinks.float().view(heads, 1, 1)
    top = torch.maximum(scores.amax(-1, keepdim=True), sinks).detach()
    weights = torch.exp(scores - top)
    weights = weights / (weights.sum(-1, keepdim=True) + torch.exp(sinks - top))
    return (weights @ v.float()).transpose(0, 1).to(q.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: Magi2Config, num_modality: int) -> None:
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = cfg.num_heads_q, cfg.num_heads_kv, cfg.head_dim
        self.split = [self.heads * self.head_dim, self.kv_heads * self.head_dim, self.kv_heads * self.head_dim]
        self.pre_norm = RMSNorm(cfg.hidden_size, num_modality)
        self.linear_g = GroupedLinear(cfg.hidden_size, self.heads, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(cfg.hidden_size, sum(self.split), num_modality)
        self.linear_proj = GroupedLinear(self.split[0], cfg.hidden_size, num_modality)
        self.sinks = nn.Parameter(torch.zeros(self.heads, dtype=torch.float32))
        self.q_norm = RMSNorm(self.head_dim, num_modality, dtype=torch.float32)
        self.k_norm = RMSNorm(self.head_dim, num_modality, dtype=torch.float32)

    def forward(self, x: Tensor, layout: Layout) -> Tensor:
        rows, sizes = x.shape[0], layout.sizes
        x = self.pre_norm(x, sizes)
        gate = torch.sigmoid(self.linear_g(x.float(), sizes))
        q, k, v = self.linear_qkv(x, sizes).split(self.split, dim=1)
        q = apply_rope(self.q_norm(q.reshape(rows, self.heads, self.head_dim), sizes), layout.rope)
        k = apply_rope(self.k_norm(k.reshape(rows, self.kv_heads, self.head_dim), sizes), layout.rope)
        out = attention_with_sinks(q, k, v.reshape(rows, self.kv_heads, self.head_dim), self.sinks)
        return self.linear_proj((out.float() * gate.float()[..., None]).flatten(1).to(torch.bfloat16), sizes)


class DenseMLP(nn.Module):
    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(cfg.hidden_size, NUM_MODALITY)
        self.gate_up_proj = GroupedLinear(cfg.hidden_size, 2 * cfg.dense_intermediate_size, NUM_MODALITY)
        self.down_proj = GroupedLinear(cfg.dense_intermediate_size, cfg.hidden_size, NUM_MODALITY)

    def forward(self, x: Tensor, layout: Layout, routed: Tensor | None = None) -> tuple[Tensor, None]:
        x = self.pre_norm(x, layout.sizes)
        return self.down_proj(swiglu7(self.gate_up_proj(x, layout.sizes)).to(x.dtype), layout.sizes), None


class MultiHeadMoE(nn.Module):
    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        self.heads, self.experts, self.top_k, self.route_scale = cfg.num_moe_heads, cfg.num_experts, cfg.top_k, cfg.route_scale
        self.width = cfg.routed_size // cfg.num_moe_heads
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.zeros(self.heads * self.experts, self.width, dtype=torch.float32))
        self.router.register_buffer("expert_bias", torch.zeros(self.heads * self.experts, dtype=torch.float32))
        self.bank: ExpertBank | None = None  # there only while the layer runs

    def forward(self, x: Tensor) -> Tensor:
        if self.bank is None:
            raise RuntimeError("MAGI-2: the routed experts of this layer are not loaded.")
        x = x.view(x.shape[0], self.heads, self.width)
        scores = torch.sigmoid(torch.einsum("shd,hed->hse", x.float(), self.router.weight.view(self.heads, self.experts, -1).float()))
        ids = (scores + self.router.expert_bias.view(self.heads, 1, -1)).topk(min(self.top_k, self.experts), dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return routed_experts(x, probs, ids, self.bank, self.experts).flatten(1)


class MoEMLP(nn.Module):
    """Routed experts, an expert shared by every row and one per modality."""

    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        hidden, shared, own = cfg.hidden_size, cfg.shared_intermediate_size, cfg.modality_intermediate_size
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, cfg.routed_size)
        self.merge_linear = GroupedLinear(cfg.routed_size, hidden)
        self.moe_mlp = MultiHeadMoE(cfg)
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * own, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(own, hidden, NUM_MODALITY)

    def forward(self, x: Tensor, layout: Layout, routed: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``routed``: the routed experts' result of an earlier run on the same input."""
        x = self.pre_norm(x, layout.sizes)
        if routed is None:
            routed = self.merge_linear(self.moe_mlp(self.split_linear(x)))
        shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(x)).to(x.dtype))
        own = swiglu7(self.modality_gate_up_proj(x, layout.sizes)).to(x.dtype)
        return routed + (shared + self.modality_down_proj(own, layout.sizes)), routed


class HyperConnection(nn.Module):
    """Mixes the residual streams into the input of a branch, and its output back into them."""

    def __init__(self, cfg: Magi2Config, num_modality: int) -> None:
        super().__init__()
        n = self.n = cfg.num_streams
        self.proj = GroupedLinear(n * cfg.hidden_size, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.zeros(2 * n + n * n, dtype=torch.float32))

    def pre(self, s: Tensor, sizes: list[int]) -> tuple[Tensor, Tensor, Tensor]:
        rows, n = s.shape[0], self.n
        logits = self.proj(rms_norm(s.flatten(1), None, [], torch.float32), sizes) + self.bias
        pre, post, mix = logits.split([n, n, n * n], dim=-1)
        m = torch.softmax(mix.view(rows, n, n), dim=-1) + 1e-12
        for _ in range(20):  # Sinkhorn: every row and column of the mix sums to 1
            m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
            m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
        mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)

    @staticmethod
    def post(s: Tensor, out: Tensor, spread: Tensor, mix: Tensor) -> Tensor:
        spread = torch.einsum("tn,tc->tnc", spread.float(), out.float())
        return (torch.einsum("tij,tjc->tic", mix.float(), s.float()) + spread).to(s.dtype)


class Magi2Layer(nn.Module):
    def __init__(self, cfg: Magi2Config, index: int) -> None:
        super().__init__()
        moe = cfg.is_moe(index)
        modalities = 1 if moe else NUM_MODALITY
        self.attention = Attention(cfg, modalities)
        self.mlp: nn.Module = MoEMLP(cfg) if moe else DenseMLP(cfg)
        self.mhc_attn = HyperConnection(cfg, modalities)
        self.mhc_mlp = HyperConnection(cfg, modalities)

    def _attend(self, x: Tensor, layout: Layout) -> Tensor:
        s = x.view(x.shape[0], self.mhc_attn.n, -1)
        spread, mix, inputs = self.mhc_attn.pre(s, layout.sizes)
        return HyperConnection.post(s, self.attention(inputs, layout), spread, mix)

    def forward(self, x: Tensor, layout: Layout, routed: Tensor | None = None, in_halves: bool = False) -> tuple[Tensor, Tensor | None]:
        """``in_halves``: the backward pass runs the attention half again, so the graphs of both are never there together."""
        s = checkpoint(self._attend, x, layout, use_reentrant=False, preserve_rng_state=False) if in_halves else self._attend(x, layout)
        spread, mix, inputs = self.mhc_mlp.pre(s, layout.sizes)
        out, routed = self.mlp(inputs, layout, routed)
        return HyperConnection.post(s, out, spread, mix).flatten(1), routed


class PreAdapter(nn.Module):
    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        width = cfg.hidden_size * cfg.num_streams
        self.video_embedder = nn.Linear(cfg.video_channels, width, dtype=torch.float32)
        self.text_embedder = nn.Linear(cfg.text_dim, width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(cfg.audio_channels, width, dtype=torch.float32)


class PostAdapter(nn.Module):
    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        width = cfg.hidden_size * cfg.num_streams
        self.final_linear_video = nn.Linear(width, cfg.video_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, cfg.audio_channels, bias=False, dtype=torch.float32)


class SavedInput:
    """A tensor kept in host blocks."""

    def __init__(self, blocks: list[Tensor], shape: torch.Size, dtype: torch.dtype) -> None:
        self.blocks, self.shape, self.dtype = blocks, shape, dtype

    def to(self, device: torch.device) -> Tensor:
        out = torch.empty(self.shape, dtype=self.dtype, device=device)
        for block, part in zip(self.blocks, out.view(-1).view(torch.uint8).split(HostSlots.BLOCK)):
            part.copy_(block[:part.numel()])
        return out


class HostSlots:
    """Pinned host memory for the saved layer inputs. It is used again, because pinning is slow.

    Every prompt gives another number of rows, and one backward pass needs tens of GB. PyTorch takes pinned memory in
    powers of two, so a tensor just above 1 GB would cost 2 GB: blocks of one size serve every length without waste."""

    BLOCK = 64 * 2**20

    def __init__(self) -> None:
        self.free: list[Tensor] = []

    def put(self, x: Tensor) -> SavedInput:
        blocks = []
        for part in x.detach().contiguous().view(-1).view(torch.uint8).split(self.BLOCK):
            if x.is_cuda:
                block = self.free.pop() if self.free else torch.empty(self.BLOCK, dtype=torch.uint8, pin_memory=True)
                block[:part.numel()].copy_(part)
            else:
                block = part.clone()
            blocks.append(block)
        return SavedInput(blocks, x.shape, x.dtype)

    def give_back(self, saved: SavedInput) -> None:
        self.free += [block for block in saved.blocks if block.is_pinned()]
        saved.blocks = []

    def clear(self) -> None:
        self.free.clear()
        empty = getattr(torch._C, "_host_emptyCache", None)
        if empty is not None:
            empty()


class _Streamed(torch.autograd.Function):
    """One layer, run without a graph. The backward pass runs it again from its saved input, with a graph; the
    gradients of the adapters are added to them there. The adapters must be the ones of the forward pass."""

    @staticmethod
    def forward(ctx, x: Tensor, model: "Magi2Transformer", index: int, layout: Layout) -> Tensor:
        ctx.job = model, index, layout
        with model.loaded(index, experts=True):
            out, routed = model.block.layers[index](x, layout)
        ctx.x = model.slots.put(x)
        ctx.routed = None if routed is None or model.routed_gradient else model.slots.put(routed)
        return out

    @staticmethod
    def backward(ctx, grad: Tensor):
        model, index, layout = ctx.job
        if ctx.x is None:
            raise RuntimeError("MAGI-2: a step can be used for one backward pass only.")
        x = ctx.x.to(grad.device).requires_grad_(True)
        routed = None if ctx.routed is None else ctx.routed.to(grad.device)
        with torch.enable_grad(), model.loaded(index, experts=routed is None):
            out, _ = model.block.layers[index](x, layout, routed, in_halves=True)
            torch.autograd.backward(out, grad)
        for host in (ctx.x, ctx.routed):
            if host is not None:
                model.slots.give_back(host)
        ctx.x = ctx.routed = None
        return x.grad, None, None, None


class Magi2Transformer(nn.Module):
    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        self.cfg = cfg
        #: let the gradient pass through the routed experts too. Exact, but it reads them a second time
        self.routed_gradient = False
        self.gradient_checkpointing = True  # a layer always runs again: nothing else fits
        self.weights: Any = None
        self.slots = HostSlots()
        self.pre_adapter = PreAdapter(cfg)
        self.post_adapter = PostAdapter(cfg)
        self.block = nn.Module()
        self.block.layers = nn.ModuleList(Magi2Layer(cfg, i) for i in range(cfg.num_layers))

    # --- weights --------------------------------------------------------------------------------------------
    def weight_names(self) -> dict[str, tuple[int, ...]]:
        """Name in the file -> shape, of every weight the model needs."""
        names: dict[str, tuple[int, ...]] = {}
        for path, module in self.named_modules():
            if isinstance(module, GroupedLinear):
                names[f"{path}.weight"] = (module.num_modality * module.out_features, module.in_features)
            elif isinstance(module, MultiHeadMoE):
                total, f = module.heads * module.experts, self.cfg.expert_intermediate_size
                names[f"{path}.W_gate_up"] = (total, 2 * f, module.width)
                names[f"{path}.W_down"] = (total, module.width, f)
                names[f"{path}.router.expert_bias"] = (total,)
        for path, parameter in self.named_parameters():
            owner = path.rsplit(".", 2)
            if not (len(owner) == 3 and owner[1].startswith("proj") and f"{owner[0]}.weight" in names):
                names[path] = tuple(parameter.shape)
        return names

    def attach(self, weights: Any, device: torch.device) -> None:
        """Take the frozen weights from ``weights`` (see ``weights.py``). Call it before adding adapters."""
        needed, found = set(self.weight_names()), set(weights.names())
        if needed != found:
            missing, unknown = sorted(needed - found), sorted(found - needed)
            raise RuntimeError(f"This is not a complete MAGI-2 checkpoint: {len(missing)} weights missing {missing[:3]}, "
                               f"{len(unknown)} unknown {unknown[:3]}.")
        self.requires_grad_(False)
        self.weights, self.device = weights, device
        self._layer_names: dict[int, list[str]] = {}
        for name in sorted(needed):
            if name.startswith("block.layers."):
                if not name.endswith((".W_gate_up", ".W_down")):
                    self._layer_names.setdefault(int(name.split(".")[2]), []).append(name)
            else:
                self._set(name, weights.tensor(name, device))

    def _set(self, name: str, tensor: Tensor | None) -> None:
        path, _, leaf = name.rpartition(".")
        module = self.get_submodule(path)
        if isinstance(module, GroupedLinear):
            if tensor is None:
                tensor = torch.empty(module.num_modality * module.out_features, module.in_features, device="meta")
            module.set_weight(tensor)
            return
        old = getattr(module, leaf)
        if tensor is None:
            tensor = torch.empty(old.shape, dtype=old.dtype, device="meta")
        if tensor.shape != old.shape:
            raise RuntimeError(f"MAGI-2: '{name}' has shape {list(tensor.shape)}, expected {list(old.shape)}")
        if leaf in module._buffers:
            module._buffers[leaf] = tensor.to(old.dtype)
        else:
            module._parameters[leaf] = nn.Parameter(tensor.to(old.dtype), requires_grad=False)

    @contextmanager
    def loaded(self, index: int, experts: bool):
        """The frozen weights of one layer, on the training device."""
        moe = getattr(self.block.layers[index].mlp, "moe_mlp", None)
        try:
            for name in self._layer_names[index]:
                self._set(name, self.weights.tensor(name, self.device))
            if moe is not None and experts:
                moe.bank = self.weights.experts(index, self.device)
            yield
        finally:
            for name in self._layer_names[index]:
                self._set(name, None)
            if moe is not None:
                moe.bank = None

    # --- forward --------------------------------------------------------------------------------------------
    def first_trainable(self) -> int:
        """The backward pass can stop at this layer."""
        for index, layer in enumerate(self.block.layers):
            if any(p.requires_grad for p in layer.parameters()):
                return index
        return len(self.block.layers)

    def forward(self, video: Tensor, audio: Tensor, text: Tensor, video_time: float, audio_time: float,
                fps: float = 12.5, return_video_features: bool = False, features_only: bool = False) -> tuple[Tensor, ...] | Tensor:
        """video [C, T, H, W], audio [A, 64] (A may be 0), text [L, 5120]; times in 0 to 1. Returns both velocities
        (noise minus clean), in fp32. When ``return_video_features=True``, also returns pooled middle-layer video
        features ``[hidden_size * num_streams]`` (zero audio leakage) for video-only critic GAN training.
        ``features_only=True`` returns just those features and does not run the layers after them."""
        cfg, embed = self.cfg, self.pre_adapter
        channels, *grid = video.shape
        layout = build_layout(cfg, tuple(grid), audio.shape[0], text.shape[0], fps, video.device)
        with torch.set_grad_enabled(video.requires_grad):
            vid_in = embed.video_embedder(video.flatten(1).t().float())
        with torch.no_grad():
            parts = [embed.audio_embedder(audio.float()), embed.text_embedder(text.float())]
            times = torch.cat([torch.full((n,), t, device=video.device) for n, t in zip(layout.sizes, (video_time, audio_time, 0.0))])
            t_feat = time_features(cfg.time_channels, times).to(torch.bfloat16)
        hidden = torch.cat([vid_in.to(torch.bfloat16), *(part.to(torch.bfloat16) for part in parts)])
        if video.requires_grad:
            hidden = torch.cat([t_feat, hidden[:, cfg.time_channels:]], dim=1)
        else:
            hidden[:, :cfg.time_channels] = t_feat
        start = 0 if video.requires_grad else (self.first_trainable() if torch.is_grad_enabled() else cfg.num_layers)
        tap_layer = cfg.num_layers // 2
        video_feat: Tensor | None = None
        for index in range(cfg.num_layers):
            if index < start:
                with torch.no_grad(), self.loaded(index, experts=True):
                    hidden = self.block.layers[index](hidden, layout)[0]
            else:
                hidden = _Streamed.apply(hidden.requires_grad_(True) if (index == start and not hidden.requires_grad) else hidden,
                                         self, index, layout)
            if (return_video_features or features_only) and index == tap_layer:
                video_feat = hidden[:layout.sizes[0]].float().mean(dim=0)
                if features_only:
                    return video_feat
        rows, heard, _ = hidden.split(layout.sizes)
        post = self.post_adapter
        out = post.final_linear_video(rms_norm(rows, None, [], torch.float32))
        sound = post.final_linear_audio(rms_norm(heard, None, [], torch.float32))
        vid_out = out.t().reshape(channels, *grid)
        if return_video_features:
            if video_feat is None:
                video_feat = rows.float().mean(dim=0)
            return vid_out, sound, video_feat
        return vid_out, sound

    def close(self) -> None:
        self.slots.clear()
        if self.weights is not None:
            self.weights.close()
            self.weights = None
