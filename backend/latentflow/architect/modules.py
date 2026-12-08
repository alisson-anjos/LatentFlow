"""Pure-PyTorch compiler from ArchitectureBlueprint -> real runnable, trainable nn.Module (zero diffusers/peft)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .blueprint import (
    ArchitectureBlueprint,
    BlockStackSpec,
    FFNType,
    NormType,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms).to(orig_dtype) * self.weight


def make_norm(norm_type: NormType, dim: int) -> nn.Module:
    return RMSNorm(dim) if norm_type == "rmsnorm" else nn.LayerNorm(dim)


def sinusoidal_timestep_embedding(t: torch.Tensor, dim: int = 256, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / max(half, 1))
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def apply_rope_1d(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply 1D RoPE to [B, H, S, D]."""
    _, _, seq_len, dim = x.shape
    half = dim // 2
    if half == 0:
        return x
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()[None, None, :, :].to(x.dtype)
    sin = freqs.sin()[None, None, :, :].to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if dim > 2 * half:
        out = torch.cat([out, x[..., 2 * half:]], dim=-1)
    return out


def _rotate_axis(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply 1D rotary embedding along a slice [B, H, S, D_axis] using explicit per-token positions [S]."""
    dim = x.shape[-1]
    half = dim // 2
    if half == 0:
        return x
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    freqs = torch.outer(pos.to(device=x.device, dtype=torch.float32), inv_freq)
    cos = freqs.cos()[None, None, :, :].to(x.dtype)
    sin = freqs.sin()[None, None, :, :].to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if dim > 2 * half:
        out = torch.cat([out, x[..., 2 * half:]], dim=-1)
    return out


def apply_rope_nd(x: torch.Tensor, grid_shape: tuple[int, ...] | None, base: float = 10000.0) -> torch.Tensor:
    """Apply true 2D Axial RoPE or 3D Spatio-Temporal RoPE to image/video tokens (and 1D RoPE to any trailing cond/audio tokens)."""
    if not grid_shape or len(grid_shape) <= 1:
        return apply_rope_1d(x, base=base)
    n_grid = 1
    for g in grid_shape:
        n_grid *= g
    seq_len, dim = x.shape[2], x.shape[3]
    if n_grid > seq_len or dim < 4:
        return apply_rope_1d(x, base=base)

    x_grid = x[:, :, :n_grid, :]
    if len(grid_shape) == 2:
        gh, gw = grid_shape
        dh = (dim // 4) * 2
        dw = dim - dh
        ys = torch.arange(gh, device=x.device).repeat_interleave(gw)
        xs = torch.arange(gw, device=x.device).repeat(gh)
        rot_grid = torch.cat([
            _rotate_axis(x_grid[..., :dh], ys, base=base),
            _rotate_axis(x_grid[..., dh:dh + dw], xs, base=base),
        ], dim=-1)
    else:
        gt, gh, gw = grid_shape[0], grid_shape[1], grid_shape[2]
        dt = max(2, (dim // 6) * 2)
        dh = max(2, ((dim - dt) // 4) * 2)
        dw = dim - dt - dh
        ts = torch.arange(gt, device=x.device).repeat_interleave(gh * gw)
        ys = torch.arange(gh, device=x.device).repeat_interleave(gw).repeat(gt)
        xs = torch.arange(gw, device=x.device).repeat(gt * gh)
        rot_grid = torch.cat([
            _rotate_axis(x_grid[..., :dt], ts, base=base),
            _rotate_axis(x_grid[..., dt:dt + dh], ys, base=base),
            _rotate_axis(x_grid[..., dt + dh:dt + dh + dw], xs, base=base),
        ], dim=-1)

    if n_grid == seq_len:
        return rot_grid
    # Trailing conditioning / audio tokens get clean 1D RoPE
    x_tail = apply_rope_1d(x[:, :, n_grid:, :], base=base)
    return torch.cat([rot_grid, x_tail], dim=2)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, gate_act: str = "silu"):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.gate_act = gate_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act = F.silu(self.gate_proj(x)) if self.gate_act == "silu" else F.gelu(self.gate_proj(x))
        return self.down_proj(act * self.up_proj(x))


class StandardMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class SparseMoEFFN(nn.Module):
    """Pure-PyTorch Sparse Top-K Mixture-of-Experts with optional shared expert."""

    def __init__(self, dim: int, hidden_dim: int, num_experts: int = 8, top_k: int = 2, shared_expert: bool = True):
        super().__init__()
        self.num_experts = max(2, num_experts)
        self.top_k = max(1, min(top_k, self.num_experts))
        self.router = nn.Linear(dim, self.num_experts, bias=False)
        expert_hidden = max(64, int(round((hidden_dim * 0.5) / 64.0) * 64))
        self.experts = nn.ModuleList([SwiGLU(dim, expert_hidden) for _ in range(self.num_experts)])
        self.shared = SwiGLU(dim, hidden_dim) if shared_expert else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xf = x.reshape(-1, orig_shape[-1])
        logits = self.router(xf)
        weights, indices = torch.topk(F.softmax(logits, dim=-1, dtype=torch.float32), self.top_k, dim=-1)
        weights = (weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)

        out = torch.zeros_like(xf)
        for e_idx in range(self.num_experts):
            mask = indices == e_idx
            if not mask.any():
                continue
            tok_idx, k_pos = torch.where(mask)
            e_out = self.experts[e_idx](xf.index_select(0, tok_idx))
            w = weights[tok_idx, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_idx, e_out * w)

        out = out.reshape(orig_shape)
        if self.shared is not None:
            out = out + self.shared(x)
        return out


def make_ffn(dim: int, mlp_ratio: float, ffn_type: FFNType, num_experts: int, top_k: int, shared_expert: bool) -> nn.Module:
    inner = max(64, int(round((dim * mlp_ratio) / 64.0) * 64))
    if ffn_type == "swiglu":
        return SwiGLU(dim, inner, gate_act="silu")
    if ffn_type == "geglu":
        return SwiGLU(dim, inner, gate_act="gelu")
    if ffn_type == "moe":
        return SparseMoEFFN(dim, inner, num_experts=num_experts, top_k=top_k, shared_expert=shared_expert)
    return StandardMLP(dim, inner)


class ModularAttention(nn.Module):
    """Supports MHA, GQA, and Gated Linear Attention (O(N)) with optional QK-Norm and RoPE."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        attention_type: str = "mha",
        qk_norm: bool = True,
        norm_type: NormType = "rmsnorm",
        use_rope: bool = True,
        causal: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = max(1, num_heads)
        self.head_dim = max(16, dim // self.num_heads)
        self.inner_dim = self.num_heads * self.head_dim
        if attention_type == "gqa":
            # Ensure num_kv_heads evenly divides num_heads
            kv = max(1, min(num_kv_heads, self.num_heads))
            while self.num_heads % kv != 0 and kv > 1:
                kv -= 1
            self.num_kv_heads = kv
        else:
            self.num_kv_heads = self.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.attention_type = attention_type
        self.use_rope = use_rope
        self.causal = causal

        self.q_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, dim, bias=False)
        if attention_type == "linear_attn":
            self.z_gate = nn.Linear(dim, self.inner_dim, bias=False)
        else:
            self.z_gate = None
        self.q_norm = make_norm(norm_type, self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = make_norm(norm_type, self.head_dim) if qk_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        grid_shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        kv_in = context if context is not None else x
        S_kv = kv_in.shape[1]

        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, S_kv, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, S_kv, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.use_rope and context is None:
            q = apply_rope_nd(q, grid_shape)
            k = apply_rope_nd(k, grid_shape)

        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if self.attention_type == "linear_attn" and context is None:
            # Gated O(N) positive-feature linear attention (fast, differentiable, causal-compatible)
            qf = F.elu(q.float()) + 1.0
            kf = F.elu(k.float()) + 1.0
            vf = v.float()
            if self.causal:
                kv_cumsum = torch.cumsum(kf.unsqueeze(-1) * vf.unsqueeze(-2), dim=2)
                k_cumsum = torch.cumsum(kf, dim=2).unsqueeze(-1)
                num = torch.einsum("bhsd,bhsde->bhse", qf, kv_cumsum)
                den = torch.einsum("bhsd,bhsde->bhse", qf, k_cumsum).clamp(min=1e-4)
                out = (num / den).to(x.dtype)
            else:
                kv = torch.einsum("bhsd,bhse->bhde", kf, vf)
                z = 1.0 / (torch.einsum("bhsd,bhd->bhs", qf, kf.sum(dim=2)).clamp(min=1e-4))
                out = (torch.einsum("bhsd,bhde,bhs->bhse", qf, kv, z)).to(x.dtype)
            out = out.transpose(1, 2).contiguous().view(B, S, self.inner_dim)
            if self.z_gate is not None:
                out = out * F.silu(self.z_gate(x))
            return self.o_proj(out)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=(self.causal and context is None))
        out = out.transpose(1, 2).contiguous().view(B, S, self.inner_dim)
        return self.o_proj(out)


class DiTModularBlock(nn.Module):
    """Single-stream DiT / Decoder / Hybrid block with optional AdaLN-Zero and Cross-Attention."""

    def __init__(self, spec: BlockStackSpec, layer_idx: int, use_rope: bool, causal: bool):
        super().__init__()
        dim = spec.hidden_size
        self.modulation_type = spec.modulation
        self.norm1 = make_norm(spec.norm_type, dim)

        attn_kind = spec.attention_type
        if spec.block_type == "hybrid_block":
            attn_kind = "gqa" if ((layer_idx + 1) % max(1, spec.hybrid_full_every) == 0) else "linear_attn"
        self.attn = (
            ModularAttention(
                dim=dim,
                num_heads=spec.num_heads,
                num_kv_heads=spec.num_kv_heads,
                attention_type="mha" if attn_kind == "cross_attn" else attn_kind,
                qk_norm=spec.qk_norm,
                norm_type=spec.norm_type,
                use_rope=use_rope,
                causal=causal,
            )
            if attn_kind != "none"
            else None
        )

        self.has_cross = (spec.attention_type == "cross_attn") or (spec.modulation == "cross_attn")
        if self.has_cross:
            self.norm_cross = make_norm(spec.norm_type, dim)
            self.cross_attn = ModularAttention(
                dim=dim,
                num_heads=spec.num_heads,
                num_kv_heads=spec.num_kv_heads,
                attention_type="mha",
                qk_norm=spec.qk_norm,
                norm_type=spec.norm_type,
                use_rope=False,
                causal=False,
            )
        else:
            self.norm_cross = None
            self.cross_attn = None

        self.norm2 = make_norm(spec.norm_type, dim)
        self.ffn = make_ffn(dim, spec.mlp_ratio, spec.ffn_type, spec.num_experts, spec.top_k, spec.shared_expert)

        if self.modulation_type == "adaln_zero":
            self.ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
            nn.init.zeros_(self.ada_lin[1].weight)
            nn.init.zeros_(self.ada_lin[1].bias)
        else:
            self.ada_lin = None

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        grid_shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if self.ada_lin is not None and t_emb is not None:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_lin(t_emb).chunk(6, dim=-1)
            if self.attn is not None:
                h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
                x = x + gate_msa.unsqueeze(1) * self.attn(h, grid_shape=grid_shape)
            if self.cross_attn is not None and cond is not None:
                x = x + self.cross_attn(self.norm_cross(x), context=cond)
            h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
            x = x + gate_mlp.unsqueeze(1) * self.ffn(h2)
            return x

        if self.attn is not None:
            x = x + self.attn(self.norm1(x), grid_shape=grid_shape)
        if self.cross_attn is not None and cond is not None:
            x = x + self.cross_attn(self.norm_cross(x), context=cond)
        x = x + self.ffn(self.norm2(x))
        return x


class MMDiTDualStreamBlock(nn.Module):
    """FLUX / SD3-style Dual-Stream Joint Attention block (image stream + text stream)."""

    def __init__(self, spec: BlockStackSpec, use_rope: bool):
        super().__init__()
        dim = spec.hidden_size
        self.img_norm1 = make_norm(spec.norm_type, dim)
        self.txt_norm1 = make_norm(spec.norm_type, dim)
        self.joint_attn = ModularAttention(
            dim=dim,
            num_heads=spec.num_heads,
            num_kv_heads=spec.num_kv_heads,
            attention_type="mha",
            qk_norm=spec.qk_norm,
            norm_type=spec.norm_type,
            use_rope=use_rope,
            causal=False,
        )
        self.img_norm2 = make_norm(spec.norm_type, dim)
        self.txt_norm2 = make_norm(spec.norm_type, dim)
        self.img_ffn = make_ffn(dim, spec.mlp_ratio, spec.ffn_type, spec.num_experts, spec.top_k, spec.shared_expert)
        self.txt_ffn = make_ffn(dim, spec.mlp_ratio, spec.ffn_type, spec.num_experts, spec.top_k, spec.shared_expert)
        self.img_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.txt_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.img_ada[1].weight)
        nn.init.zeros_(self.img_ada[1].bias)
        nn.init.zeros_(self.txt_ada[1].weight)
        nn.init.zeros_(self.txt_ada[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        grid_shape: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if cond is None:
            if t_emb is not None:
                s1, sc1, g1, s2, sc2, g2 = self.img_ada(t_emb).chunk(6, dim=-1)
                x = x + g1.unsqueeze(1) * self.joint_attn(self.img_norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1), grid_shape=grid_shape)
                x = x + g2.unsqueeze(1) * self.img_ffn(self.img_norm2(x) * (1 + sc2.unsqueeze(1)) + s2.unsqueeze(1))
            else:
                x = x + self.joint_attn(self.img_norm1(x), grid_shape=grid_shape)
                x = x + self.img_ffn(self.img_norm2(x))
            return x, None

        n_img = x.shape[1]
        if t_emb is not None:
            is1, isc1, ig1, is2, isc2, ig2 = self.img_ada(t_emb).chunk(6, dim=-1)
            ts1, tsc1, tg1, ts2, tsc2, tg2 = self.txt_ada(t_emb).chunk(6, dim=-1)
            img_in = self.img_norm1(x) * (1 + isc1.unsqueeze(1)) + is1.unsqueeze(1)
            txt_in = self.txt_norm1(cond) * (1 + tsc1.unsqueeze(1)) + ts1.unsqueeze(1)
            joint = self.joint_attn(torch.cat([img_in, txt_in], dim=1), grid_shape=grid_shape)
            x = x + ig1.unsqueeze(1) * joint[:, :n_img]
            cond = cond + tg1.unsqueeze(1) * joint[:, n_img:]
            x = x + ig2.unsqueeze(1) * self.img_ffn(self.img_norm2(x) * (1 + isc2.unsqueeze(1)) + is2.unsqueeze(1))
            cond = cond + tg2.unsqueeze(1) * self.txt_ffn(self.txt_norm2(cond) * (1 + tsc2.unsqueeze(1)) + ts2.unsqueeze(1))
            return x, cond

        joint = self.joint_attn(torch.cat([self.img_norm1(x), self.txt_norm1(cond)], dim=1), grid_shape=grid_shape)
        x = x + joint[:, :n_img]
        cond = cond + joint[:, n_img:]
        x = x + self.img_ffn(self.img_norm2(x))
        cond = cond + self.txt_ffn(self.txt_norm2(cond))
        return x, cond


class UNetResBlock2D(nn.Module):
    """Residual Conv2D block with GroupNorm and optional timestep modulation."""

    def __init__(self, dim: int):
        super().__init__()
        groups = min(32, dim)
        while dim % groups != 0 and groups > 1:
            groups -= 1
        self.norm1 = nn.GroupNorm(groups, dim)
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, dim)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.t_proj = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        if t_emb is not None:
            h = h + self.t_proj(t_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class CompiledArchitecture(nn.Module):
    """Real pure-PyTorch nn.Module compiled directly from an ArchitectureBlueprint."""

    def __init__(self, blueprint: ArchitectureBlueprint):
        super().__init__()
        self.blueprint = blueprint
        self.grad_checkpointing = False
        stem = blueprint.stem
        h = stem.hidden_size

        # 1. Input stem (+ optional guide channels for Head Swap / Edit + optional parallel Audio stem for Omni AV!)
        eff_in_ch = stem.in_channels + max(0, stem.guide_channels)
        if stem.stem_type == "patch_embed_2d":
            self.stem = nn.Conv2d(eff_in_ch, h, kernel_size=stem.patch_size, stride=stem.patch_size)
        elif stem.stem_type == "patch_embed_3d":
            self.stem = nn.Conv3d(
                eff_in_ch,
                h,
                kernel_size=(stem.temporal_patch_size, stem.patch_size, stem.patch_size),
                stride=(stem.temporal_patch_size, stem.patch_size, stem.patch_size),
            )
        elif stem.stem_type == "patch_embed_1d":
            self.stem = nn.Conv1d(eff_in_ch, h, kernel_size=stem.audio_patch_size, stride=stem.audio_patch_size)
        elif stem.stem_type == "token_embed":
            self.stem = nn.Embedding(stem.vocab_size, h)
        else:
            self.stem = nn.Conv2d(eff_in_ch, h, kernel_size=3, padding=1)

        # Parallel Audio stem for Omni Audio+Video DiT (MiniMax-H3 style)
        if blueprint.modality == "omni_av_dit":
            self.audio_stem = nn.Conv1d(stem.audio_channels, h, kernel_size=stem.audio_patch_size, stride=stem.audio_patch_size)
            self.video_mod_emb = nn.Parameter(torch.zeros(1, 1, h))
            self.audio_mod_emb = nn.Parameter(torch.zeros(1, 1, h))
        else:
            self.audio_stem = None
            self.video_mod_emb = None
            self.audio_mod_emb = None

        # Optional timestep & text conditioning projections
        if blueprint.modality in ("image_dit", "video_dit", "audio_dit", "omni_av_dit", "unet"):
            self.time_embed = nn.Sequential(nn.Linear(256, h), nn.SiLU(), nn.Linear(h, h))
            self.cond_proj = nn.Linear(stem.cond_dim, h) if stem.cond_dim > 0 else None
        else:
            self.time_embed = None
            self.cond_proj = None

        # 2. Block stacks (with automatic width adapters if consecutive stacks change hidden_size!)
        self.stacks = nn.ModuleList()
        self.stack_bridges = nn.ModuleList()
        self.stack_kinds: list[str] = []
        cur_dim = h
        use_rope = stem.pos_encoding in ("rope_1d", "rope_2d", "rope_3d")
        causal = blueprint.modality == "llm"

        for st in blueprint.stacks:
            if st.hidden_size != cur_dim:
                if st.block_type == "unet_resblock":
                    self.stack_bridges.append(nn.Conv2d(cur_dim, st.hidden_size, kernel_size=1))
                else:
                    self.stack_bridges.append(nn.Linear(cur_dim, st.hidden_size))
                cur_dim = st.hidden_size
            else:
                self.stack_bridges.append(nn.Identity())

            blocks = nn.ModuleList()
            for li in range(st.num_layers):
                if st.block_type == "unet_resblock":
                    blocks.append(UNetResBlock2D(st.hidden_size))
                elif st.block_type == "mmdit_block":
                    blocks.append(MMDiTDualStreamBlock(st, use_rope=use_rope))
                else:
                    blocks.append(DiTModularBlock(st, layer_idx=li, use_rope=use_rope, causal=causal))
            self.stacks.append(blocks)
            self.stack_kinds.append(st.block_type)

        # 3. Output head (+ parallel Audio head for Omni AV DiT)
        head = blueprint.head
        self.final_norm = make_norm("rmsnorm", cur_dim) if head.head_type != "conv_out_2d" else nn.Identity()
        if head.head_type == "unpatchify_2d":
            self.head = nn.Linear(cur_dim, head.out_channels * (head.patch_size ** 2))
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        elif head.head_type == "unpatchify_3d":
            self.head = nn.Linear(cur_dim, head.out_channels * head.temporal_patch_size * (head.patch_size ** 2))
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        elif head.head_type == "unpatchify_1d":
            self.head = nn.Linear(cur_dim, head.out_channels * head.audio_patch_size)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        elif head.head_type == "lm_head":
            self.head = nn.Linear(cur_dim, head.vocab_size, bias=False)
        else:
            self.head = nn.Conv2d(cur_dim, head.out_channels, kernel_size=3, padding=1)

        if blueprint.modality == "omni_av_dit":
            self.audio_final_norm = make_norm("rmsnorm", cur_dim)
            self.audio_head = nn.Linear(cur_dim, head.audio_channels * head.audio_patch_size)
            nn.init.zeros_(self.audio_head.weight)
            nn.init.zeros_(self.audio_head.bias)
        else:
            self.audio_final_norm = None
            self.audio_head = None

        self.apply_freeze_and_zero_init()

    def apply_freeze_and_zero_init(self) -> None:
        """Apply per-node `frozen` (requires_grad=False) and ControlNet `zero_init_residual` policies."""
        bp = self.blueprint
        if bp.stem.frozen:
            for mod in (self.stem, getattr(self, "audio_stem", None), getattr(self, "time_embed", None), getattr(self, "cond_proj", None)):
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad_(False)
        for st_spec, st_mod in zip(bp.stacks, self.stacks):
            if st_spec.zero_init_residual:
                # ControlNet / Adapter zero-init: newly added blocks start with 0 residual impact at step 0!
                for name, mod in st_mod.named_modules():
                    if isinstance(mod, (nn.Linear, nn.Conv2d)) and any(k in name for k in ("o_proj", "out_proj", "w2", "down_proj", "conv2")):
                        nn.init.zeros_(mod.weight)
                        if mod.bias is not None:
                            nn.init.zeros_(mod.bias)
            if st_spec.frozen:
                for p in st_mod.parameters():
                    p.requires_grad_(False)
        if bp.head.frozen:
            for mod in (self.final_norm, self.head, getattr(self, "audio_final_norm", None), getattr(self, "audio_head", None)):
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad_(False)

    def _run_block(self, blk: nn.Module, x: torch.Tensor, t_emb: torch.Tensor | None, cond: torch.Tensor | None, kind: str, grid_shape: tuple[int, ...] | None = None):
        if kind == "unet_resblock":
            return blk(x, t_emb), cond
        if kind == "mmdit_block":
            return blk(x, t_emb, cond, grid_shape=grid_shape)
        return blk(x, t_emb, cond, grid_shape=grid_shape), cond

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        guide: torch.Tensor | None = None,
        audio: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        stem_spec = self.blueprint.stem
        head_spec = self.blueprint.head

        # Concatenate optional clean guide/reference channels (for Head Swap / Edit / Control)
        x_in = x
        if stem_spec.guide_channels > 0 and stem_spec.stem_type != "token_embed":
            if guide is None:
                g_shape = list(x.shape)
                g_shape[1] = stem_spec.guide_channels
                guide = torch.zeros(g_shape, device=x.device, dtype=x.dtype)
            x_in = torch.cat([x, guide], dim=1)

        t_emb = None
        if self.time_embed is not None:
            if timesteps is None:
                timesteps = torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)
            t_emb = self.time_embed(sinusoidal_timestep_embedding(timesteps, 256).to(self.time_embed[0].weight.dtype))

        c_tok = self.cond_proj(cond) if (self.cond_proj is not None and cond is not None) else None
        if c_tok is not None and c_tok.shape[1] >= 64:
            # Add 2D spatial sinusoidal positional encoding to reference-image conditioning tokens so
            # the model knows exact spatial layout (face, hair, outfit) of Ref #2 instead of a scrambled bag of patches!
            S_c, D_c = c_tok.shape[1], c_tok.shape[2]
            pos = torch.arange(S_c, device=c_tok.device, dtype=torch.float32)
            pe = sinusoidal_timestep_embedding(pos, D_c).to(dtype=c_tok.dtype) * 0.1
            c_tok = c_tok + pe.unsqueeze(0)

        # Stem encoding
        grid_shape: tuple[int, ...] = ()
        n_vid_tokens = 0
        audio_grid_len = 0
        if stem_spec.stem_type == "patch_embed_2d":
            feat = self.stem(x_in)  # [B, D, Gh, Gw]
            B, D, Gh, Gw = feat.shape
            grid_shape = (Gh, Gw)
            h = feat.flatten(2).transpose(1, 2)  # [B, Gh*Gw, D]
        elif stem_spec.stem_type == "patch_embed_3d":
            feat = self.stem(x_in)  # [B, D, Gt, Gh, Gw]
            B, D, Gt, Gh, Gw = feat.shape
            grid_shape = (Gt, Gh, Gw)
            h = feat.flatten(2).transpose(1, 2)
            if self.audio_stem is not None:
                if audio is None:
                    audio = torch.zeros(B, stem_spec.audio_channels, stem_spec.sample_audio_len, device=x.device, dtype=x.dtype)
                a_feat = self.audio_stem(audio)  # [B, D, Ga]
                audio_grid_len = a_feat.shape[2]
                a_tok = a_feat.transpose(1, 2) + self.audio_mod_emb
                n_vid_tokens = h.shape[1]
                h = torch.cat([h + self.video_mod_emb, a_tok], dim=1)
        elif stem_spec.stem_type == "patch_embed_1d":
            feat = self.stem(x_in)  # [B, D, Ga]
            audio_grid_len = feat.shape[2]
            h = feat.transpose(1, 2)
        elif stem_spec.stem_type == "token_embed":
            h = self.stem(x_in.long())
        else:
            h = self.stem(x_in)  # [B, D, H, W]

        # Stacks (supports native Multi-GPU Block-Parallel across cuda:0 .. cuda:N-1!)
        rope_grid = grid_shape if stem_spec.pos_encoding in ("rope_2d", "rope_3d") else None
        for bridge, blocks, kind in zip(self.stack_bridges, self.stacks, self.stack_kinds):
            b_dev = next((p.device for p in bridge.parameters()), h.device)
            if h.device != b_dev:
                h = h.to(b_dev)
            if c_tok is not None and c_tok.device != b_dev:
                c_tok = c_tok.to(b_dev)
            h = bridge(h)
            if c_tok is not None and not isinstance(bridge, nn.Identity) and isinstance(bridge, nn.Linear):
                c_tok = bridge(c_tok)
            for blk in blocks:
                blk_dev = next((p.device for p in blk.parameters()), h.device)
                if h.device != blk_dev:
                    h = h.to(blk_dev)
                t_cur = t_emb.to(blk_dev) if (t_emb is not None and t_emb.device != blk_dev) else t_emb
                c_cur = c_tok.to(blk_dev) if (c_tok is not None and c_tok.device != blk_dev) else c_tok
                if self.grad_checkpointing and self.training and kind != "mmdit_block":
                    def _fn(inp, _b=blk, _k=kind, _g=rope_grid, _t=t_cur, _c=c_cur):
                        out_h, _ = self._run_block(_b, inp, _t, _c, _k, _g)
                        return out_h
                    h = checkpoint(_fn, h, use_reentrant=False)
                else:
                    h, c_tok = self._run_block(blk, h, t_cur, c_cur, kind, rope_grid)

        # Ensure h is back on head's device for final projection
        head_dev = next((p.device for p in self.head.parameters()), h.device)
        if h.device != head_dev:
            h = h.to(head_dev)

        # Head decoding
        if head_spec.head_type == "unpatchify_2d":
            h = self.head(self.final_norm(h))
            p = head_spec.patch_size
            c = head_spec.out_channels
            Gh, Gw = grid_shape
            h = h.view(x.shape[0], Gh, Gw, c, p, p).permute(0, 3, 1, 4, 2, 5).contiguous()
            return h.view(x.shape[0], c, Gh * p, Gw * p)
        if head_spec.head_type == "unpatchify_3d":
            if self.audio_head is not None:
                h_vid, h_aud = h[:, :n_vid_tokens], h[:, n_vid_tokens:]
                hv = self.head(self.final_norm(h_vid))
                pt, p = head_spec.temporal_patch_size, head_spec.patch_size
                c = head_spec.out_channels
                Gt, Gh, Gw = grid_shape
                hv = hv.view(x.shape[0], Gt, Gh, Gw, c, pt, p, p).permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
                vid_out = hv.view(x.shape[0], c, Gt * pt, Gh * p, Gw * p)

                ha = self.audio_head(self.audio_final_norm(h_aud))
                pa, ca = head_spec.audio_patch_size, head_spec.audio_channels
                ha = ha.view(x.shape[0], audio_grid_len, ca, pa).permute(0, 2, 1, 3).contiguous()
                aud_out = ha.view(x.shape[0], ca, audio_grid_len * pa)
                return vid_out, aud_out

            h = self.head(self.final_norm(h))
            pt, p = head_spec.temporal_patch_size, head_spec.patch_size
            c = head_spec.out_channels
            Gt, Gh, Gw = grid_shape
            h = h.view(x.shape[0], Gt, Gh, Gw, c, pt, p, p).permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
            return h.view(x.shape[0], c, Gt * pt, Gh * p, Gw * p)
        if head_spec.head_type == "unpatchify_1d":
            h = self.head(self.final_norm(h))
            pa, ca = head_spec.audio_patch_size, head_spec.out_channels
            h = h.view(x.shape[0], audio_grid_len, ca, pa).permute(0, 2, 1, 3).contiguous()
            return h.view(x.shape[0], ca, audio_grid_len * pa)
        if head_spec.head_type == "lm_head":
            return self.head(self.final_norm(h))
        return self.head(h)

    def compute_loss(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        target: torch.Tensor | None = None,
        guide: torch.Tensor | None = None,
        audio: torch.Tensor | None = None,
        guide_diff_weight: float = 0.0,
    ) -> torch.Tensor:
        """Compute native training loss for the blueprint's configured objective (including Omni Audio+Video!)."""
        obj = self.blueprint.head.objective
        if obj == "next_token_ce":
            logits = self.forward(x[:, :-1])
            labels = x[:, 1:].long()
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        if obj == "reconstruction_l1_mse":
            pred = self.forward(x, cond=cond, guide=guide)
            tgt = target if target is not None else x
            return F.mse_loss(pred, tgt) + 0.1 * F.l1_loss(pred, tgt)

        B = x.shape[0]
        if obj == "flow_matching":
            # Logit-Normal timestep sampling (SD3 / FLUX / Z-Image standard) concentrates capacity on mid-noise structure
            t = torch.sigmoid(torch.randn(B, device=x.device, dtype=torch.float32)).to(x.dtype).clamp(1e-4, 1.0 - 1e-4)
        else:
            t = torch.rand(B, device=x.device, dtype=x.dtype).clamp(1e-4, 1.0 - 1e-4)
        noise = torch.randn_like(x)
        t_view = t.view(B, *([1] * (x.ndim - 1)))
        x_t = (1.0 - t_view) * x + t_view * noise

        if self.blueprint.modality == "omni_av_dit":
            if audio is None:
                audio = torch.randn(B, self.blueprint.stem.audio_channels, self.blueprint.stem.sample_audio_len, device=x.device, dtype=x.dtype)
            a_noise = torch.randn_like(audio)
            ta_view = t.view(B, 1, 1)
            a_t = (1.0 - ta_view) * audio + ta_view * a_noise
            pred_v, pred_a = self.forward(x_t, timesteps=t * 1000.0, cond=cond, guide=guide, audio=a_t)
            if obj == "flow_matching":
                return F.mse_loss(pred_v, noise - x) + F.mse_loss(pred_a, a_noise - audio)
            if obj == "v_prediction":
                return F.mse_loss(pred_v, (1.0 - t_view) * noise - t_view * x) + F.mse_loss(pred_a, (1.0 - ta_view) * a_noise - ta_view * audio)
            return F.mse_loss(pred_v, noise) + F.mse_loss(pred_a, a_noise)

        pred = self.forward(x_t, timesteps=t * 1000.0, cond=cond, guide=guide)
        if obj == "flow_matching":
            tgt_v = noise - x
        elif obj == "v_prediction":
            tgt_v = (1.0 - t_view) * noise - t_view * x
        else:
            tgt_v = noise

        if guide_diff_weight > 0.0 and guide is not None and guide.shape == x.shape:
            # Focus training gradients on pixels that actually change between guide (Ref #1) and target
            # (e.g. swapped head/body from Ref #2), breaking the "copy Ref #1 verbatim" shortcut!
            diff = (x.float() - guide.float()).abs().mean(dim=1, keepdim=True)
            d_max = diff.amax(dim=tuple(range(2, diff.ndim)), keepdim=True).clamp(min=1e-4)
            w = 1.0 + float(guide_diff_weight) * (diff / d_max).pow(1.25)
            return (w * (pred.float() - tgt_v.float()).pow(2)).mean()
        return F.mse_loss(pred, tgt_v)

    @torch.no_grad()
    def sample_euler(
        self,
        batch_size: int = 1,
        steps: int = 12,
        cond: torch.Tensor | None = None,
        guide: torch.Tensor | None = None,
        seed: int = 42,
        cfg_scale: float = 1.0,
        height: int | None = None,
        width: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run real pure-PyTorch Euler ODE sampling (with optional CFG & dynamic aspect ratio) or LLM decoding."""
        self.eval()
        p0 = next(self.parameters())
        dev, dt = p0.device, p0.dtype
        gen = torch.Generator(device=dev).manual_seed(seed)
        stem = self.blueprint.stem
        out_h = int(height) if height else (int(guide.shape[-2]) if guide is not None and guide.ndim >= 4 else stem.sample_height)
        out_w = int(width) if width else (int(guide.shape[-1]) if guide is not None and guide.ndim >= 4 else stem.sample_width)

        if self.blueprint.modality == "llm":
            tokens = torch.randint(1, max(2, stem.vocab_size), (batch_size, 8), generator=gen, device=dev, dtype=torch.long)
            for _ in range(min(steps, 32)):
                logits = self.forward(tokens)[:, -1, :]
                nxt = torch.argmax(logits, dim=-1, keepdim=True)
                tokens = torch.cat([tokens, nxt], dim=1)
            return {"tokens": tokens}

        if self.blueprint.modality == "vae":
            x = torch.randn((batch_size, stem.in_channels, out_h, out_w), generator=gen, device=dev, dtype=dt)
            return {"image": self.forward(x, cond=cond, guide=guide)}

        if self.blueprint.modality == "audio_dit":
            x = torch.randn((batch_size, stem.in_channels, stem.sample_audio_len), generator=gen, device=dev, dtype=dt)
        elif self.blueprint.modality in ("video_dit", "omni_av_dit"):
            x = torch.randn((batch_size, stem.in_channels, max(1, stem.sample_frames), out_h, out_w), generator=gen, device=dev, dtype=dt)
        else:
            x = torch.randn((batch_size, stem.in_channels, out_h, out_w), generator=gen, device=dev, dtype=dt)

        a = None
        if self.blueprint.modality == "omni_av_dit":
            a = torch.randn((batch_size, stem.audio_channels, stem.sample_audio_len), generator=gen, device=dev, dtype=dt)

        if cond is None and stem.cond_dim > 0:
            cond = torch.randn((batch_size, 8, stem.cond_dim), generator=gen, device=dev, dtype=dt)

        use_cfg = float(cfg_scale) > 1.01 and (cond is not None or guide is not None)
        zero_cond = torch.zeros_like(cond) if (use_cfg and cond is not None) else None
        zero_guide = torch.zeros_like(guide) if (use_cfg and guide is not None) else None

        ts = torch.linspace(1.0, 0.0, max(2, steps + 1), device=dev, dtype=torch.float32)
        obj = self.blueprint.head.objective
        for i in range(len(ts) - 1):
            t_cur = ts[i]
            dt_step = ts[i + 1] - t_cur  # negative (1 -> 0)
            t_vec = torch.full((batch_size,), float(t_cur.item()) * 1000.0, device=dev, dtype=torch.float32)
            if self.blueprint.modality == "omni_av_dit":
                pv, pa = self.forward(x, timesteps=t_vec, cond=cond, guide=guide, audio=a)
                if use_cfg:
                    pv_u, pa_u = self.forward(x, timesteps=t_vec, cond=zero_cond, guide=zero_guide, audio=a)
                    pv = pv_u + cfg_scale * (pv - pv_u)
                    pa = pa_u + cfg_scale * (pa - pa_u)
                x = x + pv * dt_step.to(dt)
                a = a + pa * dt_step.to(dt)
            else:
                pred = self.forward(x, timesteps=t_vec, cond=cond, guide=guide)
                if use_cfg:
                    pred_u = self.forward(x, timesteps=t_vec, cond=zero_cond, guide=zero_guide)
                    pred = pred_u + cfg_scale * (pred - pred_u)
                if obj == "epsilon":
                    x = x + (pred - x) * dt_step.to(dt)
                else:
                    x = x + pred * dt_step.to(dt)

        if self.blueprint.modality == "omni_av_dit":
            return {"video": x, "audio": a}
        if self.blueprint.modality == "video_dit":
            return {"video": x}
        if self.blueprint.modality == "audio_dit":
            return {"audio": x}
        return {"image": x}

    def warm_start_from_safetensors(self, path: str | Path) -> dict[str, int]:
        """Copy any name+shape-matching tensors from an existing .safetensors checkpoint."""
        from safetensors import safe_open

        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Warm-start checkpoint not found: {p}")
        own = self.state_dict()
        loaded = 0
        skipped = 0
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k in own:
                    t = sf.get_tensor(k)
                    if tuple(t.shape) == tuple(own[k].shape):
                        own[k].copy_(t.to(dtype=own[k].dtype))
                        loaded += 1
                    else:
                        skipped += 1
        return {"loaded_tensors": loaded, "skipped_shape_mismatch": skipped, "total_model_tensors": len(own)}

    def distribute_block_parallel(self, devices: list[torch.device]) -> dict[str, int]:
        """Distribute transformer blocks evenly across multiple GPUs (cuda:0 .. cuda:N-1) with full autograd."""
        if len(devices) <= 1:
            return {str(devices[0]): sum(len(s) for s in self.stacks)} if devices else {}
        primary = devices[0]
        self.stem.to(primary)
        if self.audio_stem is not None:
            self.audio_stem.to(primary)
        if self.time_embed is not None:
            self.time_embed.to(primary)
        if self.cond_proj is not None:
            self.cond_proj.to(primary)

        flat_blocks = [blk for st in self.stacks for blk in st]
        total = max(1, len(flat_blocks))
        counts = {str(d): 0 for d in devices}
        for idx, blk in enumerate(flat_blocks):
            dev = devices[min(len(devices) - 1, (idx * len(devices)) // total)]
            blk.to(dev)
            counts[str(dev)] += 1
        for bridge in self.stack_bridges:
            bridge.to(primary)
        self.final_norm.to(primary)
        self.head.to(primary)
        if self.audio_final_norm is not None:
            self.audio_final_norm.to(primary)
        if self.audio_head is not None:
            self.audio_head.to(primary)
        return counts

    def exact_param_counts(self) -> dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": int(total),
            "total_params_m": round(total / 1e6, 2),
            "trainable_params": int(trainable),
            "trainable_params_m": round(trainable / 1e6, 2),
        }
