"""Z-Image 6B single-stream diffusion transformer (NextDiT / S3-DiT) in pure PyTorch.

Tensor names match ``Tongyi-MAI/Z-Image-Turbo`` / ``Tongyi-MAI/Z-Image`` safetensors directly,
and ``convert_comfy_state_dict`` maps ComfyUI single-file checkpoints (fused ``attention.qkv``)
into the same layout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from latentflow.models.common.layers import RMSNorm


@dataclass(frozen=True)
class ZImageConfig:
    dim: int = 3840
    ffn_dim: int = 10240
    n_heads: int = 30
    n_layers: int = 30
    n_refiner_layers: int = 2
    in_channels: int = 16
    patch_size: int = 2
    cap_feat_dim: int = 2560
    adaln_dim: int = 256
    t_scale: float = 1000.0
    rope_theta: float = 256.0
    axes_dims: tuple[int, int, int] = (32, 48, 48)
    norm_eps: float = 1e-5


def _timestep_embedding(t: Tensor, dim: int = 256, max_period: float = 10000.0) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _axis_rope(pos: Tensor, dim: int, theta: float) -> tuple[Tensor, Tensor]:
    """Complex-pair cos/sin for 1D positions ``pos`` of shape ``[seq]`` -> ``[seq, dim//2]``."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim))
    angles = pos.float()[:, None] * freqs[None]
    return torch.cos(angles), torch.sin(angles)


def build_3d_rope(
    axes_dims: tuple[int, int, int],
    theta: float,
    text_len: int,
    rows: int,
    cols: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """3D RoPE frequencies for Z-Image: (axis0=seq/time, axis1=height, axis2=width).

    Text tokens occupy ``axis0 = 1..text_len`` with ``axis1 = axis2 = 0``.
    Image tokens occupy ``axis0 = text_len + 1`` with ``axis1 = 0..rows-1, axis2 = 0..cols-1``.
    Returns ``(cos_cap, sin_cap, cos_img, sin_img)`` each of shape ``[1, seq, 1, head_dim//2]``.
    """
    d0, d1, d2 = axes_dims
    cap_t = torch.arange(1, text_len + 1, device=device)
    cap_z = torch.zeros(text_len, device=device)
    c0, s0 = _axis_rope(cap_t, d0, theta)
    c1, s1 = _axis_rope(cap_z, d1, theta)
    c2, s2 = _axis_rope(cap_z, d2, theta)
    cos_cap = torch.cat([c0, c1, c2], dim=-1)[None, :, None, :]
    sin_cap = torch.cat([s0, s1, s2], dim=-1)[None, :, None, :]

    gh, gw = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
    img_h, img_w = gh.reshape(-1), gw.reshape(-1)
    img_t = torch.full_like(img_h, text_len + 1)
    ic0, is0 = _axis_rope(img_t, d0, theta)
    ic1, is1 = _axis_rope(img_h, d1, theta)
    ic2, is2 = _axis_rope(img_w, d2, theta)
    cos_img = torch.cat([ic0, ic1, ic2], dim=-1)[None, :, None, :]
    sin_img = torch.cat([is0, is1, is2], dim=-1)[None, :, None, :]
    return cos_cap, sin_cap, cos_img, sin_img


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply paired (interleaved real/imag) rotary embedding to ``x`` of shape ``[B, S, H, D]``."""
    x_f = x.float().reshape(*x.shape[:-1], -1, 2)
    xr, xi = x_f.unbind(-1)
    out = torch.stack([xr * cos - xi * sin, xr * sin + xi * cos], dim=-1).flatten(-2)
    return out.to(x.dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, out_dim: int = 256, mid_dim: int = 1024, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, mid_dim, bias=True),
            nn.SiLU(),
            nn.Linear(mid_dim, out_dim, bias=True),
        )

    def forward(self, t: Tensor) -> Tensor:
        emb = _timestep_embedding(t, self.freq_dim).to(self.mlp[0].weight.dtype)
        return self.mlp(emb)


class ZImageAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
        self.norm_q = RMSNorm(self.head_dim, eps)
        self.norm_k = RMSNorm(self.head_dim, eps)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        b, s, _ = x.shape
        q = self.norm_q(self.to_q(x).view(b, s, self.n_heads, self.head_dim))
        k = self.norm_k(self.to_k(x).view(b, s, self.n_heads, self.head_dim))
        v = self.to_v(x).view(b, s, self.n_heads, self.head_dim)
        q = _apply_rope(q, cos, sin).transpose(1, 2)
        k = _apply_rope(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, -1)
        return self.to_out[0](out)


class ZImageFeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ZImageBlock(nn.Module):
    def __init__(self, c: ZImageConfig, modulation: bool = True) -> None:
        super().__init__()
        self.modulation = modulation
        self.attention = ZImageAttention(c.dim, c.n_heads, c.norm_eps)
        self.feed_forward = ZImageFeedForward(c.dim, c.ffn_dim)
        self.attention_norm1 = RMSNorm(c.dim, c.norm_eps)
        self.attention_norm2 = RMSNorm(c.dim, c.norm_eps)
        self.ffn_norm1 = RMSNorm(c.dim, c.norm_eps)
        self.ffn_norm2 = RMSNorm(c.dim, c.norm_eps)
        if modulation:
            self.adaLN_modulation = nn.ModuleList([nn.Linear(c.adaln_dim, 4 * c.dim, bias=True)])

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, adaln_input: Tensor | None = None) -> Tensor:
        if self.modulation and adaln_input is not None:
            scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation[0](adaln_input).unsqueeze(1).chunk(4, dim=-1)
            gate_msa = gate_msa.tanh()
            gate_mlp = gate_mlp.tanh()
            attn_in = self.attention_norm1(x) * (1.0 + scale_msa)
            x = x + gate_msa * self.attention_norm2(self.attention(attn_in, cos, sin))
            ffn_in = self.ffn_norm1(x) * (1.0 + scale_mlp)
            x = x + gate_mlp * self.ffn_norm2(self.feed_forward(ffn_in))
            return x
        x = x + self.attention_norm2(self.attention(self.attention_norm1(x), cos, sin))
        return x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))


class FinalLayer(nn.Module):
    def __init__(self, dim: int, out_dim: int, adaln_dim: int = 256) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(adaln_dim, dim, bias=True))
        self.linear = nn.Linear(dim, out_dim, bias=True)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        scale = 1.0 + self.adaLN_modulation(c).unsqueeze(1)
        return self.linear(self.norm_final(x) * scale)


class ZImageTransformer(nn.Module):
    """Pure PyTorch Z-Image 6B DiT matching ``Tongyi-MAI/Z-Image-Turbo`` weights."""

    def __init__(self, c: ZImageConfig = ZImageConfig()) -> None:
        super().__init__()
        self.config = c
        self.gradient_checkpointing = False
        self.block_runner: Callable[[int, nn.Module, Callable[[], Tensor]], Tensor] | None = None

        patch_dim = c.in_channels * c.patch_size * c.patch_size
        self.t_embedder = TimestepEmbedder(c.adaln_dim, 1024, 256)
        self.cap_embedder = nn.Sequential(
            RMSNorm(c.cap_feat_dim, c.norm_eps),
            nn.Linear(c.cap_feat_dim, c.dim, bias=True),
        )
        self.all_x_embedder = nn.ModuleDict({"2-1": nn.Linear(patch_dim, c.dim, bias=True)})
        self.all_final_layer = nn.ModuleDict({"2-1": FinalLayer(c.dim, patch_dim, c.adaln_dim)})
        self.x_pad_token = nn.Parameter(torch.zeros(1, c.dim))
        self.cap_pad_token = nn.Parameter(torch.zeros(1, c.dim))

        self.noise_refiner = nn.ModuleList(ZImageBlock(c, modulation=True) for _ in range(c.n_refiner_layers))
        self.context_refiner = nn.ModuleList(ZImageBlock(c, modulation=False) for _ in range(c.n_refiner_layers))
        self.layers = nn.ModuleList(ZImageBlock(c, modulation=True) for _ in range(c.n_layers))

    def _run_block(self, idx: int, block: nn.Module, x: Tensor, cos: Tensor, sin: Tensor, t_emb: Tensor | None) -> Tensor:
        def call() -> Tensor:
            if self.gradient_checkpointing and self.training:
                return checkpoint(block, x, cos, sin, t_emb, use_reentrant=False)
            return block(x, cos, sin, t_emb)

        return self.block_runner(idx, block, call) if self.block_runner else call()

    def forward(self, latents: Tensor, timestep_01: Tensor, cap_feats: Tensor) -> Tensor:
        """Predict Z-Image output for ``latents`` ``[B, 16, H, W]``, ``timestep_01`` ``[B]`` in ``[0, 1]``
        (``1 - sigma``), and ``cap_feats`` ``[B, L, 2560]``. Returns ``[B, 16, H, W]`` (un-negated)."""
        c = self.config
        b, ch, h, w = latents.shape
        p = c.patch_size
        rows, cols = h // p, w // p

        # Patchify [B, C, H, W] -> [B, rows*cols, C*p*p]
        x = latents.view(b, ch, rows, p, cols, p).permute(0, 2, 4, 3, 5, 1).reshape(b, rows * cols, ch * p * p)
        x = self.all_x_embedder["2-1"](x)
        cap = self.cap_embedder(cap_feats)
        t_emb = self.t_embedder(timestep_01 * c.t_scale)

        cos_cap, sin_cap, cos_img, sin_img = build_3d_rope(c.axes_dims, c.rope_theta, cap.shape[1], rows, cols, x.device)
        for blk in self.noise_refiner:
            x = checkpoint(blk, x, cos_img, sin_img, t_emb, use_reentrant=False) if (self.gradient_checkpointing and self.training) else blk(x, cos_img, sin_img, t_emb)
        for blk in self.context_refiner:
            cap = checkpoint(blk, cap, cos_cap, sin_cap, None, use_reentrant=False) if (self.gradient_checkpointing and self.training) else blk(cap, cos_cap, sin_cap, None)

        n_img = x.shape[1]
        h_joint = torch.cat([x, cap], dim=1)
        cos_all = torch.cat([cos_img, cos_cap], dim=1)
        sin_all = torch.cat([sin_img, sin_cap], dim=1)
        for idx, layer in enumerate(self.layers):
            h_joint = self._run_block(idx, layer, h_joint, cos_all, sin_all, t_emb)

        out = self.all_final_layer["2-1"](h_joint[:, :n_img], t_emb)
        return out.view(b, rows, cols, p, p, ch).permute(0, 5, 1, 3, 2, 4).reshape(b, ch, h, w)


def convert_comfy_tensor(key: str, value: Tensor):
    """Stream ComfyUI fused attention and patch projections into native Z-Image."""
    if key.endswith(".attention.qkv.weight"):
        if value.shape[0] % 3:
            raise ValueError(f"{key} must have three equally sized projections")
        stem = key.removesuffix("qkv.weight")
        return [f"{stem}to_{part}.weight" for part in "qkv"], list(value.chunk(3, dim=0))
    key = key.replace(".attention.out.", ".attention.to_out.0.")
    key = key.replace(".attention.q_norm.", ".attention.norm_q.")
    key = key.replace(".attention.k_norm.", ".attention.norm_k.")
    for part in ("x_embedder", "final_layer"):
        if key.startswith(part + "."):
            key = f"all_{part}.2-1." + key[len(part) + 1:]
    return key, value


def convert_comfy_state_dict(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Dictionary interface for callers that already materialized the checkpoint."""
    out = {}
    for key, tensor in state_dict.items():
        name, value = convert_comfy_tensor(key, tensor)
        if isinstance(name, list):
            out.update(zip(name, value))
        else:
            out[name] = value
    return out
