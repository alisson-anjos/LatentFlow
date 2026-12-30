"""Pure-PyTorch MAGI-2 MoE audio-video transformer with W4A8 layer streaming for LoRA training.

Designed so LatentFlow's existing ``inject_lora`` / ``LoRA`` / ``DoRA`` / ``LyCORIS`` / ``block_filter`` /
``save_lora`` wrap every attention, dense MLP, and MoE shared/modality/split/merge projection cleanly,
while frozen W4A8 ConvRot weights stream layer-by-layer from disk/RAM/VRAM and trainable LoRA adapters
remain permanently resident on the training device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from latentflow.models.common.adapters import AdapterLinear
from latentflow.models.common.convrot import rotate_groups
from latentflow.models.common.entropack import (
    EntroPackLinear,
    EntroPackSlabReader,
    FrozenEntroPackMoEExpertFn,
)
from latentflow.models.common.w4a8 import (
    BITS_BY_FORMAT,
    PreadSafetensors,
    W4A8ConvRotLinear,
    dequantize_w4a8_rotated,
)

# Modality order matching SandAI-org/MAGI-2: 0=video, 1=audio, 2=text
MOD_VIDEO, MOD_AUDIO, MOD_TEXT = 0, 1, 2
NUM_MODALITY = 3


@dataclass
class Magi2Config:
    """Architecture config for MAGI-2 (defaults match official 482B ``configs/magi2.json``)."""

    hidden_size: int = 8192
    num_layers: int = 40
    num_heads_q: int = 64
    num_heads_kv: int = 8
    head_dim: int = 128
    dense_intermediate_size: int = 32768
    dense_first_layers: int = 2
    dense_last_layers: int = 2
    num_moe_heads: int = 16
    num_experts: int = 256
    top_k: int = 8
    expert_intermediate_size: int = 512
    shared_intermediate_size: int = 2048
    modality_intermediate_size: int = 2048
    route_scale: float = 1.0
    video_channels: int = 48
    audio_channels: int = 64
    text_dim: int = 5120
    video_patch_size: tuple[int, int, int] = (1, 2, 2)
    video_shift: float = 5.0
    audio_shift: float = 3.0


def swiglu7(x: Tensor) -> Tensor:
    """Clamped SwiGLU in FP32 matching SandAI-org/MAGI-2."""
    gate, linear = x.chunk(2, dim=-1)
    gate = gate.float().clamp(max=7.0)
    linear = linear.float().clamp(-7.0, 7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (linear + 1.0)).to(x.dtype)


def _rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


class ModalityRMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_modality = num_modality
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_modality, dim, dtype=torch.float32))

    def forward(self, x: Tensor, sizes: list[int] | None = None) -> Tensor:
        if self.num_modality == 1 or sizes is None:
            return _rms_norm(x, self.weight[0], self.eps)
        outs = []
        for i, chunk in enumerate(x.split(sizes, dim=0)):
            if chunk.shape[0]:
                outs.append(_rms_norm(chunk, self.weight[i], self.eps))
        return torch.cat(outs, dim=0)


class ModalityGroupedLinear(nn.Module):
    """Stores per-modality ``nn.Linear`` (or ``W4A8ConvRotLinear``) slices so LoRA wraps each natively."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        if num_modality == 1:
            self.proj = nn.Linear(in_features, out_features, bias=bias)
        else:
            for i in range(num_modality):
                setattr(self, f"proj_{i}", nn.Linear(in_features, out_features, bias=bias))

    def _slice_module(self, i: int) -> nn.Module:
        return self.proj if self.num_modality == 1 else getattr(self, f"proj_{i}")

    def forward(self, x: Tensor, sizes: list[int] | None = None) -> Tensor:
        if self.num_modality == 1 or sizes is None:
            return self.proj(x)
        outs = []
        for i, chunk in enumerate(x.split(sizes, dim=0)):
            if chunk.shape[0]:
                outs.append(self._slice_module(i)(chunk))
        return torch.cat(outs, dim=0)


def attention_with_sinks(q: Tensor, k: Tensor, v: Tensor, sinks: Tensor) -> Tensor:
    """Grouped-query attention with learned attention sinks ``[H]`` (exact Flash/SDPA)."""
    S, H, D = q.shape
    G = k.shape[1]
    rep = H // G
    qh = q.permute(1, 0, 2).unsqueeze(0).contiguous()
    kh = k.repeat_interleave(rep, dim=1).permute(1, 0, 2).unsqueeze(0).contiguous()
    vh = v.repeat_interleave(rep, dim=1).permute(1, 0, 2).unsqueeze(0).contiguous()
    scale = D**-0.5

    if q.is_cuda and not q.requires_grad and not k.requires_grad and not v.requires_grad:
        try:
            out_fa, lse_fa, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                qh, kh, vh, 0.0, False, False, scale=scale
            )
            w = torch.sigmoid(lse_fa[0].float() - sinks.float()[:, None])
            return (out_fa[0].float() * w[..., None]).permute(1, 0, 2).to(q.dtype)
        except Exception:
            pass

    # Differentiable exact attention with sink logit for training / CPU fallback
    kt = kh[0].transpose(-1, -2)
    scores = torch.bmm(qh[0].float(), kt.float()) * scale
    sink_col = sinks.float().view(H, 1, 1)
    max_l = torch.maximum(scores.amax(dim=-1, keepdim=True), sink_col)
    exp_s = torch.exp(scores - max_l)
    denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink_col - max_l)
    probs = exp_s / denom
    ctx = torch.bmm(probs.to(vh.dtype), vh[0])
    return ctx.permute(1, 0, 2).to(q.dtype)


class Magi2Attention(nn.Module):
    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        h = cfg.hidden_size
        self.num_heads_q = cfg.num_heads_q
        self.num_heads_kv = cfg.num_heads_kv
        self.head_dim = cfg.head_dim
        self.q_size = cfg.num_heads_q * cfg.head_dim
        self.kv_size = cfg.num_heads_kv * cfg.head_dim
        self.pre_norm = ModalityRMSNorm(h, NUM_MODALITY)
        self.linear_qkv = ModalityGroupedLinear(h, self.q_size + 2 * self.kv_size, NUM_MODALITY)
        self.linear_g = nn.Linear(h, cfg.num_heads_q, bias=False)
        self.q_norm = ModalityRMSNorm(cfg.head_dim, NUM_MODALITY)
        self.k_norm = ModalityRMSNorm(cfg.head_dim, NUM_MODALITY)
        self.sinks = nn.Parameter(torch.zeros(cfg.num_heads_q, dtype=torch.float32))
        self.linear_proj = ModalityGroupedLinear(self.q_size, h, NUM_MODALITY)

    def forward(self, x: Tensor, sizes: list[int]) -> Tensor:
        xn = self.pre_norm(x, sizes)
        gate = torch.sigmoid(self.linear_g(xn)).unsqueeze(-1)
        qkv = self.linear_qkv(xn, sizes)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        S = x.shape[0]
        q = self.q_norm(q.reshape(S, self.num_heads_q, self.head_dim), sizes)
        k = self.k_norm(k.reshape(S, self.num_heads_kv, self.head_dim), sizes)
        v = v.reshape(S, self.num_heads_kv, self.head_dim)
        attended = attention_with_sinks(q, k, v, self.sinks)
        gated = (attended * gate.to(attended.dtype)).reshape(S, self.q_size)
        return self.linear_proj(gated, sizes)


class Magi2DenseMLP(nn.Module):
    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        h = cfg.hidden_size
        self.pre_norm = ModalityRMSNorm(h, NUM_MODALITY)
        self.gate_up_proj = ModalityGroupedLinear(h, 2 * cfg.dense_intermediate_size, NUM_MODALITY)
        self.down_proj = ModalityGroupedLinear(cfg.dense_intermediate_size, h, NUM_MODALITY)

    def forward(self, x: Tensor, sizes: list[int]) -> Tensor:
        xn = self.pre_norm(x, sizes)
        return self.down_proj(swiglu7(self.gate_up_proj(xn, sizes)), sizes)


class _FrozenMoEExpertFn(torch.autograd.Function):
    """Differentiable wrt ``rows`` without storing unpacked BF16 expert weights in autograd ctx."""

    @staticmethod
    def forward(
        ctx, rows: Tensor,
        gu_q: Tensor, gu_sr: Tensor, gu_sc: Tensor, gu_cb: Tensor | None,
        dn_q: Tensor, dn_sr: Tensor, dn_sc: Tensor, dn_cb: Tensor | None,
        group_size: int, convrot_groupsize: int, bits: int,
    ) -> Tensor:
        w_gu = dequantize_w4a8_rotated(gu_q, gu_sr, gu_sc, gu_cb, group_size=group_size, bits=bits, out_dtype=rows.dtype)
        w_dn = dequantize_w4a8_rotated(dn_q, dn_sr, dn_sc, dn_cb, group_size=group_size, bits=bits, out_dtype=rows.dtype)
        xr = rotate_groups(rows.float(), convrot_groupsize).to(rows.dtype) if convrot_groupsize else rows
        gu_out = F.linear(xr, w_gu)
        h = swiglu7(gu_out)
        hr = rotate_groups(h.float(), convrot_groupsize).to(h.dtype) if convrot_groupsize else h
        out = F.linear(hr, w_dn)
        ctx.save_for_backward(
            rows, gu_q, gu_sr, gu_sc, gu_cb if gu_cb is not None else torch.empty(0, device=rows.device),
            dn_q, dn_sr, dn_sc, dn_cb if dn_cb is not None else torch.empty(0, device=rows.device),
        )
        ctx.has_gu_cb = gu_cb is not None
        ctx.has_dn_cb = dn_cb is not None
        ctx.group_size = group_size
        ctx.convrot_groupsize = convrot_groupsize
        ctx.bits = bits
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        rows, gu_q, gu_sr, gu_sc, gu_cb_s, dn_q, dn_sr, dn_sc, dn_cb_s = ctx.saved_tensors
        gu_cb = gu_cb_s if ctx.has_gu_cb else None
        dn_cb = dn_cb_s if ctx.has_dn_cb else None
        gs, rot, bits = ctx.group_size, ctx.convrot_groupsize, ctx.bits
        w_gu = dequantize_w4a8_rotated(gu_q, gu_sr, gu_sc, gu_cb, group_size=gs, bits=bits, out_dtype=grad_out.dtype)
        w_dn = dequantize_w4a8_rotated(dn_q, dn_sr, dn_sc, dn_cb, group_size=gs, bits=bits, out_dtype=grad_out.dtype)
        with torch.enable_grad():
            r_req = rows.detach().requires_grad_(True)
            xr = rotate_groups(r_req.float(), rot).to(r_req.dtype) if rot else r_req
            h = swiglu7(F.linear(xr, w_gu))
            hr = rotate_groups(h.float(), rot).to(h.dtype) if rot else h
            out = F.linear(hr, w_dn)
            (grad_rows,) = torch.autograd.grad(out, r_req, grad_out)
        return (grad_rows,) + (None,) * 11


class MultiHeadMoE(nn.Module):
    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        self.num_heads = cfg.num_moe_heads
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.route_scale = cfg.route_scale
        self.d_head = cfg.hidden_size // cfg.num_moe_heads
        self.d_expert = cfg.expert_intermediate_size

        total_e = self.num_heads * self.num_experts
        self.router_weight = nn.Parameter(torch.zeros(total_e, self.d_head, dtype=torch.float32), requires_grad=False)
        self.register_buffer("expert_bias", torch.zeros(total_e, dtype=torch.float32))
        # Optional packed W4A8 expert banks (loaded per layer by streamer)
        self._packed_bank: dict[str, Any] | None = None
        # Optional EntroPack E8+tile-rANS slab bank (streamed per active 64E slab)
        self._ep_bank: dict[str, Any] | None = None
        # Optional dense BF16 expert banks (used by tiny unquantized unit tests)
        self.W_gate_up: nn.Parameter | None = None
        self.W_down: nn.Parameter | None = None

    def forward(self, x: Tensor) -> Tensor:
        S, _ = x.shape
        H, E, d = self.num_heads, self.num_experts, self.d_head
        xh = x.view(S, H, d)
        out = x.new_zeros(S, H, d, dtype=torch.float32)

        for h in range(H):
            head_x = xh[:, h]
            r_w = self.router_weight[h * E : (h + 1) * E].float()
            r_b = self.expert_bias[h * E : (h + 1) * E].float()
            scores = torch.sigmoid(F.linear(head_x.detach().float(), r_w))
            ids = (scores + r_b).topk(min(self.top_k, E), dim=-1).indices
            weights = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale

            flat = ids.flatten()
            order = torch.argsort(flat, stable=True)
            tokens = order // ids.shape[1]
            wts = weights.flatten()[order].to(x.dtype)
            counts = torch.bincount(flat, minlength=E).tolist()
            head_out = x.new_zeros(S, d, dtype=torch.float32)

            offset = 0
            ep_cur_slab = -1
            ep_w_gu_s: Tensor | None = None
            ep_w_dn_s: Tensor | None = None
            for e, n in enumerate(counts):
                if n == 0:
                    continue
                toks = tokens[offset : offset + n]
                rows = head_x.index_select(0, toks)
                ge = h * E + e
                if self._packed_bank is not None:
                    b = self._packed_bank
                    y = _FrozenMoEExpertFn.apply(
                        rows,
                        b["gu_q"][ge], b["gu_sr"][ge], b["gu_sc"][ge], b["gu_cb"],
                        b["dn_q"][ge], b["dn_sr"][ge], b["dn_sc"][ge], b["dn_cb"],
                        b["group_size"], b["convrot_groupsize"], b["bits"],
                    )
                elif self._ep_bank is not None:
                    eb = self._ep_bank
                    ep_r: EntroPackSlabReader = eb["reader"]
                    cs = int(eb["chunk_experts"])
                    slab_idx = ge // cs
                    local_e = ge % cs
                    gk = f"{eb['gu_prefix']}.ep_slab_{slab_idx:03d}"
                    dk = f"{eb['dn_prefix']}.ep_slab_{slab_idx:03d}"
                    if slab_idx != ep_cur_slab:
                        ep_w_gu_s = ep_r.load_slab_tensor(gk, rows.device, is_non_moe=False).reshape(cs, 2 * self.d_expert, d)
                        ep_w_dn_s = ep_r.load_slab_tensor(dk, rows.device, is_non_moe=False).reshape(cs, d, self.d_expert)
                        ep_cur_slab = slab_idx
                    assert ep_w_gu_s is not None and ep_w_dn_s is not None
                    y = FrozenEntroPackMoEExpertFn.apply(
                        rows, ep_w_gu_s[local_e], ep_w_dn_s[local_e], swiglu7,
                        gk, dk, local_e, cs, self.d_expert, d, ep_r,
                    )
                elif self.W_gate_up is not None and self.W_down is not None:
                    gu = F.linear(rows, self.W_gate_up[ge])
                    y = F.linear(swiglu7(gu), self.W_down[ge])
                else:
                    y = rows
                head_out = head_out.index_add(0, toks, (y * wts[offset : offset + n, None]).float())
                offset += n
            out[:, h] = head_out
        return out.to(x.dtype).reshape(S, H * d)


class Magi2MoEMLP(nn.Module):
    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        h = cfg.hidden_size
        self.pre_norm = ModalityRMSNorm(h, NUM_MODALITY)
        self.split_linear = ModalityGroupedLinear(h, h, 1)
        self.merge_linear = ModalityGroupedLinear(h, h, 1)
        self.moe_mlp = MultiHeadMoE(cfg)
        self.shared_gate_up_proj = ModalityGroupedLinear(h, 2 * cfg.shared_intermediate_size, 1)
        self.shared_down_proj = ModalityGroupedLinear(cfg.shared_intermediate_size, h, 1)
        self.modality_gate_up_proj = ModalityGroupedLinear(h, 2 * cfg.modality_intermediate_size, NUM_MODALITY)
        self.modality_down_proj = ModalityGroupedLinear(cfg.modality_intermediate_size, h, NUM_MODALITY)

    def forward(self, x: Tensor, sizes: list[int]) -> Tensor:
        xn = self.pre_norm(x, sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(xn)))
        shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(xn)))
        specific = self.modality_down_proj(swiglu7(self.modality_gate_up_proj(xn, sizes)), sizes)
        return routed + shared + specific


class Magi2Layer(nn.Module):
    def __init__(self, cfg: Magi2Config, is_moe: bool) -> None:
        super().__init__()
        self.attn = Magi2Attention(cfg)
        self.mlp: nn.Module = Magi2MoEMLP(cfg) if is_moe else Magi2DenseMLP(cfg)
        self.post_attn_norm = ModalityRMSNorm(cfg.hidden_size, NUM_MODALITY)
        self.post_mlp_norm = ModalityRMSNorm(cfg.hidden_size, NUM_MODALITY)

    def forward(self, x: Tensor, sizes: list[int]) -> Tensor:
        x = x + self.post_attn_norm(self.attn(x, sizes), sizes)
        x = x + self.post_mlp_norm(self.mlp(x, sizes), sizes)
        return x


class Magi2Transformer(nn.Module):
    """Pure-PyTorch MAGI-2 transformer supporting W4A8 streaming + LoRA training."""

    def __init__(self, cfg: Magi2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False
        self._reader: PreadSafetensors | None = None
        self._ep_reader: EntroPackSlabReader | None = None
        self._ep_layer_logical: dict[int, list[str]] = {}
        self._stream_device: torch.device | None = None
        self._layer_keys: dict[int, list[str]] = {}
        self._layer_markers: dict[int, dict[str, dict]] = {}
        self._moe_ram_cache: dict[int, dict[str, Any]] = {}
        self._moe_ram_bytes = 0
        self._ram_cache_limit = 0

        pt, ph, pw = cfg.video_patch_size
        patch_dim = cfg.video_channels * pt * ph * pw
        self.video_in = nn.Linear(patch_dim, cfg.hidden_size)
        self.video_out = nn.Linear(cfg.hidden_size, patch_dim)
        self.audio_in = nn.Linear(cfg.audio_channels, cfg.hidden_size)
        self.audio_out = nn.Linear(cfg.hidden_size, cfg.audio_channels)
        self.text_in = nn.Linear(cfg.text_dim, cfg.hidden_size)
        self.time_embed = nn.Sequential(
            nn.Linear(2, cfg.hidden_size),
            nn.SiLU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
        )

        self.block = nn.Module()
        layers: list[nn.Module] = []
        for i in range(cfg.num_layers):
            is_moe = cfg.dense_first_layers <= i < (cfg.num_layers - cfg.dense_last_layers)
            layers.append(Magi2Layer(cfg, is_moe=is_moe))
        self.block.layers = nn.ModuleList(layers)

    def _convert_layer_to_w4a8(self, layer_idx: int) -> None:
        layer = self.block.layers[layer_idx]
        markers = self._layer_markers.get(layer_idx, {})
        for prefix, marker in markers.items():
            local = prefix.split(f"block.layers.{layer_idx}.", 1)[1]
            if local.endswith(("moe_mlp.W_gate_up", "moe_mlp.W_down")):
                continue
            fmt = marker.get("format", "")
            bits = BITS_BY_FORMAT.get(fmt)
            if bits is None:
                continue
            gs = int(marker.get("group_size", 16))
            rot = int(marker.get("convrot_groupsize", 256))
            mod = layer.get_submodule(local)
            if isinstance(mod, ModalityGroupedLinear):
                out_f = mod.out_features
                for m_i in range(mod.num_modality):
                    w4 = W4A8ConvRotLinear(mod.in_features, out_f, bias=False, group_size=gs, convrot_groupsize=rot, bits=bits)
                    attr = "proj" if mod.num_modality == 1 else f"proj_{m_i}"
                    setattr(mod, attr, w4)
            elif isinstance(mod, nn.Linear):
                parent_name, _, leaf = local.rpartition(".")
                parent = layer.get_submodule(parent_name) if parent_name else layer
                setattr(parent, leaf, W4A8ConvRotLinear(mod.in_features, mod.out_features, bias=mod.bias is not None, group_size=gs, convrot_groupsize=rot, bits=bits))

    def attach_w4a8_streamer(
        self,
        reader: PreadSafetensors,
        device: torch.device,
        ram_cache_gb: float = 0.0,
    ) -> None:
        """Bind a single-file or sharded W4A8 reader so frozen layers stream during forward & recompute."""
        self._reader = reader
        self._stream_device = device
        self._ram_cache_limit = int(max(0.0, ram_cache_gb) * (1024**3))
        self._layer_keys.clear()
        self._layer_markers.clear()

        for key in reader.keys():
            if key.startswith("block.layers."):
                li = int(key.split(".")[2])
                self._layer_keys.setdefault(li, []).append(key)
                if key.endswith(".comfy_quant"):
                    prefix = key.removesuffix(".comfy_quant")
                    self._layer_markers.setdefault(li, {})[prefix] = reader.read_quant_marker(prefix) or {}

        for li in range(len(self.block.layers)):
            self._convert_layer_to_w4a8(li)

    def attach_entropack_streamer(
        self,
        reader: EntroPackSlabReader,
        device: torch.device,
    ) -> None:
        """Bind a sharded or single-file EntroPack reader for low-VRAM LoRA/Distill training."""
        self._ep_reader = reader
        self._stream_device = device
        self._ep_layer_logical.clear()

        seen: set[str] = set()
        for raw_key in reader.keys():
            logical = raw_key.split(".ep_slab_", 1)[0]
            if logical in seen:
                continue
            seen.add(logical)
            if logical.startswith("block.layers."):
                li = int(logical.split(".")[2])
                self._ep_layer_logical.setdefault(li, []).append(logical)

        # Replace frozen linear projections that are stored as `.ep_slab_000` with EntroPackLinear
        for li, logicals in self._ep_layer_logical.items():
            layer = self.block.layers[li]
            for logical in logicals:
                if logical.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
                    continue
                if f"{logical}.ep_slab_000" not in reader:
                    continue
                if not logical.endswith(".weight"):
                    continue
                local = logical.split(f"block.layers.{li}.", 1)[1].removesuffix(".weight")
                # Map MAGI-2-ComfyUI attention naming -> LatentFlow naming
                if local.startswith("attention."):
                    local = "attn." + local.removeprefix("attention.")
                try:
                    mod = layer.get_submodule(local)
                except AttributeError:
                    continue
                if isinstance(mod, ModalityGroupedLinear):
                    for m_i in range(mod.num_modality):
                        attr = "proj" if mod.num_modality == 1 else f"proj_{m_i}"
                        setattr(mod, attr, EntroPackLinear(mod.in_features, mod.out_features, bias=False))
                elif isinstance(mod, nn.Linear):
                    parent_name, _, leaf = local.rpartition(".")
                    parent = layer.get_submodule(parent_name) if parent_name else layer
                    setattr(parent, leaf, EntroPackLinear(mod.in_features, mod.out_features, bias=mod.bias is not None))

    def _load_layer_entropack(self, layer_idx: int) -> None:
        if self._ep_reader is None or self._stream_device is None:
            return
        dev = self._stream_device
        reader = self._ep_reader
        layer = self.block.layers[layer_idx]
        for logical in self._ep_layer_logical.get(layer_idx, ()):
            if logical.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
                continue
            local = logical.split(f"block.layers.{layer_idx}.", 1)[1]
            if local.startswith("attention."):
                local = "attn." + local.removeprefix("attention.")
            if local == "mlp.moe_mlp.router.weight":
                local = "mlp.moe_mlp.router_weight"
            elif local == "mlp.moe_mlp.router.expert_bias":
                local = "mlp.moe_mlp.expert_bias"
            slab_key = f"{logical}.ep_slab_000"
            if slab_key in reader and local.endswith(".weight"):
                mod_name = local.removesuffix(".weight")
                try:
                    mod = layer.get_submodule(mod_name)
                except AttributeError:
                    continue
                if isinstance(mod, ModalityGroupedLinear):
                    out_f = mod.out_features
                    for m_i in range(mod.num_modality):
                        target = mod._slice_module(m_i)
                        if isinstance(target, AdapterLinear):
                            target = target.base
                        if isinstance(target, EntroPackLinear):
                            r0, r1 = (m_i * out_f, (m_i + 1) * out_f) if mod.num_modality > 1 else (None, None)
                            target.set_slab(reader, slab_key, r0, r1)
                elif isinstance(mod, (EntroPackLinear, AdapterLinear)):
                    target = mod.base if isinstance(mod, AdapterLinear) else mod
                    if isinstance(target, EntroPackLinear):
                        target.set_slab(reader, slab_key)
            elif logical in reader:
                parent_name, _, attr = local.rpartition(".")
                try:
                    parent = layer.get_submodule(parent_name) if parent_name else layer
                except AttributeError:
                    continue
                t = reader.read_raw_cpu(logical).to(dev, non_blocking=True)
                if attr in parent._buffers:
                    parent._buffers[attr] = t
                elif attr in parent._parameters:
                    parent._parameters[attr] = nn.Parameter(t, requires_grad=False)
        if hasattr(layer.mlp, "moe_mlp"):
            gu_p = f"block.layers.{layer_idx}.mlp.moe_mlp.W_gate_up"
            dn_p = f"block.layers.{layer_idx}.mlp.moe_mlp.W_down"
            if f"{gu_p}.ep_slab_000" in reader and f"{dn_p}.ep_slab_000" in reader:
                layer.mlp.moe_mlp._ep_bank = {
                    "reader": reader,
                    "gu_prefix": gu_p,
                    "dn_prefix": dn_p,
                    "chunk_experts": reader.chunk_experts,
                }

    def _load_layer_frozen(self, layer_idx: int) -> None:
        if self._ep_reader is not None:
            self._load_layer_entropack(layer_idx)
            return
        if self._reader is None or self._stream_device is None:
            return
        dev = self._stream_device
        reader = self._reader
        layer = self.block.layers[layer_idx]
        markers = self._layer_markers.get(layer_idx, {})
        consumed: set[str] = set()

        for prefix, marker in markers.items():
            for sfx in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook", "comfy_quant"):
                consumed.add(f"{prefix}.{sfx}")
            local = prefix.split(f"block.layers.{layer_idx}.", 1)[1]
            if local.endswith(("moe_mlp.W_gate_up", "moe_mlp.W_down")):
                continue
            mod = layer.get_submodule(local)
            q = reader.read_tensor(f"{prefix}.weight", dev)
            sr = reader.read_tensor(f"{prefix}.weight_s_rel", dev)
            sc = reader.read_tensor(f"{prefix}.weight_s_channel", dev)
            cb = reader.read_tensor(f"{prefix}.weight_codebook", dev).float() if f"{prefix}.weight_codebook" in reader else None

            if isinstance(mod, ModalityGroupedLinear):
                out_f = mod.out_features
                for m_i in range(mod.num_modality):
                    target = mod._slice_module(m_i)
                    if isinstance(target, AdapterLinear):
                        target = target.base
                    r0, r1 = m_i * out_f, (m_i + 1) * out_f
                    if isinstance(target, W4A8ConvRotLinear):
                        target.set_packed(q[r0:r1], sr[r0:r1], sc[r0:r1], cb)
            elif isinstance(mod, (W4A8ConvRotLinear, AdapterLinear)):
                target = mod.base if isinstance(mod, AdapterLinear) else mod
                if isinstance(target, W4A8ConvRotLinear):
                    target.set_packed(q, sr, sc, cb)

        for key in self._layer_keys.get(layer_idx, ()):
            if key in consumed:
                continue
            local = key.split(f"block.layers.{layer_idx}.", 1)[1]
            if local == "mlp.moe_mlp.router.weight":
                local = "mlp.moe_mlp.router_weight"
            elif local == "mlp.moe_mlp.router.expert_bias":
                local = "mlp.moe_mlp.expert_bias"
            parent_name, _, attr = local.rpartition(".")
            try:
                parent = layer.get_submodule(parent_name) if parent_name else layer
            except AttributeError:
                continue
            t = reader.read_tensor(key, dev)
            if attr in parent._buffers:
                parent._buffers[attr] = t
            elif attr in parent._parameters:
                parent._parameters[attr] = nn.Parameter(t, requires_grad=False)

        if hasattr(layer.mlp, "moe_mlp"):
            gu_p = f"block.layers.{layer_idx}.mlp.moe_mlp.W_gate_up"
            dn_p = f"block.layers.{layer_idx}.mlp.moe_mlp.W_down"
            if gu_p in markers and dn_p in markers:
                if layer_idx in self._moe_ram_cache:
                    cached = self._moe_ram_cache[layer_idx]
                    layer.mlp.moe_mlp._packed_bank = {
                        k: (v.to(dev) if isinstance(v, Tensor) else v) for k, v in cached.items()
                    }
                else:
                    gm = markers[gu_p]
                    bank = {
                        "gu_q": reader.read_tensor(f"{gu_p}.weight", "cpu"),
                        "gu_sr": reader.read_tensor(f"{gu_p}.weight_s_rel", "cpu"),
                        "gu_sc": reader.read_tensor(f"{gu_p}.weight_s_channel", "cpu"),
                        "gu_cb": reader.read_tensor(f"{gu_p}.weight_codebook", "cpu").float() if f"{gu_p}.weight_codebook" in reader else None,
                        "dn_q": reader.read_tensor(f"{dn_p}.weight", "cpu"),
                        "dn_sr": reader.read_tensor(f"{dn_p}.weight_s_rel", "cpu"),
                        "dn_sc": reader.read_tensor(f"{dn_p}.weight_s_channel", "cpu"),
                        "dn_cb": reader.read_tensor(f"{dn_p}.weight_codebook", "cpu").float() if f"{dn_p}.weight_codebook" in reader else None,
                        "group_size": int(gm.get("group_size", 16)),
                        "convrot_groupsize": int(gm.get("convrot_groupsize", 256)),
                        "bits": BITS_BY_FORMAT[gm["format"]],
                    }
                    b_bytes = sum(v.numel() * v.element_size() for v in bank.values() if isinstance(v, Tensor))
                    if self._ram_cache_limit > 0 and self._moe_ram_bytes + b_bytes <= self._ram_cache_limit:
                        self._moe_ram_cache[layer_idx] = bank
                        self._moe_ram_bytes += b_bytes
                    layer.mlp.moe_mlp._packed_bank = {
                        k: (v.to(dev) if isinstance(v, Tensor) else v) for k, v in bank.items()
                    }

    def _clear_layer_frozen(self, layer_idx: int) -> None:
        if self._reader is None and self._ep_reader is None:
            return
        layer = self.block.layers[layer_idx]
        if hasattr(layer.mlp, "moe_mlp"):
            layer.mlp.moe_mlp._packed_bank = None
            layer.mlp.moe_mlp._ep_bank = None
        for mod in layer.modules():
            if isinstance(mod, (W4A8ConvRotLinear, EntroPackLinear)):
                mod.clear_to_meta()

    def _run_layer(self, idx: int, x: Tensor, sizes: list[int]) -> Tensor:
        self._load_layer_frozen(idx)
        try:
            return self.block.layers[idx](x, sizes)
        finally:
            self._clear_layer_frozen(idx)

    def forward(
        self,
        video_noisy: Tensor,
        audio_noisy: Tensor,
        text_embeds: Tensor,
        video_sigma: Tensor,
        audio_sigma: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Forward pass returning ``(video_velocity, audio_velocity)`` matching noisy inputs."""
        b, c, t, h, w = video_noisy.shape
        if b != 1:
            raise ValueError(f"Magi2Transformer streaming training expects batch size 1, got {b}.")
        pt, ph, pw = self.cfg.video_patch_size
        tp, hp, wp = t // pt, h // ph, w // pw
        vid_tok = video_noisy.view(c, tp, pt, hp, ph, wp, pw).permute(1, 3, 5, 0, 2, 4, 6).reshape(tp * hp * wp, c * pt * ph * pw)
        aud_tok = audio_noisy[0]
        txt_tok = text_embeds[0]

        sig_pair = torch.stack([video_sigma.reshape(-1)[0].float(), audio_sigma.reshape(-1)[0].float()]).unsqueeze(0).to(self.video_in.weight.dtype)
        t_emb = self.time_embed(sig_pair)

        xv = self.video_in(vid_tok) + t_emb
        xa = self.audio_in(aud_tok) + t_emb
        xt = self.text_in(txt_tok)
        sizes = [xv.shape[0], xa.shape[0], xt.shape[0]]
        x = torch.cat([xv, xa, xt], dim=0)

        for idx in range(len(self.block.layers)):
            if self.gradient_checkpointing and x.requires_grad:
                x = checkpoint(self._run_layer, idx, x, sizes, use_reentrant=False)
            else:
                x = self._run_layer(idx, x, sizes)

        ov, oa, _ = x.split(sizes, dim=0)
        vid_out = self.video_out(ov).view(tp, hp, wp, c, pt, ph, pw).permute(3, 0, 4, 1, 5, 2, 6).reshape(1, c, t, h, w)
        aud_out = self.audio_out(oa).unsqueeze(0)
        return vid_out, aud_out

    def close_streamer(self) -> None:
        self._moe_ram_cache.clear()
        self._moe_ram_bytes = 0
        self._ep_layer_logical.clear()
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._ep_reader is not None:
            self._ep_reader.close()
            self._ep_reader = None
