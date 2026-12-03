from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from .convrot import ConvRotInt8Linear
from .guide_rope import add_source_phase

MODALITY_NUM = 3  # 0 = video/image, 1 = text, 2 = audio


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms).to(orig_dtype) * weight.to(orig_dtype)


def _apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, S, H, D=128), cos/sin: (B, S, 96) -> rotates first 96 dims with rotate-half."""
    rot_dim = cos.shape[-1]
    x_rot = x[..., :rot_dim].float()
    x_pass = x[..., rot_dim:]
    half = rot_dim // 2
    x_rot_half = torch.cat([-x_rot[..., half:], x_rot[..., :half]], dim=-1)
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    out_rot = (x_rot * c + x_rot_half * s).to(x.dtype)
    return torch.cat([out_rot, x_pass], dim=-1)


class MiniMaxH3Rope(nn.Module):
    def __init__(self, inv_freq_len: int = 16, theta: float = 10000.0) -> None:
        super().__init__()
        dim = 2 * inv_freq_len
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=True)

    def forward(
        self,
        position_ids: torch.Tensor,
        source_phase_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = position_ids.float()
        inv_freq = self.inv_freq.to(pos.device)
        freqs = pos.unsqueeze(-1) * inv_freq.view(1, 1, 1, -1)  # (B, S, 3, 16)
        freqs = freqs.flatten(2, 3)  # (B, S, 48)
        freqs = torch.cat([freqs, freqs], dim=-1)  # (B, S, 96)
        freqs = add_source_phase(freqs, source_phase_values)
        return freqs.cos(), freqs.sin()


class _TokenRefinerBlock(nn.Module):
    def __init__(self, hidden: int = 5376, heads: int = 56, head_dim: int = 128, ffn: int = 14336) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.norm1 = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16), requires_grad=False)
        self.norm2 = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16), requires_grad=False)
        self.q_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.bfloat16), requires_grad=False)
        self.k_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.bfloat16), requires_grad=False)
        self.qkv_proj = nn.Linear(hidden, 3 * heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.out_proj = nn.Linear(heads * head_dim, hidden, bias=False, dtype=torch.bfloat16)
        self.fc1 = nn.Linear(hidden, 2 * ffn, bias=False, dtype=torch.bfloat16)
        self.fc2 = nn.Linear(ffn, hidden, bias=False, dtype=torch.bfloat16)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _rms_norm(x, self.norm1)
        b, s, _ = h.shape
        qkv = self.qkv_proj(h).view(b, s, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _rms_norm(q, self.q_norm).transpose(1, 2)
        k = _rms_norm(k, self.k_norm).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, self.heads * self.head_dim)
        x = x + self.out_proj(attn)

        h2 = _rms_norm(x, self.norm2)
        g, u = self.fc1(h2).chunk(2, dim=-1)
        x = x + self.fc2(F.silu(g) * u)
        return x


class MiniMaxH3Block(nn.Module):
    def __init__(
        self,
        hidden: int = 5376,
        heads: int = 56,
        head_dim: int = 128,
        ffn: int = 14336,
        time_dim: int = 8,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = head_dim
        self.norm1 = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16), requires_grad=False)
        self.norm2 = nn.Parameter(torch.ones(hidden, dtype=torch.bfloat16), requires_grad=False)
        self.q_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.bfloat16), requires_grad=False)
        self.k_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.bfloat16), requires_grad=False)
        self.adaln_linear = nn.Linear(time_dim, MODALITY_NUM * 6 * hidden, bias=True, dtype=torch.bfloat16)
        for p in self.adaln_linear.parameters():
            p.requires_grad_(False)

        self.qkv_proj = ConvRotInt8Linear(hidden, 3 * heads * head_dim, rot_size=256)
        self.out_proj = ConvRotInt8Linear(heads * head_dim, hidden, rot_size=256)
        self.fc1 = ConvRotInt8Linear(hidden, 2 * ffn, rot_size=256)
        self.fc2 = ConvRotInt8Linear(ffn, hidden, rot_size=256)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        token_tags: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # t_emb: (B, S, 8), token_tags: (B, S) in {0, 1, 2}
        b, s, d = x.shape
        # Compute AdaLN parameters per-modality for each unique timestep efficiently
        # For image training all tokens of modality 0 share t, modality 1 share t=1.0 -> gather by tag
        mod_all = self.adaln_linear(t_emb.to(self.adaln_linear.weight.dtype))  # (B, S, 3 * 6 * D)
        mod_all = mod_all.view(b, s, MODALITY_NUM, 6, d)
        tag_idx = token_tags.clamp(0, MODALITY_NUM - 1).view(b, s, 1, 1, 1).expand(b, s, 1, 6, d)
        mod = torch.gather(mod_all, dim=2, index=tag_idx).squeeze(2)  # (B, S, 6, D)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unbind(dim=2)

        h = _rms_norm(x, self.norm1) * (1.0 + scale_msa) + shift_msa
        qkv = self.qkv_proj(h).view(b, s, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rotary_emb(_rms_norm(q, self.q_norm), cos, sin).transpose(1, 2)
        k = _apply_rotary_emb(_rms_norm(k, self.k_norm), cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, self.heads * self.head_dim)
        x = x + gate_msa * self.out_proj(attn)

        h2 = _rms_norm(x, self.norm2) * (1.0 + scale_mlp) + shift_mlp
        g, u = self.fc1(h2).chunk(2, dim=-1)
        x = x + gate_mlp * self.fc2(F.silu(g) * u)
        return x


class MiniMaxH3ImageTransformer(nn.Module):
    """Standalone Native LatentFlow MiniMax-H3-Image 33B DiT (50 Blocks, Int8-ConvRot + LoRA + Block Swap)."""

    def __init__(
        self,
        num_layers: int = 50,
        hidden_size: int = 5376,
        num_heads: int = 56,
        head_dim: int = 128,
        ffn_hidden: int = 14336,
        text_dim: int = 5120,
        patch_dim: int = 96,
        pdd_steps: int = 6,
        block_swap_layers: int = 20,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.patch_dim = patch_dim
        self.pdd_steps = pdd_steps
        self.block_swap_layers = max(0, min(block_swap_layers, num_layers))
        self.gradient_checkpointing = True

        self.register_buffer("adaln_t_table", torch.zeros((1025, 8), dtype=torch.float32))
        self.rope = MiniMaxH3Rope(inv_freq_len=16)

        self.condition_proj = nn.Linear(text_dim, hidden_size, bias=True, dtype=torch.bfloat16)
        self.video_patch_proj = nn.Linear(patch_dim, hidden_size, bias=True, dtype=torch.float32)

        self.token_refiner_blocks = nn.ModuleList(
            [_TokenRefinerBlock(hidden_size, num_heads, head_dim, ffn_hidden) for _ in range(2)]
        )
        self.token_refiner_final_norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16), requires_grad=False)

        self.blocks = nn.ModuleList(
            [MiniMaxH3Block(hidden_size, num_heads, head_dim, ffn_hidden, time_dim=8) for _ in range(num_layers)]
        )

        self.final_adaln = nn.Linear(8, 2 * hidden_size, bias=True, dtype=torch.bfloat16)
        self.final_norm = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16), requires_grad=False)
        self.final_video_out = nn.Linear(hidden_size, pdd_steps * patch_dim, bias=True, dtype=torch.float32)

        for p in self.parameters():
            p.requires_grad_(False)

    def _lookup_t_emb(self, row_t: torch.Tensor) -> torch.Tensor:
        """Linearly interpolates adaln_t_table (1025, 8) at t in [0, 1]."""
        table = self.adaln_t_table.to(row_t.device)
        max_idx = table.shape[0] - 1
        pos = row_t.clamp(0.0, 1.0).float() * max_idx
        lo = pos.floor().long().clamp(0, max_idx)
        hi = (lo + 1).clamp(0, max_idx)
        frac = (pos - lo.float()).unsqueeze(-1)
        return table[lo] * (1.0 - frac) + table[hi] * frac

    def inject_lora(self, rank: int = 16, alpha: float = 16.0, targets: list[str] | None = None) -> list[nn.Parameter]:
        wanted = set(targets or ["qkv_proj", "out_proj", "fc1", "fc2"])
        # Normalize common LoRA target aliases (to_q/to_k/to_v -> qkv_proj, to_out.0 -> out_proj)
        if any(t in wanted for t in ("to_q", "to_k", "to_v")):
            wanted.add("qkv_proj")
        if any(t in wanted for t in ("to_out.0", "to_out")):
            wanted.add("out_proj")

        trainable: list[nn.Parameter] = []
        for blk in self.blocks:
            for attr in ("qkv_proj", "out_proj", "fc1", "fc2"):
                if attr in wanted:
                    layer: ConvRotInt8Linear = getattr(blk, attr)
                    layer.attach_lora(rank=rank, alpha=alpha, dtype=torch.bfloat16)
                    assert layer.lora_down is not None and layer.lora_up is not None
                    trainable.extend([layer.lora_down.weight, layer.lora_up.weight])
        return trainable

    def setup_device_placement(self, device: torch.device) -> None:
        """Places active blocks on GPU and offloads last `block_swap_layers` blocks to pinned CPU RAM."""
        gpu_blocks = self.num_layers - self.block_swap_layers
        self.adaln_t_table = self.adaln_t_table.to(device)
        self.rope.to(device)
        self.condition_proj.to(device)
        self.video_patch_proj.to(device)
        self.token_refiner_blocks.to(device)
        self.token_refiner_final_norm.data = self.token_refiner_final_norm.data.to(device)
        self.final_adaln.to(device)
        self.final_norm.data = self.final_norm.data.to(device)
        self.final_video_out.to(device)

        for idx, blk in enumerate(self.blocks):
            if idx < gpu_blocks:
                blk.to(device)
            else:
                blk.to("cpu")

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        lora_targets: list[str] | None = None,
        block_swap_layers: int = 24,
    ) -> tuple["MiniMaxH3ImageTransformer", list[nn.Parameter]]:
        model = cls(block_swap_layers=block_swap_layers)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            model.adaln_t_table.copy_(f.get_tensor("adaln_t_table"))
            model.rope.inv_freq.copy_(f.get_tensor("rope.inv_freq"))
            model.condition_proj.weight.data.copy_(f.get_tensor("condition_proj.weight"))
            model.condition_proj.bias.data.copy_(f.get_tensor("condition_proj.bias"))
            model.video_patch_proj.weight.data.copy_(f.get_tensor("video_patch_proj.weight"))
            model.video_patch_proj.bias.data.copy_(f.get_tensor("video_patch_proj.bias"))

            for i in range(2):
                p = f"token_refiner.blocks.{i}"
                tb = model.token_refiner_blocks[i]
                tb.norm1.data.copy_(f.get_tensor(f"{p}.norm1.weight"))
                tb.norm2.data.copy_(f.get_tensor(f"{p}.norm2.weight"))
                tb.q_norm.data.copy_(f.get_tensor(f"{p}.attn.q_norm.weight"))
                tb.k_norm.data.copy_(f.get_tensor(f"{p}.attn.k_norm.weight"))
                tb.qkv_proj.weight.data.copy_(f.get_tensor(f"{p}.attn.qkv_proj.weight"))
                tb.out_proj.weight.data.copy_(f.get_tensor(f"{p}.attn.out_proj.weight"))
                tb.fc1.weight.data.copy_(f.get_tensor(f"{p}.mlp.fc1.weight"))
                tb.fc2.weight.data.copy_(f.get_tensor(f"{p}.mlp.fc2.weight"))
            model.token_refiner_final_norm.data.copy_(f.get_tensor("token_refiner.final_norm.weight"))

            for i in range(model.num_layers):
                p = f"blocks.{i}"
                blk = model.blocks[i]
                blk.norm1.data.copy_(f.get_tensor(f"{p}.norm1.weight"))
                blk.norm2.data.copy_(f.get_tensor(f"{p}.norm2.weight"))
                blk.q_norm.data.copy_(f.get_tensor(f"{p}.attn.q_norm.weight"))
                blk.k_norm.data.copy_(f.get_tensor(f"{p}.attn.k_norm.weight"))
                blk.adaln_linear.weight.data.copy_(f.get_tensor(f"{p}.adaln_proj.linear.weight").to(torch.bfloat16))
                blk.adaln_linear.bias.data.copy_(f.get_tensor(f"{p}.adaln_proj.linear.bias").to(torch.bfloat16))

                for attr, sub in (
                    ("qkv_proj", "attn.qkv_proj"),
                    ("out_proj", "attn.out_proj"),
                    ("fc1", "mlp.fc1"),
                    ("fc2", "mlp.fc2"),
                ):
                    layer: ConvRotInt8Linear = getattr(blk, attr)
                    layer.weight.copy_(f.get_tensor(f"{p}.{sub}.weight"))
                    layer.weight_scale.copy_(f.get_tensor(f"{p}.{sub}.weight_scale"))

            model.final_adaln.weight.data.copy_(f.get_tensor("final_layer.adaln_proj.linear.weight").to(torch.bfloat16))
            model.final_adaln.bias.data.copy_(f.get_tensor("final_layer.adaln_proj.linear.bias").to(torch.bfloat16))
            model.final_norm.data.copy_(f.get_tensor("final_layer.norm.weight"))
            model.final_video_out.weight.data.copy_(f.get_tensor("final_layer.video_out.weight"))
            model.final_video_out.bias.data.copy_(f.get_tensor("final_layer.video_out.bias"))

        trainable = model.inject_lora(rank=lora_rank, alpha=lora_alpha, targets=lora_targets)
        return model, trainable

    def forward(
        self,
        text_embeds: torch.Tensor,
        video_patches: torch.Tensor,
        position_ids: torch.Tensor,
        token_tags: torch.Tensor,
        row_timesteps: torch.Tensor,
        target_slice: slice,
        source_phase_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        text_embeds: (B, S_txt, 5120) bf16
        video_patches: (B, S_vid, 96) float32/bf16  (control/guide patches + noisy target patches)
        position_ids: (B, S_total, 3) float32
        token_tags: (B, S_total) long (0=video/image, 1=text)
        row_timesteps: (B, S_total) float32 in [0, 1] (t=1 clean, t=0 noise)
        target_slice: slice selecting the noisy target image tokens from S_total
        source_phase_values: optional (B, S_total) float32 source phase values (0 for target/text, >0 for guide channels)
        Returns predicted data-ward velocity (B, S_target, 96) float32.
        """
        device = video_patches.device
        # 1. Text token projection + 2-layer TokenRefiner
        txt_h = self.condition_proj(text_embeds.to(torch.bfloat16))
        for tb in self.token_refiner_blocks:
            txt_h = tb(txt_h)
        txt_h = _rms_norm(txt_h, self.token_refiner_final_norm)

        # 2. Video/Image patch projection (float32 island -> bf16)
        vid_h = self.video_patch_proj(video_patches.float()).to(torch.bfloat16)

        x = torch.cat([txt_h, vid_h], dim=1)  # (B, S_total, 5376)
        cos, sin = self.rope(position_ids, source_phase_values=source_phase_values)
        t_emb = self._lookup_t_emb(row_timesteps)  # (B, S_total, 8)

        gpu_blocks = self.num_layers - self.block_swap_layers
        for idx, blk in enumerate(self.blocks):
            offloaded = idx >= gpu_blocks
            if self.gradient_checkpointing and self.training:
                if offloaded:
                    def _ckpt_offload(
                        _x: torch.Tensor,
                        _t: torch.Tensor,
                        _tags: torch.Tensor,
                        _c: torch.Tensor,
                        _s: torch.Tensor,
                        _blk: MiniMaxH3Block = blk,
                    ) -> torch.Tensor:
                        _blk.to(device, non_blocking=True)
                        return _blk(_x, _t, _tags, _c, _s)

                    x = checkpoint(_ckpt_offload, x, t_emb, token_tags, cos, sin, use_reentrant=False)
                else:
                    x = checkpoint(blk, x, t_emb, token_tags, cos, sin, use_reentrant=False)
            else:
                if offloaded:
                    blk.to(device, non_blocking=True)
                x = blk(x, t_emb, token_tags, cos, sin)
                if offloaded and not self.training:
                    blk.to("cpu", non_blocking=True)

        # 3. Final layer on target image tokens only (head 0 = full data-ward velocity)
        x_tgt = x[:, target_slice, :]
        t_tgt = t_emb[:, target_slice, :]
        f_mod = self.final_adaln(t_tgt.to(torch.bfloat16))
        shift, scale = f_mod.chunk(2, dim=-1)
        x_tgt = _rms_norm(x_tgt, self.final_norm) * (1.0 + scale) + shift
        pred_all = self.final_video_out(x_tgt.float())  # (B, S_tgt, 6 * 96)
        return pred_all[..., : self.patch_dim]

    def load_lora_weights(self, lora_path: str | Path) -> int:
        """Loads ComfyUI-format LoRA weights into existing trainable LoRA branches (warm-start or resume)."""
        loaded = 0
        with safe_open(str(lora_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for i, blk in enumerate(self.blocks):
                for attr, sub in (
                    ("qkv_proj", "attn.qkv_proj"),
                    ("out_proj", "attn.out_proj"),
                    ("fc1", "mlp.fc1"),
                    ("fc2", "mlp.fc2"),
                ):
                    layer: ConvRotInt8Linear = getattr(blk, attr)
                    if layer.lora_down is None or layer.lora_up is None:
                        continue
                    base = f"diffusion_model.blocks.{i}.{sub}"
                    kd, ku = f"{base}.lora_down.weight", f"{base}.lora_up.weight"
                    if kd in keys and ku in keys:
                        dw = f.get_tensor(kd)
                        uw = f.get_tensor(ku)
                        if dw.shape == layer.lora_down.weight.shape and uw.shape == layer.lora_up.weight.shape:
                            layer.lora_down.weight.data.copy_(dw.to(layer.lora_down.weight.dtype))
                            layer.lora_up.weight.data.copy_(uw.to(layer.lora_up.weight.dtype))
                            ka = f"{base}.alpha"
                            if ka in keys:
                                layer.lora_alpha = float(f.get_tensor(ka).item())
                            loaded += 1
        return loaded

    def attach_distillation_adapter(self, adapter_path: str | Path, weight_scale: float = 1.0) -> int:
        """Attaches a frozen Distillation / Assistant LoRA (e.g. Turbo/PDD/De-Distill) in parallel."""
        loaded = 0
        with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for i, blk in enumerate(self.blocks):
                for attr, sub in (
                    ("qkv_proj", "attn.qkv_proj"),
                    ("out_proj", "attn.out_proj"),
                    ("fc1", "mlp.fc1"),
                    ("fc2", "mlp.fc2"),
                ):
                    layer: ConvRotInt8Linear = getattr(blk, attr)
                    base = f"diffusion_model.blocks.{i}.{sub}"
                    kd, ku = f"{base}.lora_down.weight", f"{base}.lora_up.weight"
                    if kd in keys and ku in keys:
                        dw = f.get_tensor(kd)
                        uw = f.get_tensor(ku)
                        ka = f"{base}.alpha"
                        alpha = float(f.get_tensor(ka).item()) if ka in keys else float(dw.shape[0])
                        layer.attach_aux_lora(dw, uw, alpha=alpha, weight_scale=weight_scale)
                        loaded += 1
        return loaded

    def export_comfyui_lora(self, output_path: str | Path, metadata: dict[str, Any] | None = None) -> int:
        tensors: dict[str, torch.Tensor] = {}
        for i, blk in enumerate(self.blocks):
            for attr, sub in (
                ("qkv_proj", "attn.qkv_proj"),
                ("out_proj", "attn.out_proj"),
                ("fc1", "mlp.fc1"),
                ("fc2", "mlp.fc2"),
            ):
                layer: ConvRotInt8Linear = getattr(blk, attr)
                if layer.lora_down is not None and layer.lora_up is not None:
                    base = f"diffusion_model.blocks.{i}.{sub}"
                    tensors[f"{base}.lora_down.weight"] = layer.lora_down.weight.detach().cpu().to(torch.bfloat16).contiguous()
                    tensors[f"{base}.lora_up.weight"] = layer.lora_up.weight.detach().cpu().to(torch.bfloat16).contiguous()
                    tensors[f"{base}.alpha"] = torch.tensor(float(layer.lora_alpha), dtype=torch.float32)

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta_str = {str(k): str(v) for k, v in (metadata or {}).items()}
        save_file(tensors, str(out), metadata=meta_str)
        return len(tensors)
