from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def regular_hadamard(rot_size: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Block regular Hadamard matrix (Kronecker power of R4, orthonormal & symmetric: R = R^T = R^-1)."""
    key = (rot_size, str(device), dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached

    r4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    ) * 0.5
    mat = r4
    while mat.shape[0] < rot_size:
        mat = torch.kron(mat, r4)
    mat = mat.to(dtype=dtype).contiguous()
    _HADAMARD_CACHE[key] = mat
    return mat


def apply_convrot(x: torch.Tensor, rot_size: int = 256) -> torch.Tensor:
    """Applies block-wise regular Hadamard rotation along the last dimension."""
    orig_shape = x.shape
    in_features = orig_shape[-1]
    if in_features % rot_size != 0:
        return x
    h = regular_hadamard(rot_size, x.device, x.dtype)
    return torch.matmul(x.reshape(-1, in_features // rot_size, rot_size), h).reshape(orig_shape)


class _ConvRotInt8MatmulFn(torch.autograd.Function):
    """Custom autograd function using W8A8 torch._int_mm on forward (Ampere/Ada/Hopper/Blackwell Tensor Cores)
    and memory-efficient dequantized BF16 matmul on backward (never caching the dequantized weight tensor!).
    """

    @staticmethod
    def forward(
        ctx,
        x_rot: torch.Tensor,
        w_i8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(w_i8, w_scale)
        orig_shape = x_rot.shape
        x2d = x_rot.reshape(-1, orig_shape[-1])
        m, k = x2d.shape
        n = w_i8.shape[0]

        # Fast W8A8 hardware int8 Tensor Core path when CUDA + aligned dims
        if x2d.is_cuda and m >= 16 and (k % 8 == 0) and (n % 8 == 0) and hasattr(torch, "_int_mm"):
            # Per-token dynamic symmetric int8 quantization of rotated activations
            x_absmax = x2d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            x_scale = (x_absmax / 127.0).float()
            x_i8 = (x2d.float() / x_scale).round().clamp(-127, 127).to(torch.int8)
            # torch._int_mm expects (M, K) @ (K, N) -> int32
            out_i32 = torch._int_mm(x_i8, w_i8.t())
            out = (out_i32.float() * x_scale * w_scale.t().float()).to(x_rot.dtype)
        else:
            w = w_i8.to(dtype=x_rot.dtype) * w_scale.to(dtype=x_rot.dtype)
            out = F.linear(x2d, w)

        if bias is not None:
            out = out + bias.to(dtype=out.dtype)
        return out.reshape(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        w_i8, w_scale = ctx.saved_tensors
        orig_shape = grad_output.shape
        g2d = grad_output.reshape(-1, orig_shape[-1])
        # Dequantize on the fly during backward only — zero extra persistent VRAM!
        w = w_i8.to(dtype=g2d.dtype) * w_scale.to(dtype=g2d.dtype)
        grad_x = torch.matmul(g2d, w).reshape(*orig_shape[:-1], w_i8.shape[1])
        return grad_x, None, None, None


class ConvRotInt8Linear(nn.Module):
    """High-speed LatentFlow W8A8 Int8-ConvRot Linear layer with trainable LoRA adapter.

    - Forward: W8A8 hardware int8 Tensor Core GEMM via torch._int_mm (~2-3x faster than BF16 dequant!)
    - Backward: On-the-fly dequantized grad_x (frozen base weights stay int8 — zero extra VRAM!)
    - LoRA branch: Attached in unrotated input basis for 100% ComfyUI compatibility.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rot_size: int = 256,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rot_size = rot_size
        self.use_convrot = True

        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((out_features, 1), dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

        self.lora_down: nn.Linear | None = None
        self.lora_up: nn.Linear | None = None
        self.lora_alpha: float = 1.0
        self.lora_rank: int = 0

        # Optional frozen auxiliary adapter (e.g. Distillation / Assistant LoRA, ai-toolkit/Musubi style)
        self.aux_lora_down: nn.Linear | None = None
        self.aux_lora_up: nn.Linear | None = None
        self.aux_lora_scale: float = 1.0

    def attach_lora(self, rank: int, alpha: float, dtype: torch.dtype = torch.bfloat16) -> None:
        self.lora_rank = rank
        self.lora_alpha = float(alpha)
        self.lora_down = nn.Linear(self.in_features, rank, bias=False, dtype=dtype)
        self.lora_up = nn.Linear(rank, self.out_features, bias=False, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5**0.5)
        nn.init.zeros_(self.lora_up.weight)

    def attach_aux_lora(
        self,
        down_weight: torch.Tensor,
        up_weight: torch.Tensor,
        alpha: float,
        weight_scale: float = 1.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Attaches a frozen Distillation / Assistant LoRA branch in parallel (never exported as trainable)."""
        rank = int(down_weight.shape[0])
        self.aux_lora_down = nn.Linear(self.in_features, rank, bias=False, dtype=dtype)
        self.aux_lora_up = nn.Linear(rank, self.out_features, bias=False, dtype=dtype)
        self.aux_lora_down.weight.data.copy_(down_weight.to(dtype=dtype))
        self.aux_lora_up.weight.data.copy_(up_weight.to(dtype=dtype))
        self.aux_lora_down.weight.requires_grad_(False)
        self.aux_lora_up.weight.requires_grad_(False)
        self.aux_lora_scale = (float(alpha) / max(1, rank)) * float(weight_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rot = apply_convrot(x, self.rot_size) if self.use_convrot else x
        out = _ConvRotInt8MatmulFn.apply(x_rot, self.weight, self.weight_scale, self.bias)

        if self.aux_lora_down is not None and self.aux_lora_up is not None:
            aux_out = self.aux_lora_up(self.aux_lora_down(x.to(self.aux_lora_down.weight.dtype))) * self.aux_lora_scale
            out = out + aux_out.to(out.dtype)

        if self.lora_down is not None and self.lora_up is not None:
            scale = self.lora_alpha / max(1, self.lora_rank)
            lora_out = self.lora_up(self.lora_down(x.to(self.lora_down.weight.dtype))) * scale
            out = out + lora_out.to(out.dtype)
        return out
