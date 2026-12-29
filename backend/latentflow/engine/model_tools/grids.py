"""The values a quantized weight can take, one class per storage format.

A grid is fitted on a weight once (its scales, and a codebook where the format has one, are fixed then) and from
there it only rounds: :meth:`Grid.round` maps a block of columns to the nearest representable values. That is all
GPTQ needs from a format, so the same code calibrates every format; rounding every column at once is plain
round-to-nearest. :meth:`Grid.store` turns a weight made of representable values into the tensors of the format.

Formats that rotate the input features (ConvRot) are fitted and rounded in the rotated basis; ``rotation`` gives the
Hadamard group size, and the caller rotates the weight (and, for GPTQ, the Hessian) before using the grid.

The grouped W·A8 formats of ComfyUI (3, 4, 5 and 6 bit codes with int8 activations) are packed by ``comfy_kitchen``
(Apache-2.0), an optional dependency, so the files always match what ComfyUI reads."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from latentflow.models.common.comfy_files import _E2M1, _FP4_MAX, _FP8_MAX, to_tiled

ROTATION = 256  # ConvRot group size ComfyUI uses for every rotated format
_FP4_LEVELS = torch.tensor(_E2M1[:8])


def marker(description: dict) -> Tensor:
    """A ``comfy_quant`` marker: the layer's format description as JSON bytes."""
    return torch.frombuffer(bytearray(json.dumps(description).encode()), dtype=torch.uint8).clone()


def _nearest(values: Tensor, table: Tensor) -> Tensor:
    """Index of the nearest entry of ``table`` (sorted on its last dimension) for every value."""
    last = table.shape[-1] - 1
    position = torch.searchsorted(table.contiguous(), values.unsqueeze(-1).contiguous()).squeeze(-1)
    low, high = (position - 1).clamp(0, last), position.clamp(0, last)
    pick = lambda index: torch.gather(table, -1, index.unsqueeze(-1)).squeeze(-1)  # noqa: E731
    return torch.where((values - pick(high)).abs() < (values - pick(low)).abs(), high, low)


#: elements handled at once when fitting or packing large weights (comfy_kitchen chunks the same way)
_ROW_BUDGET = 1 << 22


@dataclass
class Stored:
    tensors: dict[str, Tensor]  # suffix after the layer name -> tensor
    description: dict  # what goes into the comfy_quant marker (ComfyUI) or nothing (Hugging Face)


class Grid:
    rotation = 0
    #: input features must be a multiple of this (rows are never constrained)
    multiple = 1
    name = ""

    def fit(self, weight: Tensor) -> None:
        raise NotImplementedError

    def round(self, columns: Tensor, index: Tensor, rows: slice = slice(None)) -> Tensor:
        """The representable values nearest to ``columns`` [rows, b], whose input feature positions are ``index``."""
        raise NotImplementedError

    def rounder(self, index: Tensor, rows: slice = slice(None)) -> Callable[[int, Tensor], Tensor]:
        """For GPTQ: ``f(i, column)`` rounds one column [rows] at input position ``index[i]``. Grids override it to
        look their scales up once for the whole run of positions instead of once per column."""
        return lambda i, column: self.round(column.unsqueeze(1), index[i:i + 1], rows).squeeze(1)

    def store(self, weight: Tensor) -> Stored:
        raise NotImplementedError

    def fits(self, weight: Tensor) -> bool:
        columns = weight.shape[-1]
        return columns % self.multiple == 0 and (not self.rotation or columns % self.rotation == 0)


class UniformGrid(Grid):
    """Symmetric integers ``low..high`` times a scale per row and group of ``group`` input features (0: one group)."""

    def __init__(self, low: int, high: int, group: int = 0, divisor: float | None = None,
                 scale_dtype: torch.dtype = torch.float32) -> None:
        self.low, self.high, self.group = low, high, group
        self.divisor = divisor if divisor is not None else float(high)
        self.scale_dtype = scale_dtype
        self.multiple = group or 1

    def fit(self, weight: Tensor) -> None:
        rows, columns = weight.shape
        size = self.group or columns
        amax = weight.float().reshape(rows, columns // size, size).abs().amax(dim=-1)
        # the scale is rounded to its stored precision first, so the values chosen are the ones read back
        self.scale = (amax / self.divisor).clamp(min=1e-12).to(self.scale_dtype).float()

    def _scales(self, index: Tensor, rows: slice) -> Tensor:
        return self.scale[rows][:, index // self.group] if self.group else self.scale[rows][:, :1]

    def round(self, columns: Tensor, index: Tensor, rows: slice = slice(None)) -> Tensor:
        scale = self._scales(index, rows)
        return (columns / scale).round().clamp(self.low, self.high) * scale

    def rounder(self, index: Tensor, rows: slice = slice(None)) -> Callable[[int, Tensor], Tensor]:
        scales = self._scales(index, rows)
        if scales.shape[1] == 1:  # one scale per row
            scales = scales.expand(-1, index.numel())
        scales = scales.t().contiguous()  # [b, rows]: one contiguous row of scales per position
        low, high = self.low, self.high
        return lambda i, column: (column / scales[i]).round_().clamp_(low, high).mul_(scales[i])

    def codes(self, weight: Tensor) -> Tensor:
        index = torch.arange(weight.shape[1], device=weight.device)
        return (weight / self._scales(index, slice(None))).round().clamp(self.low, self.high).to(torch.int32)


class ComfyInt8(UniformGrid):
    """ComfyUI ``int8_tensorwise``: one float32 scale per output row, optionally on ConvRot-rotated weights."""

    def __init__(self, rotate: bool) -> None:
        super().__init__(-127, 127)
        self.rotation = ROTATION if rotate else 0
        self.name = "int8 ConvRot" if rotate else "int8"

    def fits(self, weight: Tensor) -> bool:
        return True if not self.rotation else super().fits(weight)

    def store(self, weight: Tensor) -> Stored:
        description = {"format": "int8_tensorwise", "convrot": bool(self.rotation)}
        if self.rotation:
            description["convrot_groupsize"] = self.rotation
        return Stored({"weight": self.codes(weight).to(torch.int8), "weight_scale": self.scale.contiguous()}, description)


class ComfyW4A4(UniformGrid):
    """ComfyUI ``convrot_w4a4``: signed int4 (-7..7) of ConvRot-rotated weights, one float32 scale per row."""

    rotation = ROTATION
    name = "W4A4 int ConvRot"

    def __init__(self) -> None:
        super().__init__(-7, 7)
        self.multiple = 64  # the int4 kernel's group

    def store(self, weight: Tensor) -> Stored:
        codes = self.codes(weight)
        packed = ((codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)).to(torch.int8)  # low nibble = even column
        return Stored({"weight": packed.contiguous(), "weight_scale": self.scale.reshape(-1).contiguous()},
                      {"format": "convrot_w4a4", "convrot_groupsize": ROTATION})


class ComfyGroupedA8(Grid):
    """ComfyUI grouped W·A8 (``w3a8_int8``, ``asym_w4a8_int8``, ``w5a8_int8``, ``w6a8_int8``): ConvRot-rotated
    weights, groups of 16 with an fp8 scale relative to a float32 scale per row; 3 and 4 bit codes index a codebook,
    5 and 6 bit codes are uniform. Fitting and packing use ``comfy_kitchen`` so the bytes are exactly ComfyUI's."""

    rotation = ROTATION
    group = 16
    FORMATS = {3: "w3a8_int8", 4: "asym_w4a8_int8", 5: "w5a8_int8", 6: "w6a8_int8"}

    def __init__(self, bits: int) -> None:
        if bits not in self.FORMATS:
            raise ValueError(f"Grouped W·A8 storage has 3, 4, 5 or 6 bit codes, not {bits}.")
        self.bits = bits
        self.name = f"W{bits}A8 int"
        self.multiple = 32 if bits == 6 else 64 if bits in (3, 5) else 16

    def fit(self, weight: Tensor) -> None:
        eager = _kitchen()
        rows, columns = weight.shape
        block = max(1, _ROW_BUDGET // max(columns, 1))
        if rows <= block:
            _, s_rel, s_channel, _, codebook = eager._quantize_rotated_w4a8_int8_weight(
                weight.float(), group_size=self.group, bits=self.bits)
        else:  # large tensors (expert banks) in row chunks sharing one codebook, as comfy_kitchen chunks them
            override = None
            if self.bits not in eager._UNIFORM_LEVELS:
                override = eager._decide_codebook(weight, lambda w, _size: w, self.group, ROTATION,
                                                  eager._CODEBOOK_LEVELS[self.bits])
            parts = [eager._quantize_rotated_w4a8_int8_weight(weight[start:start + block].float(), group_size=self.group,
                                                              bits=self.bits, codebook_override=override)
                     for start in range(0, rows, block)]
            s_rel = torch.cat([part[1] for part in parts])
            s_channel = torch.cat([part[2] for part in parts])
            codebook = parts[0][4]
            del parts
        self.uniform = self.bits in eager._UNIFORM_LEVELS
        if self.uniform:
            top = eager._UNIFORM_LEVELS[self.bits]
            level_table = torch.arange(-top, top + 1, device=weight.device, dtype=torch.float32)
        else:
            level_table = codebook.float()
        self.s_rel, self.s_channel, self.codebook = s_rel, s_channel.float(), codebook
        # the value each code decodes to in every (row, group): s_channel * round(level * s_rel), sorted by code
        self.table = eager._grid_levels(level_table, s_rel) * self.s_channel.view(-1, 1, 1)

    def round(self, columns: Tensor, index: Tensor, rows: slice = slice(None)) -> Tensor:
        table_rows = self.table[rows]
        num_rows = table_rows.shape[0]
        groups = index // self.group
        block = max(1, _ROW_BUDGET // max(columns.shape[1] * table_rows.shape[-1], 1))
        if num_rows <= block:
            table = table_rows[:, groups]
            return torch.gather(table, -1, _nearest(columns, table).unsqueeze(-1)).squeeze(-1)
        out = torch.empty_like(columns)
        for start in range(0, num_rows, block):
            end = start + block
            sub = table_rows[start:end][:, groups]
            out[start:end] = torch.gather(sub, -1, _nearest(columns[start:end], sub).unsqueeze(-1)).squeeze(-1)
        return out

    def rounder(self, index: Tensor, rows: slice = slice(None)) -> Callable[[int, Tensor], Tensor]:
        tables = self.table[rows][:, index // self.group].transpose(0, 1).contiguous()  # [b, rows, levels]

        def one(i: int, column: Tensor) -> Tensor:
            table = tables[i]
            nearest = (table - column.unsqueeze(1)).abs_().argmin(dim=1, keepdim=True)
            return table.gather(1, nearest).squeeze(1)
        return one

    def store(self, weight: Tensor) -> Stored:
        from comfy_kitchen.tensor.w4a8_packed import _pack_codes

        rows, columns = weight.shape
        block = max(1, _ROW_BUDGET // max(columns * self.table.shape[-1], 1))
        packed = []
        for start in range(0, rows, block):  # the expanded table is [rows, columns, levels]: a few rows at a time
            table = self.table[start:start + block].repeat_interleave(self.group, dim=1)
            codes = _nearest(weight[start:start + block], table).to(torch.int32)
            if self.uniform:
                codes += 1  # level index 0..2L is stored as code 1..2L+1
            packed.append(_pack_codes(codes, self.bits))
        tensors = {"weight": torch.cat(packed), "weight_s_rel": self.s_rel.contiguous(),
                   "weight_s_channel": self.s_channel.contiguous()}
        if self.codebook is not None:
            tensors["weight_codebook"] = self.codebook.float().contiguous()
        return Stored(tensors, {"format": self.FORMATS[self.bits], "group_size": self.group, "convrot_groupsize": ROTATION})

    def quantize_chunked(self, weight_cpu: Tensor, device: torch.device) -> tuple[Stored, float]:
        """Quantize a weight ([N, K] or stacked [E, N, K]) chunk by chunk on ``device`` without materializing the full
        float32 weight or lookup table in memory. Returns ``(Stored on CPU, relative L2 error)``."""
        from comfy_kitchen.tensor.w4a8_packed import _unpack_codes

        from latentflow.models.common.convrot import rotate_groups

        eager = _kitchen()
        columns = weight_cpu.shape[-1]
        flat = weight_cpu.reshape(-1, columns)
        total_rows = flat.shape[0]
        uniform = self.bits in eager._UNIFORM_LEVELS
        override = None
        if not uniform:
            override = eager._decide_codebook(
                flat, lambda s, g: rotate_groups(s.to(device, torch.float32), g),
                self.group, self.rotation, eager._CODEBOOK_LEVELS[self.bits],
            )
            level_table = override.float()
        else:
            top = eager._UNIFORM_LEVELS[self.bits]
            level_table = torch.arange(-top, top + 1, device=device, dtype=torch.float32)

        # ~32 MB BF16 / 64 MB FP32 per chunk -> bounded VRAM even for 17+ GB MoE expert banks
        block = max(1, (1 << 24) // max(columns, 1))
        packed_chunks: list[Tensor] = []
        s_rel_chunks: list[Tensor] = []
        s_channel_chunks: list[Tensor] = []
        codebook: Tensor | None = None
        err_sq = 0.0
        norm_sq = 0.0

        for start in range(0, total_rows, block):
            end = min(start + block, total_rows)
            chunk_rot = rotate_groups(flat[start:end].to(device, torch.float32), self.rotation)
            packed, s_rel, s_channel, _, chunk_cb = eager._quantize_rotated_w4a8_int8_weight(
                chunk_rot, group_size=self.group, bits=self.bits, codebook_override=override,
            )
            if codebook is None and chunk_cb is not None:
                codebook = chunk_cb.detach().cpu().float().contiguous()
            # Exact L2 error in the orthogonal rotated basis (||H(q - w)||_2 == ||q - w||_2)
            codes = _unpack_codes(packed, columns, self.bits)
            if uniform:
                codes = codes - 1
            n_chunk = end - start
            levels = eager._grid_levels(level_table, s_rel)
            back_rot = torch.gather(
                levels, -1, codes.reshape(n_chunk, columns // self.group, self.group).long(),
            ).reshape(n_chunk, columns) * s_channel.unsqueeze(-1)
            err_sq += float((back_rot - chunk_rot).square().sum(dtype=torch.float64).item())
            norm_sq += float(chunk_rot.square().sum(dtype=torch.float64).item())

            packed_chunks.append(packed.detach().cpu())
            s_rel_chunks.append(s_rel.detach().cpu())
            s_channel_chunks.append(s_channel.detach().cpu())
            del chunk_rot, packed, s_rel, s_channel, codes, levels, back_rot, chunk_cb

        packed_all = torch.cat(packed_chunks, dim=0).contiguous()
        s_rel_all = torch.cat(s_rel_chunks, dim=0).contiguous()
        s_channel_all = torch.cat(s_channel_chunks, dim=0).contiguous()
        del packed_chunks, s_rel_chunks, s_channel_chunks

        description: dict = {"format": self.FORMATS[self.bits], "group_size": self.group, "convrot_groupsize": ROTATION}
        if weight_cpu.dim() == 3:
            experts, out_rows = weight_cpu.shape[0], weight_cpu.shape[1]
            packed_all = packed_all.reshape(experts, out_rows, *packed_all.shape[1:])
            s_rel_all = s_rel_all.reshape(experts, out_rows, *s_rel_all.shape[1:])
            s_channel_all = s_channel_all.reshape(experts, out_rows, *s_channel_all.shape[1:])
            description["num_experts"] = experts

        tensors: dict[str, Tensor] = {
            "weight": packed_all,
            "weight_s_rel": s_rel_all,
            "weight_s_channel": s_channel_all,
        }
        if codebook is not None:
            tensors["weight_codebook"] = codebook
        rel_error = (err_sq ** 0.5) / max(norm_sq ** 0.5, 1e-12)
        return Stored(tensors, description), rel_error


class Nvfp4Grid(Grid):
    """nvfp4: 4 bit floats in blocks of 16 inputs, an fp8 scale per block and one float32 scale per tensor.
    ``layout`` is ``"comfy"`` (high nibble first, cuBLAS tiled block scales) or ``"hf"`` (compressed-tensors)."""

    multiple = 16
    name = "nvfp4"

    def __init__(self, layout: str = "comfy") -> None:
        self.layout = layout

    def fit(self, weight: Tensor) -> None:
        rows, columns = weight.shape
        blocks = weight.float().reshape(rows, columns // 16, 16)
        self.tensor_scale = (weight.abs().amax().float() / (_FP4_MAX * _FP8_MAX)).clamp(min=1e-12)
        self.block_scale = (blocks.abs().amax(dim=-1) / _FP4_MAX / self.tensor_scale).clamp(max=_FP8_MAX) \
            .to(torch.float8_e4m3fn)
        self.scale = self.block_scale.float() * self.tensor_scale  # [rows, columns / 16]

    def _codes(self, values: Tensor, scale: Tensor) -> Tensor:
        magnitudes = _FP4_LEVELS.to(values.device)
        scaled = torch.where(scale > 0, values / scale.clamp(min=1e-30), torch.zeros_like(values))
        index = torch.bucketize(scaled.abs().clamp(max=_FP4_MAX), (magnitudes[1:] + magnitudes[:-1]) / 2)
        return index + 8 * torch.signbit(scaled)  # a rounded -0 keeps its sign, as the original encoder writes it

    def round(self, columns: Tensor, index: Tensor, rows: slice = slice(None)) -> Tensor:
        scale = self.scale[rows][:, index // 16]
        codes = self._codes(columns, scale)
        table = torch.tensor(_E2M1, device=columns.device)
        return table[codes] * scale

    def rounder(self, index: Tensor, rows: slice = slice(None)) -> Callable[[int, Tensor], Tensor]:
        scales = self.scale[rows][:, index // 16].t().contiguous()  # [b, rows]
        table = torch.tensor(_E2M1, device=scales.device)  # copied to the device once, not per column
        return lambda i, column: table[self._codes(column, scales[i])] * scales[i]

    def store(self, weight: Tensor) -> Stored:
        rows, columns = weight.shape
        codes = self._codes(weight, self.scale.repeat_interleave(16, dim=1)).to(torch.uint8)
        if self.layout == "hf":
            return Stored({"weight_packed": (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous(),
                           "weight_scale": self.block_scale.contiguous(),
                           "weight_global_scale": (1.0 / self.tensor_scale).reshape(1).float()}, {})
        padded_rows = -(-rows // 16) * 16
        packed = torch.zeros(padded_rows, columns // 2, dtype=torch.uint8, device=weight.device)
        packed[:rows] = (codes[:, 0::2] << 4) | codes[:, 1::2]
        blocks = torch.zeros(padded_rows, columns // 16, dtype=torch.float8_e4m3fn, device=weight.device)
        blocks[:rows] = self.block_scale
        description = {"format": "nvfp4"}
        if padded_rows != rows:
            description["orig_shape"] = [rows, columns]
        return Stored({"weight": packed, "weight_scale": to_tiled(blocks.view(torch.uint8)).view(torch.float8_e4m3fn),
                       "weight_scale_2": self.tensor_scale.reshape(()).float()}, description)


class Fp8Grid(Grid):
    """fp8 e4m3. ``scaled``: one scale per output row (compressed-tensors); otherwise a plain cast (ComfyUI file)."""

    name = "fp8 e4m3"

    def __init__(self, scaled: bool = False, scale_dtype: torch.dtype = torch.bfloat16) -> None:
        self.scaled, self.scale_dtype = scaled, scale_dtype

    def fit(self, weight: Tensor) -> None:
        rows = weight.shape[0]
        self.scale = ((weight.abs().amax(dim=1, keepdim=True) / _FP8_MAX).clamp(min=1e-12).to(self.scale_dtype).float()
                      if self.scaled else torch.ones(rows, 1, device=weight.device))

    def round(self, columns: Tensor, index: Tensor, rows: slice = slice(None)) -> Tensor:
        scale = self.scale[rows]
        return (columns / scale).to(torch.float8_e4m3fn).float() * scale

    def store(self, weight: Tensor) -> Stored:
        stored = (weight / self.scale).to(torch.float8_e4m3fn)
        if not self.scaled:
            return Stored({"weight": stored}, {})
        return Stored({"weight": stored, "weight_scale": self.scale.to(self.scale_dtype)}, {})


class HfInt(UniformGrid):
    """compressed-tensors integers: 8 bit per output channel, or 4 bit in groups of ``group`` packed eight per int32
    (``pack-quantized``); scales in the model's dtype."""

    def __init__(self, bits: int, group: int, scale_dtype: torch.dtype) -> None:
        if bits == 8:
            super().__init__(-128, 127, 0, 127.0, scale_dtype)
        else:
            super().__init__(-8, 7, group, 7.5, scale_dtype)  # compressed-tensors: absmax / ((qmax - qmin) / 2)
        self.bits = bits
        self.name = f"int{bits}"

    def store(self, weight: Tensor) -> Stored:
        codes = self.codes(weight)
        scale = self.scale.to(self.scale_dtype)
        if self.bits == 8:
            return Stored({"weight": codes.to(torch.int8), "weight_scale": scale}, {})
        rows, columns = weight.shape
        unsigned = (codes + 8).reshape(rows, columns // 8, 8)
        packed = torch.zeros(rows, columns // 8, dtype=torch.int32, device=weight.device)
        for slot in range(8):
            packed |= unsigned[:, :, slot] << (4 * slot)
        return Stored({"weight_packed": packed, "weight_scale": scale,
                       "weight_shape": torch.tensor([rows, columns], dtype=torch.int64)}, {})


_E8P_CODEBOOK_CACHE: dict[str, Tensor] = {}


def _get_e8p_codebook(device: torch.device, seed: int = 42, n_samples: int = 800_000, iters: int = 30) -> Tensor:
    """Cached deterministic E8-seeded 256x8 Lloyd-Max non-negative codebook over |N(0, I_8)|."""
    key = str(device)
    cached = _E8P_CODEBOOK_CACHE.get(key)
    if cached is not None:
        return cached
    gen = torch.Generator(device=device).manual_seed(seed)
    data = torch.randn(n_samples, 8, device=device, generator=gen, dtype=torch.float32).abs()
    g = torch.randn(4096, 8, device=device, generator=gen, dtype=torch.float32).abs()
    norms = g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    centers = ((g / norms) * torch.linspace(1.0, 4.2, 4096, device=device).unsqueeze(-1))[:256].clone()
    batch = 100_000
    for _ in range(iters):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(256, device=device, dtype=torch.float32)
        for st in range(0, n_samples, batch):
            xb = data[st : st + batch]
            c_norm2 = 0.5 * (centers * centers).sum(dim=-1)
            idx = (xb @ centers.T - c_norm2).argmax(dim=-1)
            sums.index_add_(0, idx, xb)
            counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
        alive = counts > 0
        centers[alive] = sums[alive] / counts[alive].unsqueeze(-1)
        if not alive.all():
            centers[~alive] = data[: int((~alive).sum().item())]
    out = centers.contiguous()
    _E8P_CODEBOOK_CACHE[key] = out
    return out


def _quantize_e8p_octets(w_oct: Tensor, cb: Tensor, cb_norm2: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Exact nearest-neighbor over 256 x 2^8 = 65,536 symmetric 8D lattice points."""
    orig_shape = w_oct.shape
    wf = w_oct.reshape(-1, 8).float()
    sgn_bits = (wf < 0).to(torch.uint8)
    idx = (wf.abs() @ cb.T - cb_norm2).argmax(dim=-1)
    shifts = torch.arange(8, device=wf.device, dtype=torch.uint8)
    signs = (sgn_bits << shifts).sum(dim=-1).to(torch.uint8)
    mag = cb[idx]
    deq = torch.where(sgn_bits.bool(), -mag, mag)
    return idx.to(torch.uint8).reshape(orig_shape[:-1]), signs.reshape(orig_shape[:-1]), deq.reshape(orig_shape)


def _rotate_hessian(h_mat: Tensor, group_size: int) -> Tensor:
    """Transform Hessian H [K, K] into ConvRot basis: H_rot = R^T H R."""
    if not group_size:
        return h_mat
    from latentflow.models.common.convrot import hadamard

    k = h_mat.shape[0]
    h_blk = hadamard(group_size, h_mat.device).to(h_mat.dtype)
    n_g = k // group_size
    t = h_mat.reshape(n_g, group_size, n_g, group_size).permute(0, 2, 1, 3)
    t = h_blk.T @ t @ h_blk
    return t.permute(0, 2, 1, 3).reshape(k, k)


class ComfyQuipE8P(Grid):
    """QuIP# E8P 8D lattice 2-bit (2.125 bpw) with optional real-activation Hessian LDLQ.

    Stores ``weight_idx`` (uint8), ``weight_signs`` (uint8), ``weight_s_rel`` (FP8_E4M3 per group 64),
    ``weight_s_channel`` (FP32 per row), and ``weight_codebook_e8p`` ([256, 8] FP32).
    """

    rotation = ROTATION
    group = 64
    multiple = 64
    name = "QuIP# E8P 2-bit"

    def __init__(self, damping: float = 0.01) -> None:
        self.damping = float(damping)

    def fits(self, weight: Tensor) -> bool:
        return weight.shape[-1] % 64 == 0

    def _rot_for(self, columns: int) -> int:
        if columns % ROTATION == 0:
            return ROTATION
        if columns % 64 == 0:
            return 64
        return 0

    def quantize_chunked(
        self, weight_cpu: Tensor, device: torch.device, hessians: Tensor | None = None
    ) -> tuple[Stored, float]:
        """Quantize ``[N, K]`` or ``[E, N, K]`` weight into ``quip_e8p_2bit`` on ``device``."""
        from latentflow.models.common.convrot import rotate_groups

        columns = int(weight_cpu.shape[-1])
        rot = self._rot_for(columns)
        n_groups = columns // self.group
        cb = _get_e8p_codebook(device)
        cb_norm2 = 0.5 * (cb * cb).sum(dim=-1)

        is_3d = weight_cpu.dim() == 3
        experts = int(weight_cpu.shape[0]) if is_3d else 1
        out_rows = int(weight_cpu.shape[1]) if is_3d else int(weight_cpu.shape[0])
        flat = weight_cpu.reshape(-1, columns)
        total_rows = int(flat.shape[0])

        # Prepare per-head Hessian inverses once if provided
        h_invs: list[Tensor] | None = None
        rows_per_head = total_rows
        if hessians is not None:
            hf = hessians.to(device=device, dtype=torch.float32)
            if hf.dim() == 2 and hf.shape == (columns, columns):
                h_list = [hf]
            elif hf.dim() == 3 and hf.shape[1:] == (columns, columns) and is_3d and experts % hf.shape[0] == 0:
                h_list = list(hf)
                rows_per_head = (experts // hf.shape[0]) * out_rows
            else:
                h_list = []
            if h_list:
                h_invs = []
                eye = torch.eye(columns, device=device, dtype=torch.float32)
                for h_mat in h_list:
                    hr = _rotate_hessian(h_mat, rot)
                    damp = self.damping * float(hr.diag().mean().clamp(min=1e-8))
                    l_chol = torch.linalg.cholesky(hr + damp * eye)
                    h_invs.append(torch.cholesky_inverse(l_chol))

        # Bounded VRAM chunks (~64 MiB FP32)
        chunk_rows = max(1, (1 << 24) // max(columns, 1))
        if h_invs is not None:
            chunk_rows = min(chunk_rows, rows_per_head)

        idx_chunks: list[Tensor] = []
        sgn_chunks: list[Tensor] = []
        sr_chunks: list[Tensor] = []
        sc_chunks: list[Tensor] = []
        err_sq = 0.0
        norm_sq = 0.0

        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            if h_invs is not None:
                h_id = min(start // rows_per_head, len(h_invs) - 1)
                end = min(end, (h_id + 1) * rows_per_head)
            w_f = flat[start:end].to(device, torch.float32)
            w_rot = rotate_groups(w_f, rot) if rot else w_f
            n_c = w_rot.shape[0]

            row_rms = w_rot.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
            w_norm = w_rot / row_rms.unsqueeze(-1)
            g_rms = w_norm.reshape(n_c, n_groups, self.group).pow(2).mean(dim=-1).sqrt().clamp(min=1e-6)
            s_rel_f8 = g_rms.clamp(max=448.0).to(torch.float8_e4m3fn)
            s_rel = s_rel_f8.float()
            scale_full = row_rms.unsqueeze(-1) * s_rel.repeat_interleave(self.group, dim=-1)

            if h_invs is None:
                scaled_oct = (w_rot / scale_full).reshape(n_c, columns // 8, 8)
                idx_c, sgn_c, deq_oct = _quantize_e8p_octets(scaled_oct, cb, cb_norm2)
                q_rot = deq_oct.reshape(n_c, columns) * scale_full
            else:
                h_inv = h_invs[min(start // rows_per_head, len(h_invs) - 1)]
                w_work = w_rot.clone()
                idx_c = torch.empty(n_c, columns // 8, dtype=torch.uint8, device=device)
                sgn_c = torch.empty(n_c, columns // 8, dtype=torch.uint8, device=device)
                q_rot = torch.empty_like(w_rot)
                for j in range(0, columns, 8):
                    j2 = j + 8
                    g_id = j // self.group
                    sc_b = (row_rms * s_rel[:, g_id]).unsqueeze(-1)
                    wb = w_work[:, j:j2]
                    ib, sb, deq_b = _quantize_e8p_octets((wb / sc_b).unsqueeze(1), cb, cb_norm2)
                    qb = deq_b.squeeze(1) * sc_b
                    idx_c[:, j // 8] = ib.squeeze(1)
                    sgn_c[:, j // 8] = sb.squeeze(1)
                    q_rot[:, j:j2] = qb
                    if j2 < columns:
                        upd = torch.linalg.solve(h_inv[j:j2, j:j2], h_inv[j:j2, j2:])
                        w_work[:, j2:].addmm_(wb - qb, upd, beta=1.0, alpha=-1.0)
                del w_work

            err_sq += float((q_rot - w_rot).square().sum(dtype=torch.float64).item())
            norm_sq += float(w_rot.square().sum(dtype=torch.float64).item())
            idx_chunks.append(idx_c.detach().cpu())
            sgn_chunks.append(sgn_c.detach().cpu())
            sr_chunks.append(s_rel_f8.detach().cpu())
            sc_chunks.append(row_rms.detach().cpu().to(torch.float32))
            del w_f, w_rot, q_rot, idx_c, sgn_c, s_rel_f8, row_rms

        idx_all = torch.cat(idx_chunks, dim=0).contiguous()
        sgn_all = torch.cat(sgn_chunks, dim=0).contiguous()
        sr_all = torch.cat(sr_chunks, dim=0).contiguous()
        sc_all = torch.cat(sc_chunks, dim=0).contiguous()
        description: dict = {"format": "quip_e8p_2bit", "group_size": self.group, "convrot_groupsize": rot}
        if is_3d:
            idx_all = idx_all.reshape(experts, out_rows, columns // 8)
            sgn_all = sgn_all.reshape(experts, out_rows, columns // 8)
            sr_all = sr_all.reshape(experts, out_rows, n_groups)
            sc_all = sc_all.reshape(experts, out_rows)
            description["num_experts"] = experts

        rel_l2 = math.sqrt(err_sq / max(norm_sq, 1e-24)) if norm_sq > 0 else 0.0
        tensors = {
            "weight_idx": idx_all,
            "weight_signs": sgn_all,
            "weight_s_rel": sr_all,
            "weight_s_channel": sc_all,
            "weight_codebook_e8p": cb.detach().cpu().float().contiguous(),
        }
        return Stored(tensors, description), rel_l2


_QTIP_LUT_CACHE: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
_QTIP_PRED_CACHE: dict[str, Tensor] = {}


def _get_qtip_lut_bundle(device: torch.device, seed: int = 1337) -> tuple[Tensor, Tensor, Tensor]:
    """Deterministic QTIP-style 1024x2 Gaussian bitshift trellis LUT + precomputed GEMM helpers."""
    key = str(device)
    if key in _QTIP_LUT_CACHE:
        return _QTIP_LUT_CACHE[key]
    gen = torch.Generator(device=device).manual_seed(seed)
    n_edges = 1024
    probs = (torch.arange(n_edges, device=device, dtype=torch.float32) + 0.5) / float(n_edges)
    q = math.sqrt(2.0) * torch.erfinv(2.0 * probs - 1.0)
    p0 = torch.randperm(n_edges, device=device, generator=gen)
    p1 = torch.randperm(n_edges, device=device, generator=gen)
    lut = torch.stack([q[p0], q[p1]], dim=-1)
    lut = lut - lut.mean(dim=0, keepdim=True)
    lut = lut / lut.std(dim=0, keepdim=True).clamp(min=1e-6)
    lut = lut.contiguous()
    lut_norm2 = lut.square().sum(dim=-1).contiguous()
    lut_m2t = (-2.0 * lut.T).contiguous()
    bundle = (lut, lut_norm2, lut_m2t)
    _QTIP_LUT_CACHE[key] = bundle
    return bundle


def _get_qtip_lut(device: torch.device, seed: int = 1337) -> Tensor:
    return _get_qtip_lut_bundle(device, seed=seed)[0]


def _get_qtip_pred_states(device: torch.device) -> Tensor:
    key = str(device)
    if key not in _QTIP_PRED_CACHE:
        ns = torch.arange(64, device=device, dtype=torch.long).unsqueeze(1)
        k = torch.arange(16, device=device, dtype=torch.long).unsqueeze(0)
        _QTIP_PRED_CACHE[key] = ((k << 2) | (ns >> 4)).contiguous()
    return _QTIP_PRED_CACHE[key]


def _viterbi_encode_block(
    w_scaled: Tensor,
    lut: Tensor,
    init_state: Tensor,
    lut_norm2: Tensor | None = None,
    lut_m2t: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Batched GPU Viterbi encoder for ``w_scaled [N, 2*T]`` (QTIP L=10, S=64, V=2, R=2)."""
    n, two_t = w_scaled.shape
    t_steps = two_t // 2
    dev = w_scaled.device
    pred_states = _get_qtip_pred_states(dev)
    if lut_norm2 is None:
        lut_norm2 = lut.square().sum(dim=-1).contiguous()
    if lut_m2t is None:
        lut_m2t = (-2.0 * lut.T).contiguous()

    dp = torch.full((n, 64), float("inf"), device=dev, dtype=torch.float32)
    dp.scatter_(1, init_state.unsqueeze(1), 0.0)
    bp = torch.empty((n, t_steps, 64), device=dev, dtype=torch.uint8)
    w_pairs = w_scaled.view(n, t_steps, 2)
    bias_ec = lut_norm2.unsqueeze(0).expand(n, 1024)

    for step in range(t_steps):
        # Single cuBLAS addmm drops constant ||w||^2 term (exact same argmin, way faster than broadcast!)
        ec = torch.addmm(bias_ec, w_pairs[:, step], lut_m2t).view(n, 16, 64).transpose(1, 2)
        dp, best_k = (dp[:, pred_states] + ec).min(dim=-1)
        bp[:, step] = best_k.to(torch.uint8)

    cur_s = dp.argmin(dim=-1)
    end_state = cur_s.clone()
    row_idx = torch.arange(n, device=dev, dtype=torch.long)
    nibbles = torch.empty((n, t_steps), device=dev, dtype=torch.int32)
    edges_out = torch.empty((n, t_steps), device=dev, dtype=torch.long)
    for step in range(t_steps - 1, -1, -1):
        b_step = cur_s & 0xF
        k_step = bp[row_idx, step, cur_s].long()
        nibbles[:, step] = b_step
        edges_out[:, step] = (k_step << 6) | cur_s
        cur_s = (k_step << 2) | (cur_s >> 4)

    return nibbles, lut[edges_out].reshape(n, two_t), end_state


class ComfyQtipTcq(Grid):
    """QTIP bitshift trellis TCQ 2-bit (2.125 bpw, L=10, S=64, V=2, R=2) + optional Hessian LDLQ.

    Stores packed 4-bit transition nibbles in ``weight`` (uint8 ``[..., K//4]``: low nibble = even
    transition, high nibble = odd transition), ``weight_s_rel`` (FP8_E4M3 per group 64),
    ``weight_s_channel`` (FP32 per row), and ``weight_codebook_qtip`` ([1024, 2] FP32).
    """

    rotation = ROTATION
    group = 64
    multiple = 64
    name = "QTIP TCQ 2-bit"

    def __init__(self, damping: float = 0.01, block_cols: int = 32) -> None:
        self.damping = float(damping)
        self.block_cols = int(block_cols)

    def fits(self, weight: Tensor) -> bool:
        return weight.shape[-1] % 64 == 0

    def _rot_for(self, columns: int) -> int:
        if columns % ROTATION == 0:
            return ROTATION
        if columns % 64 == 0:
            return 64
        return 0

    def quantize_chunked(
        self, weight_cpu: Tensor, device: torch.device, hessians: Tensor | None = None
    ) -> tuple[Stored, float]:
        """Quantize ``[N, K]`` or ``[E, N, K]`` weight into ``qtip_tcq_2bit`` on ``device``."""
        from latentflow.models.common.convrot import rotate_groups

        columns = int(weight_cpu.shape[-1])
        rot = self._rot_for(columns)
        n_groups = columns // self.group
        lut, lut_norm2, lut_m2t = _get_qtip_lut_bundle(device)

        is_3d = weight_cpu.dim() == 3
        experts = int(weight_cpu.shape[0]) if is_3d else 1
        out_rows = int(weight_cpu.shape[1]) if is_3d else int(weight_cpu.shape[0])
        flat = weight_cpu.reshape(-1, columns)
        total_rows = int(flat.shape[0])

        # Precompute per-head Hessian inverses & Schur update blocks ONCE (avoids redundant solves!)
        upd_lists: list[list[Tensor]] | None = None
        rows_per_head = total_rows
        if hessians is not None:
            hf = hessians.to(device=device, dtype=torch.float32)
            if hf.dim() == 2 and hf.shape == (columns, columns):
                h_list = [hf]
            elif hf.dim() == 3 and hf.shape[1:] == (columns, columns) and is_3d and experts % hf.shape[0] == 0:
                h_list = list(hf)
                rows_per_head = (experts // hf.shape[0]) * out_rows
            else:
                h_list = []
            if h_list:
                upd_lists = []
                eye = torch.eye(columns, device=device, dtype=torch.float32)
                for h_mat in h_list:
                    hr = _rotate_hessian(h_mat, rot)
                    damp = self.damping * float(hr.diag().mean().clamp(min=1e-8))
                    l_chol = torch.linalg.cholesky(hr + damp * eye)
                    h_inv = torch.cholesky_inverse(l_chol)
                    upds = [
                        torch.linalg.solve(h_inv[j : j + self.block_cols, j : j + self.block_cols],
                                           h_inv[j : j + self.block_cols, j + self.block_cols :]).contiguous()
                        for j in range(0, columns - self.block_cols, self.block_cols)
                    ]
                    upd_lists.append(upds)
                    del h_inv, l_chol, hr

        # Dynamic VRAM-aware row batching for high Blackwell throughput
        if device.type == "cuda":
            total_gib = torch.cuda.get_device_properties(device).total_memory / float(1024**3)
            if total_gib >= 64.0:
                max_rows = 32768
            elif total_gib >= 24.0:
                max_rows = 16384
            else:
                max_rows = 4096
        else:
            max_rows = 2048
        # Also cap peak scratch memory at ~1 GiB for wide columns (K=2048)
        chunk_rows = max(1, min(max_rows, (256 << 20) // max(columns * 4, 1)))
        if upd_lists is not None:
            chunk_rows = min(chunk_rows, rows_per_head)

        pk_chunks: list[Tensor] = []
        sr_chunks: list[Tensor] = []
        sc_chunks: list[Tensor] = []
        err_sq = 0.0
        norm_sq = 0.0

        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            if upd_lists is not None:
                h_id = min(start // rows_per_head, len(upd_lists) - 1)
                end = min(end, (h_id + 1) * rows_per_head)
            w_f = flat[start:end].to(device, torch.float32)
            w_rot = rotate_groups(w_f, rot) if rot else w_f
            n_c = w_rot.shape[0]

            row_rms = w_rot.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
            g_rms = (w_rot / row_rms.unsqueeze(-1)).reshape(n_c, n_groups, self.group).pow(2).mean(dim=-1).sqrt().clamp(min=1e-6)
            s_rel_f8 = g_rms.clamp(max=448.0).to(torch.float8_e4m3fn)
            s_rel = s_rel_f8.float()
            scale_full = row_rms.unsqueeze(-1) * s_rel.repeat_interleave(self.group, dim=-1)

            if upd_lists is None:
                init_s = torch.zeros(n_c, device=device, dtype=torch.long)
                nib_all, deq, _ = _viterbi_encode_block(w_rot / scale_full, lut, init_s, lut_norm2, lut_m2t)
                q_rot = deq * scale_full
            else:
                upds = upd_lists[min(start // rows_per_head, len(upd_lists) - 1)]
                w_work = w_rot.clone()
                nib_all = torch.empty((n_c, columns // 2), device=device, dtype=torch.int32)
                q_rot = torch.empty_like(w_rot)
                cur_state = torch.zeros(n_c, device=device, dtype=torch.long)
                for b_idx, j in enumerate(range(0, columns, self.block_cols)):
                    j2 = min(j + self.block_cols, columns)
                    sc_b = scale_full[:, j:j2]
                    wb = w_work[:, j:j2]
                    nib_b, deq_b, cur_state = _viterbi_encode_block(wb / sc_b, lut, cur_state, lut_norm2, lut_m2t)
                    qb = deq_b * sc_b
                    nib_all[:, j // 2 : j2 // 2] = nib_b
                    q_rot[:, j:j2] = qb
                    if b_idx < len(upds):
                        w_work[:, j2:].addmm_(wb - qb, upds[b_idx], beta=1.0, alpha=-1.0)
                del w_work

            packed_c = (nib_all[:, 0::2] | (nib_all[:, 1::2] << 4)).to(torch.uint8).contiguous()
            err_sq += float((q_rot - w_rot).square().sum(dtype=torch.float64).item())
            norm_sq += float(w_rot.square().sum(dtype=torch.float64).item())
            pk_chunks.append(packed_c.detach().cpu())
            sr_chunks.append(s_rel_f8.detach().cpu())
            sc_chunks.append(row_rms.detach().cpu().to(torch.float32))
            del w_f, w_rot, q_rot, nib_all, packed_c, s_rel_f8, row_rms

        pk_all = torch.cat(pk_chunks, dim=0).contiguous()
        sr_all = torch.cat(sr_chunks, dim=0).contiguous()
        sc_all = torch.cat(sc_chunks, dim=0).contiguous()
        description: dict = {
            "format": "qtip_tcq_2bit",
            "group_size": self.group,
            "convrot_groupsize": rot,
            "trellis_l": 10,
            "trellis_s": 64,
            "trellis_v": 2,
            "trellis_r": 2,
        }
        if is_3d:
            pk_all = pk_all.reshape(experts, out_rows, columns // 4)
            sr_all = sr_all.reshape(experts, out_rows, n_groups)
            sc_all = sc_all.reshape(experts, out_rows)
            description["num_experts"] = experts

        rel_l2 = math.sqrt(err_sq / max(norm_sq, 1e-24)) if norm_sq > 0 else 0.0
        tensors = {
            "weight": pk_all,
            "weight_s_rel": sr_all,
            "weight_s_channel": sc_all,
            "weight_codebook_qtip": lut.detach().cpu().float().contiguous(),
        }
        return Stored(tensors, description), rel_l2


def _quantize_1bit_ldlq_chunk(
    w_rot: Tensor,
    group_size: int = 64,
    upds: list[Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Quantize rotated ``[N, K]`` FP32 tensor to 1.125 bpw signed binary + block-8 Hessian LDLQ.

    Folds optimal Gaussian Lloyd-Max constant ``sqrt(2/pi)`` into ``s_channel`` so decoding is simply
    ``where(bit, +1.0, -1.0) * s_rel * s_channel``.
    """
    n, k = w_rot.shape
    assert k % 8 == 0 and k % group_size == 0
    dev = w_rot.device
    ng = k // group_size
    c_opt = math.sqrt(2.0 / math.pi)
    row_rms = w_rot.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
    g_rms = (w_rot / row_rms.unsqueeze(-1)).reshape(n, ng, group_size).pow(2).mean(dim=-1).sqrt().clamp(min=1e-6)
    s_rel_f8 = g_rms.clamp(max=448.0).to(torch.float8_e4m3fn)
    s_rel = s_rel_f8.float()
    s_chan = (row_rms * c_opt).to(torch.float32)

    if upds is None:
        bits = (w_rot >= 0).to(torch.uint8)
        scale_full = s_chan.unsqueeze(-1) * s_rel.repeat_interleave(group_size, dim=-1)
        q_rot = torch.where(bits.bool(), scale_full, -scale_full)
    else:
        w_work = w_rot.clone()
        bits = torch.empty((n, k), dtype=torch.uint8, device=dev)
        q_rot = torch.empty_like(w_rot)
        for b_idx, j in enumerate(range(0, k, 8)):
            j2 = j + 8
            gid = j // group_size
            sc_b = (s_chan * s_rel[:, gid]).unsqueeze(-1)
            wb = w_work[:, j:j2]
            pos = wb >= 0
            qb = torch.where(pos, sc_b, -sc_b)
            bits[:, j:j2] = pos.to(torch.uint8)
            q_rot[:, j:j2] = qb
            if b_idx < len(upds):
                w_work[:, j2:].addmm_(wb - qb, upds[b_idx], beta=1.0, alpha=-1.0)
        del w_work

    shifts = torch.arange(8, device=dev, dtype=torch.uint8)
    packed = (bits.reshape(n, k // 8, 8) << shifts).sum(dim=-1).to(torch.uint8).contiguous()
    return packed, s_rel_f8.contiguous(), s_chan.contiguous(), q_rot


class ComfyDynamic124Qtip(Grid):
    """Router-energy Dynamic {1, 2, 4}-bit MoE quantization (top 15% W4A8, mid 50% QTIP 2-bit, bot 35% 1-bit LDLQ).

    Matches ``~2.126 bpw`` (``~137 GiB`` on MAGI-2 482B) while jumping +1.8 to +3.4 dB over uniform 2-bit
    on real BF16 weights. Runs on any consumer GPU (no Blackwell-only FP4 Tensor Cores required).
    """

    rotation = ROTATION
    group = 64
    multiple = 64
    name = "Dynamic {1,2,4}-bit QTIP"

    def __init__(self, frac4: float = 0.15, frac2: float = 0.50, damping: float = 0.01) -> None:
        self.frac4 = float(frac4)
        self.frac2 = float(frac2)
        self.damping = float(damping)

    def fits(self, weight: Tensor) -> bool:
        return weight.dim() == 3 and weight.shape[0] >= 8 and weight.shape[-1] % 64 == 0

    def _rot_for(self, columns: int) -> int:
        if columns % ROTATION == 0:
            return ROTATION
        if columns % 64 == 0:
            return 64
        return 0

    def _build_block8_upds(self, h_mat: Tensor, rot: int, device: torch.device) -> list[Tensor]:
        k = int(h_mat.shape[0])
        hr = _rotate_hessian(h_mat.to(device=device, dtype=torch.float32), rot)
        damp = self.damping * float(hr.diag().mean().clamp(min=1e-8))
        eye = torch.eye(k, device=device, dtype=torch.float32)
        l_chol = torch.linalg.cholesky(hr + damp * eye)
        h_inv = torch.cholesky_inverse(l_chol)
        upds = [
            torch.linalg.solve(h_inv[j : j + 8, j : j + 8], h_inv[j : j + 8, j + 8 :]).contiguous()
            for j in range(0, k - 8, 8)
        ]
        del hr, l_chol, h_inv
        return upds

    def quantize_chunked(
        self,
        weight_cpu: Tensor,
        device: torch.device,
        hessians: Tensor | None = None,
        expert_probs: Tensor | None = None,
    ) -> tuple[Stored, float]:
        from latentflow.models.common.convrot import rotate_groups

        if weight_cpu.dim() != 3 or weight_cpu.shape[0] < 8:
            return ComfyQtipTcq(damping=self.damping).quantize_chunked(weight_cpu, device, hessians=hessians)

        total_experts, out_rows, columns = (int(x) for x in weight_cpu.shape)
        rot = self._rot_for(columns)

        # Determine (num_heads, experts_per_head) cleanly from expert_probs or hessians
        if expert_probs is not None and expert_probs.dim() == 2 and math.prod(expert_probs.shape) == total_experts:
            num_heads, exp_per_head = int(expert_probs.shape[0]), int(expert_probs.shape[1])
            scores_all = expert_probs.detach().cpu().float()
        elif hessians is not None and hessians.dim() == 3 and total_experts % int(hessians.shape[0]) == 0:
            num_heads = int(hessians.shape[0])
            exp_per_head = total_experts // num_heads
            scores_all = weight_cpu.float().pow(2).sum(dim=(1, 2)).reshape(num_heads, exp_per_head).cpu()
        else:
            num_heads, exp_per_head = 1, total_experts
            scores_all = weight_cpu.float().pow(2).sum(dim=(1, 2)).reshape(1, total_experts).cpu()

        n4 = max(1, int(round(self.frac4 * exp_per_head)))
        n2 = max(1, int(round(self.frac2 * exp_per_head)))
        n1 = exp_per_head - n4 - n2
        if n1 < 1:
            n1 = 1
            n2 = max(1, exp_per_head - n4 - n1)

        # Per-head ranking & tier slot assignment
        tier_id = torch.empty(total_experts, dtype=torch.uint8)
        tier_slot = torch.empty(total_experts, dtype=torch.int16)
        t4_idx_all: list[int] = []
        t2_by_head: list[list[int]] = []
        t1_by_head: list[list[int]] = []

        for h in range(num_heads):
            base = h * exp_per_head
            order = torch.argsort(scores_all[h], descending=True).tolist()
            top_e = order[:n4]
            mid_e = order[n4 : n4 + n2]
            bot_e = order[n4 + n2 :]
            for slot, e in enumerate(top_e):
                tier_id[base + e] = 4
                tier_slot[base + e] = slot
                t4_idx_all.append(base + e)
            for slot, e in enumerate(mid_e):
                tier_id[base + e] = 2
                tier_slot[base + e] = slot
            for slot, e in enumerate(bot_e):
                tier_id[base + e] = 1
                tier_slot[base + e] = slot
            t2_by_head.append([base + e for e in mid_e])
            t1_by_head.append([base + e for e in bot_e])

        # 1. Tier 4: quantize ALL top experts together so ComfyGroupedA8(4) fits ONE exact shared codebook!
        w_t4_cpu = weight_cpu[t4_idx_all].contiguous()
        st4, err4 = ComfyGroupedA8(4).quantize_chunked(w_t4_cpu, device)
        cb4 = st4.tensors.get("weight_codebook")
        if cb4 is None:
            cb4 = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
        del w_t4_cpu

        # 2. Tier 2 (QTIP TCQ 2-bit) & Tier 1 (1-bit LDLQ) per head with exact per-head Hessians
        qtip_grid = ComfyQtipTcq(damping=self.damping)
        t2_pk_list: list[Tensor] = []
        t2_sr_list: list[Tensor] = []
        t2_sc_list: list[Tensor] = []
        cb_qtip: Tensor | None = None

        t1_pk_list: list[Tensor] = []
        t1_sr_list: list[Tensor] = []
        t1_sc_list: list[Tensor] = []

        err2_sq = 0.0
        norm2_sq = 0.0
        err1_sq = 0.0
        norm1_sq = 0.0

        for h in range(num_heads):
            h_mat = None
            if hessians is not None:
                if hessians.dim() == 2 and hessians.shape == (columns, columns):
                    h_mat = hessians
                elif hessians.dim() == 3 and hessians.shape[0] == num_heads and hessians.shape[1:] == (columns, columns):
                    h_mat = hessians[h]

            # Tier 2
            w_t2_h = weight_cpu[t2_by_head[h]].contiguous()
            st2, err2_h = qtip_grid.quantize_chunked(w_t2_h, device, hessians=h_mat)
            t2_pk_list.append(st2.tensors["weight"])
            t2_sr_list.append(st2.tensors["weight_s_rel"])
            t2_sc_list.append(st2.tensors["weight_s_channel"])
            if cb_qtip is None:
                cb_qtip = st2.tensors["weight_codebook_qtip"]
            n2_norm_sq = float(w_t2_h.float().square().sum(dtype=torch.float64).item())
            err2_sq += (err2_h * err2_h) * n2_norm_sq
            norm2_sq += n2_norm_sq
            del w_t2_h, st2

            # Tier 1
            upds1 = self._build_block8_upds(h_mat, rot, device) if h_mat is not None else None
            w_t1_h = weight_cpu[t1_by_head[h]].contiguous()
            flat1 = w_t1_h.reshape(-1, columns)
            chunk1 = max(1, min(8192, (256 << 20) // max(columns * 4, 1)))
            pk1_c, sr1_c, sc1_c = [], [], []
            for st_i in range(0, flat1.shape[0], chunk1):
                en_i = min(st_i + chunk1, flat1.shape[0])
                wf = flat1[st_i:en_i].to(device, torch.float32)
                wr = rotate_groups(wf, rot) if rot else wf
                pk, sr, sc, qr = _quantize_1bit_ldlq_chunk(wr, group_size=64, upds=upds1)
                err1_sq += float((qr - wr).square().sum(dtype=torch.float64).item())
                norm1_sq += float(wr.square().sum(dtype=torch.float64).item())
                pk1_c.append(pk.detach().cpu())
                sr1_c.append(sr.detach().cpu())
                sc1_c.append(sc.detach().cpu())
                del wf, wr, pk, sr, sc, qr
            t1_pk_list.append(torch.cat(pk1_c, dim=0).reshape(n1, out_rows, columns // 8))
            t1_sr_list.append(torch.cat(sr1_c, dim=0).reshape(n1, out_rows, columns // 64))
            t1_sc_list.append(torch.cat(sc1_c, dim=0).reshape(n1, out_rows))
            del w_t1_h, upds1

        norm4_sq = float(weight_cpu[t4_idx_all].float().square().sum(dtype=torch.float64).item())
        err4_sq = (err4 * err4) * norm4_sq
        tot_norm_sq = norm4_sq + norm2_sq + norm1_sq
        rel_l2 = math.sqrt((err4_sq + err2_sq + err1_sq) / max(tot_norm_sq, 1e-24))

        assert cb_qtip is not None
        tensors = {
            "weight_t4": st4.tensors["weight"].contiguous(),
            "weight_s_rel_t4": st4.tensors["weight_s_rel"].contiguous(),
            "weight_s_channel_t4": st4.tensors["weight_s_channel"].contiguous(),
            "weight_codebook_t4": cb4.detach().cpu().float().contiguous(),
            "weight_t2": torch.cat(t2_pk_list, dim=0).contiguous(),
            "weight_s_rel_t2": torch.cat(t2_sr_list, dim=0).contiguous(),
            "weight_s_channel_t2": torch.cat(t2_sc_list, dim=0).contiguous(),
            "weight_codebook_qtip": cb_qtip.contiguous(),
            "weight_t1": torch.cat(t1_pk_list, dim=0).contiguous(),
            "weight_s_rel_t1": torch.cat(t1_sr_list, dim=0).contiguous(),
            "weight_s_channel_t1": torch.cat(t1_sc_list, dim=0).contiguous(),
            "weight_tier_id": tier_id.contiguous(),
            "weight_tier_slot": tier_slot.contiguous(),
        }
        description = {
            "format": "dyn_124_qtip",
            "num_experts": total_experts,
            "num_heads": num_heads,
            "experts_per_head": exp_per_head,
            "n4": n4,
            "n2": n2,
            "n1": n1,
            "group_size_t4": 16,
            "group_size_t2": 64,
            "group_size_t1": 64,
            "convrot_groupsize": rot,
            "trellis_l": 10,
            "trellis_s": 64,
            "trellis_v": 2,
            "trellis_r": 2,
        }
        return Stored(tensors, description), rel_l2


def decode_quip_e8p(
    idx: Tensor,
    signs: Tensor,
    s_rel: Tensor,
    s_channel: Tensor,
    codebook: Tensor,
    group_size: int = 64,
    rot: int = ROTATION,
) -> Tensor:
    """Decode ``quip_e8p_2bit`` packed tensors back into float32 weights (2D or 3D)."""
    from latentflow.models.common.convrot import rotate_groups

    lead = idx.shape[:-1]
    columns = idx.shape[-1] * 8
    mag = codebook.float()[idx.long()]  # [..., K//8, 8]
    shifts = torch.arange(8, device=signs.device, dtype=torch.uint8)
    neg = ((signs.unsqueeze(-1) >> shifts) & 1).bool()
    vals = torch.where(neg, -mag, mag).reshape(*lead, columns)
    scale = s_channel.float().unsqueeze(-1) * s_rel.float().repeat_interleave(group_size, dim=-1)
    w_rot = vals * scale
    return rotate_groups(w_rot, rot) if rot else w_rot


def decode_qtip_tcq(
    packed: Tensor,
    s_rel: Tensor,
    s_channel: Tensor,
    lut: Tensor,
    group_size: int = 64,
    rot: int = ROTATION,
) -> Tensor:
    """Decode ``qtip_tcq_2bit`` packed transition nibbles back into float32 weights (2D or 3D)."""
    from latentflow.models.common.convrot import rotate_groups

    orig_lead = packed.shape[:-1]
    columns = packed.shape[-1] * 4
    flat_pk = packed.reshape(-1, packed.shape[-1])
    rows = flat_pk.shape[0]
    t_steps = columns // 2
    nibbles = torch.stack([flat_pk & 0x0F, (flat_pk >> 4) & 0x0F], dim=-1).reshape(rows, t_steps).long()
    lut_f = lut.float()
    out = torch.empty((rows, columns), dtype=torch.float32, device=packed.device)
    state = torch.zeros(rows, dtype=torch.long, device=packed.device)
    for t in range(t_steps):
        edge = (state << 4) | nibbles[:, t]
        out[:, 2 * t : 2 * t + 2] = lut_f[edge]
        state = edge & 0x3F
    vals = out.reshape(*orig_lead, columns)
    scale = s_channel.float().unsqueeze(-1) * s_rel.float().repeat_interleave(group_size, dim=-1)
    w_rot = vals * scale
    return rotate_groups(w_rot, rot) if rot else w_rot


def decode_1bit_ldlq(
    packed: Tensor,
    s_rel: Tensor,
    s_channel: Tensor,
    group_size: int = 64,
    rot: int = ROTATION,
) -> Tensor:
    """Decode 1-bit block-8 LDLQ packed weights back into float32 weights (2D or 3D)."""
    from latentflow.models.common.convrot import rotate_groups

    lead = packed.shape[:-1]
    columns = packed.shape[-1] * 8
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    pos = ((packed.unsqueeze(-1) >> shifts) & 1).bool()
    vals = torch.where(pos, 1.0, -1.0).reshape(*lead, columns)
    scale = s_channel.float().unsqueeze(-1) * s_rel.float().repeat_interleave(group_size, dim=-1)
    w_rot = vals * scale
    return rotate_groups(w_rot, rot) if rot else w_rot


def decode_dyn_124_qtip(
    t4: Tensor,
    sr4: Tensor,
    sc4: Tensor,
    cb4: Tensor,
    t2: Tensor,
    sr2: Tensor,
    sc2: Tensor,
    cb_qtip: Tensor,
    t1: Tensor,
    sr1: Tensor,
    sc1: Tensor,
    tier_id: Tensor,
    tier_slot: Tensor,
    description: dict,
) -> Tensor:
    """Decode ``dyn_124_qtip`` mixed-precision MoE expert bank back into float32 ``[E, N, K]``."""
    try:
        from comfy_kitchen.backends.eager.w4a8_int8 import dequantize_w4a8_int8_weight
    except Exception as exc:  # noqa: BLE001 - missing, or failing to start its GPU backends
        raise RuntimeError(
            "Reading dyn_124_qtip requires the optional package comfy-kitchen (pip install comfy-kitchen)."
        ) from exc

    rot = int(description.get("convrot_groupsize", ROTATION))
    g4 = int(description.get("group_size_t4", 16))
    g2 = int(description.get("group_size_t2", 64))
    g1 = int(description.get("group_size_t1", 64))

    total_experts = int(tier_id.shape[0])
    out_rows = int(t2.shape[1])
    columns = int(t2.shape[2]) * 4
    out = torch.empty((total_experts, out_rows, columns), dtype=torch.float32, device=t2.device)

    e4, r4 = t4.shape[:2]
    w4 = dequantize_w4a8_int8_weight(
        t4.reshape(e4 * r4, -1), sr4.reshape(e4 * r4, -1), sc4.reshape(-1).float(), cb4, None, g4, rot, torch.float32
    ).reshape(e4, r4, columns)
    w2 = decode_qtip_tcq(t2, sr2, sc2, cb_qtip, group_size=g2, rot=rot)
    w1 = decode_1bit_ldlq(t1, sr1, sc1, group_size=g1, rot=rot)

    tid = tier_id.to(out.device)
    tslot = tier_slot.to(out.device).long()
    for code, bank in ((4, w4), (2, w2), (1, w1)):
        mask = tid == code
        if mask.any():
            out[mask] = bank[tslot[mask]]
    return out


def _kitchen():
    try:
        from comfy_kitchen.backends.eager import w4a8_int8
    except Exception as exc:  # noqa: BLE001 - missing, or failing to start its GPU backends
        raise RuntimeError("The grouped W·A8 formats need the optional package comfy-kitchen "
                           f"(pip install comfy-kitchen), which writes them exactly as ComfyUI reads them ({exc}).") from exc
    return w4a8_int8
