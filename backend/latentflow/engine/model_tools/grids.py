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


def _kitchen():
    try:
        from comfy_kitchen.backends.eager import w4a8_int8
    except Exception as exc:  # noqa: BLE001 - missing, or failing to start its GPU backends
        raise RuntimeError("The grouped W·A8 formats need the optional package comfy-kitchen "
                           f"(pip install comfy-kitchen), which writes them exactly as ComfyUI reads them ({exc}).") from exc
    return w4a8_int8
