"""Pre-quantized ComfyUI W4A8 ConvRot linear layers and zero-copy dual single/sharded safetensors reader.

Pure PyTorch with optional ``comfy_kitchen`` CUDA acceleration when available. Never imports
``diffusers``, ``peft``, or ``transformers``.

Mathematical identity for ConvRot (symmetric orthogonal Hadamard ``H``):
    ``x @ W.T == (x @ H) @ W_rot.T``
So during both forward and backward passes we rotate the small activations and never materialize
the full rotated BF16 weight matrix unless needed.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
import threading
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.common.convrot import rotate_groups

_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "F32": (torch.float32, 4),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
}

_UNIFORM_LEVELS = {3: 3, 5: 15, 6: 31}
BITS_BY_FORMAT = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}


# ---------------------------------------------------------------------------
# Zero-copy dual single-file + sharded safetensors reader (Linux & Windows)
# ---------------------------------------------------------------------------


class _SingleSafetensors:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd = os.open(str(self.path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        self._io_lock = threading.Lock()
        self._mm: mmap.mmap | None = None
        try:
            length_bytes = self._pread_bytes(0, 8)
            if len(length_bytes) != 8:
                raise RuntimeError(f"Invalid safetensors header in {self.path}")
            header_len = struct.unpack("<Q", length_bytes)[0]
            raw_header = json.loads(self._pread_bytes(8, header_len))
            try:
                if hasattr(mmap, "MAP_PRIVATE") and hasattr(mmap, "PROT_READ"):
                    self._mm = mmap.mmap(self._fd, 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)
                else:
                    self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
            except OSError:
                self._mm = None
        except Exception:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            os.close(self._fd)
            raise
        self.data_start = 8 + header_len
        self.metadata: dict[str, str] = raw_header.pop("__metadata__", {}) or {}
        self.header: dict[str, dict] = raw_header

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def _pread_bytes(self, offset: int, nbytes: int) -> bytes:
        if nbytes == 0:
            return b""
        chunks: list[bytes] = []
        remaining = nbytes
        pos = offset
        has_pread = hasattr(os, "pread")
        while remaining > 0:
            size = min(remaining, 64 << 20)
            if has_pread:
                chunk = os.pread(self._fd, size, pos)
            else:
                with self._io_lock:
                    os.lseek(self._fd, pos, os.SEEK_SET)
                    chunk = os.read(self._fd, size)
            if not chunk:
                raise RuntimeError(f"Unexpected EOF reading {self.path} at {pos}")
            chunks.append(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def _read_into_cpu(self, offset: int, nbytes: int, dst_u8: Tensor) -> None:
        mv = memoryview(dst_u8.numpy())
        done = 0
        has_preadv = hasattr(os, "preadv")
        has_pread = hasattr(os, "pread")
        while done < nbytes:
            end = min(done + (64 << 20), nbytes)
            if has_preadv:
                n = os.preadv(self._fd, [mv[done:end]], offset + done)
            elif has_pread:
                chunk = os.pread(self._fd, end - done, offset + done)
                n = len(chunk)
                if n > 0:
                    mv[done : done + n] = chunk
            else:
                with self._io_lock:
                    os.lseek(self._fd, offset + done, os.SEEK_SET)
                    chunk = os.read(self._fd, end - done)
                n = len(chunk)
                if n > 0:
                    mv[done : done + n] = chunk
            if n <= 0:
                raise RuntimeError(f"Unexpected EOF reading {self.path} at {offset + done}")
            done += n

    def _read_region(
        self,
        offset: int,
        nbytes: int,
        dtype: torch.dtype,
        elem_size: int,
        shape: list[int],
        device: torch.device | str,
        out: Tensor | None = None,
    ) -> Tensor:
        if nbytes == 0:
            return out if out is not None else torch.empty(shape, dtype=dtype, device=device)
        is_cpu = str(device) == "cpu"
        if out is not None:
            if self._mm is not None:
                count = nbytes // elem_size
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    src = torch.frombuffer(self._mm, dtype=dtype, count=count, offset=offset).reshape(shape)
                out.copy_(src)
                return out
            out_u8 = out.view(-1).view(torch.uint8)[:nbytes]
            self._read_into_cpu(offset, nbytes, out_u8)
            return out
        if self._mm is not None:
            count = nbytes // elem_size
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                t = torch.frombuffer(self._mm, dtype=dtype, count=count, offset=offset).reshape(shape)
            return t if is_cpu else t.to(device)
        raw = torch.empty(nbytes, dtype=torch.uint8)
        self._read_into_cpu(offset, nbytes, raw)
        t = raw.view(dtype).reshape(shape)
        return t if is_cpu else t.to(device)

    def read_tensor(self, name: str, device: torch.device | str = "cpu") -> Tensor:
        info = self.header[name]
        dtype, elem_size = _DTYPE_MAP[info["dtype"]]
        begin, end = info["data_offsets"]
        return self._read_region(
            self.data_start + begin, end - begin, dtype, elem_size, list(info["shape"]), device
        )

    def read_slice0_range(
        self, name: str, start: int, end: int, device: torch.device | str = "cpu", out: Tensor | None = None
    ) -> Tensor:
        info = self.header[name]
        dtype, elem_size = _DTYPE_MAP[info["dtype"]]
        shape = list(info["shape"])
        if start < 0 or end < start or end > shape[0]:
            raise IndexError(f"Range [{start}:{end}] out of bounds for {name} shape {shape}")
        row_elems = math.prod(shape[1:]) if len(shape) > 1 else 1
        row_bytes = row_elems * elem_size
        offset = self.data_start + info["data_offsets"][0] + start * row_bytes
        nbytes = (end - start) * row_bytes
        return self._read_region(offset, nbytes, dtype, elem_size, [end - start, *shape[1:]], device, out=out)


class PreadSafetensors:
    """Unified zero-copy reader for either a single ``.safetensors`` file or a sharded directory."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._shards: dict[str, _SingleSafetensors] = {}
        self._weight_map: dict[str, str] = {}
        self._keys: list[str] = []
        self._header_cache: dict[str, dict] = {}
        self._single: _SingleSafetensors | None = None
        self._is_sharded = False
        self.metadata: dict[str, str] = {}
        self._open_lock = threading.Lock()

        index_path: Path | None = None
        if self.path.is_dir():
            cand = self.path / "model.safetensors.index.json"
            if not cand.is_file():
                raise FileNotFoundError(f"No model.safetensors.index.json in directory: {self.path}")
            index_path = cand
        elif self.path.name.endswith(".index.json"):
            index_path = self.path

        if index_path is not None:
            self._is_sharded = True
            self._shard_dir = index_path.parent
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            self.metadata = index_data.get("metadata", {}) or {}
            wmap = index_data.get("weight_map")
            if not isinstance(wmap, dict) or not wmap:
                raise RuntimeError(f"Invalid weight_map in {index_path}")
            self._weight_map = wmap
            self._keys = list(wmap.keys())
        else:
            self._single = _SingleSafetensors(self.path)
            self.metadata = self._single.metadata
            self._header_cache = self._single.header
            self._keys = list(self._single.header.keys())

    def _get_shard(self, name: str) -> _SingleSafetensors:
        if not self._is_sharded:
            assert self._single is not None
            return self._single
        fname = self._weight_map[name]
        shard = self._shards.get(fname)
        if shard is None:
            with self._open_lock:
                shard = self._shards.get(fname)
                if shard is None:
                    shard = _SingleSafetensors(self._shard_dir / fname)
                    self._shards[fname] = shard
        return shard

    def close(self) -> None:
        if self._single is not None:
            self._single.close()
            self._single = None
        with self._open_lock:
            for shard in self._shards.values():
                shard.close()
            self._shards.clear()

    def __enter__(self) -> "PreadSafetensors":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def keys(self) -> list[str]:
        return list(self._keys)

    def __contains__(self, key: str) -> bool:
        return key in (self._weight_map if self._is_sharded else self._header_cache)

    def tensor_info(self, name: str) -> dict:
        if not self._is_sharded:
            return self._header_cache[name]
        return self._get_shard(name).header[name]

    def read_tensor(self, name: str, device: torch.device | str = "cpu") -> Tensor:
        return self._get_shard(name).read_tensor(name, device)

    def read_slice0_range(
        self, name: str, start: int, end: int, device: torch.device | str = "cpu", out: Tensor | None = None
    ) -> Tensor:
        return self._get_shard(name).read_slice0_range(name, start, end, device=device, out=out)

    def read_quant_marker(self, prefix: str) -> dict | None:
        key = f"{prefix}.comfy_quant"
        if key not in self:
            return None
        return json.loads(bytes(self.read_tensor(key, "cpu").tolist()))


# ---------------------------------------------------------------------------
# Pure-PyTorch W4A8 unpack + autograd linear layer (LoRA-wrappable nn.Linear)
# ---------------------------------------------------------------------------


def _unplane(packed: Tensor, n: int, k: int, width: int) -> Tensor:
    shifts = torch.arange(0, 8, width, device=packed.device, dtype=torch.int32)
    return (packed.unsqueeze(-1) >> shifts).bitwise_and_((1 << width) - 1).reshape(n, k)


def _unpack_codes(qdata: Tensor, k: int, bits: int) -> Tensor:
    n = qdata.shape[0]
    packed = qdata.view(torch.uint8).to(torch.int32)
    if bits == 3:
        return _unplane(packed[:, : k // 4], n, k, 2) | (_unplane(packed[:, k // 4 :], n, k, 1) << 2)
    codes = _unplane(packed[:, : k // 2], n, k, 4)
    if bits == 5:
        codes |= _unplane(packed[:, k // 2 :], n, k, 1) << 4
    elif bits == 6:
        codes |= _unplane(packed[:, k // 2 :], n, k, 2) << 4
    return codes


def dequantize_w4a8_rotated(
    qdata: Tensor,
    s_rel: Tensor,
    s_channel: Tensor,
    codebook: Tensor | None,
    group_size: int = 16,
    bits: int = 4,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Bit-exact pure-PyTorch W·A8 unpack returning ``[*, N, K]`` in the rotated basis."""
    orig_leading = qdata.shape[:-1]
    n_groups = s_rel.shape[-1]
    k_cols = n_groups * group_size
    q_flat = qdata.reshape(-1, qdata.shape[-1])
    sr_flat = s_rel.reshape(-1, n_groups)
    sc_flat = s_channel.reshape(-1)
    n_rows = q_flat.shape[0]

    codes = _unpack_codes(q_flat, k_cols, bits)
    if bits in _UNIFORM_LEVELS:
        top = _UNIFORM_LEVELS[bits]
        table = torch.arange(-top, top + 1, device=q_flat.device, dtype=torch.float32)
        codes = codes - 1
    else:
        if codebook is None:
            raise ValueError(f"Non-uniform {bits}-bit W4A8 tensor requires a codebook.")
        table = codebook.to(device=q_flat.device, dtype=torch.float32)

    levels = (table.view(1, 1, -1) * sr_flat.float().unsqueeze(-1)).round_().clamp_(-127, 127)
    vals = torch.gather(levels, -1, codes.reshape(n_rows, n_groups, group_size).long()).reshape(n_rows, k_cols)
    out = (vals * sc_flat.float().unsqueeze(-1)).to(out_dtype)
    return out.reshape(*orig_leading, k_cols)


def _try_ck_w4a8_linear(
    x: Tensor, qdata: Tensor, s_rel: Tensor, s_channel: Tensor, codebook: Tensor | None,
    group_size: int, convrot_groupsize: int, bits: int,
) -> Tensor | None:
    if bits != 4 or not x.is_cuda:
        return None
    try:
        import comfy_kitchen as ck  # type: ignore

        cb = codebook.float() if codebook is not None else None
        return ck.w4a8_int8_linear(
            x.reshape(-1, x.shape[-1]).to(torch.bfloat16), qdata, s_rel, s_channel, codebook=cb,
            group_size=group_size, convrot_groupsize=convrot_groupsize, out_dtype=x.dtype,
        ).reshape(*x.shape[:-1], qdata.shape[0])
    except Exception:
        return None


class _FrozenW4A8(torch.autograd.Function):
    """Memory-minimal autograd wrapper: never keeps unpacked BF16 weights alive across backward."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        qdata: Tensor,
        s_rel: Tensor,
        s_channel: Tensor,
        codebook: Tensor | None,
        group_size: int,
        convrot_groupsize: int,
        bits: int,
    ) -> Tensor:
        ctx.save_for_backward(qdata, s_rel, s_channel, codebook if codebook is not None else torch.empty(0, device=x.device))
        ctx.has_cb = codebook is not None
        ctx.group_size = group_size
        ctx.convrot_groupsize = convrot_groupsize
        ctx.bits = bits

        ck_out = _try_ck_w4a8_linear(x, qdata, s_rel, s_channel, codebook, group_size, convrot_groupsize, bits)
        if ck_out is not None:
            return ck_out

        x_rot = rotate_groups(x.float(), convrot_groupsize).to(x.dtype) if convrot_groupsize else x
        w_rot = dequantize_w4a8_rotated(qdata, s_rel, s_channel, codebook, group_size=group_size, bits=bits, out_dtype=x.dtype)
        return F.linear(x_rot, w_rot)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        qdata, s_rel, s_channel, cb_saved = ctx.saved_tensors
        codebook = cb_saved if ctx.has_cb else None
        w_rot = dequantize_w4a8_rotated(
            qdata, s_rel, s_channel, codebook,
            group_size=ctx.group_size, bits=ctx.bits, out_dtype=grad_out.dtype,
        )
        grad_rot = grad_out @ w_rot
        grad_x = rotate_groups(grad_rot.float(), ctx.convrot_groupsize).to(grad_out.dtype) if ctx.convrot_groupsize else grad_rot
        return grad_x, None, None, None, None, None, None, None


class W4A8ConvRotLinear(nn.Linear):
    """Frozen ``nn.Linear`` backed by packed ComfyUI W4A8 ConvRot buffers (LoRA-wrappable)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = 16,
        convrot_groupsize: int = 256,
        bits: int = 4,
    ) -> None:
        nn.Module.__init__(self)
        if convrot_groupsize and in_features % convrot_groupsize:
            raise ValueError(f"{in_features} inputs cannot be split into rotation groups of {convrot_groupsize}.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.convrot_groupsize = int(convrot_groupsize)
        self.bits = int(bits)
        packed_cols = (self.in_features * self.bits + 7) // 8
        n_groups = self.in_features // self.group_size

        self.register_buffer("qdata", torch.empty(out_features, packed_cols, dtype=torch.int8))
        self.register_buffer("s_rel", torch.empty(out_features, n_groups, dtype=torch.float8_e4m3fn))
        self.register_buffer("s_channel", torch.empty(out_features, dtype=torch.float32))
        self.register_buffer("codebook", torch.empty(1 << self.bits, dtype=torch.float32) if self.bits not in _UNIFORM_LEVELS else None)
        self.register_parameter("bias", nn.Parameter(torch.empty(out_features), requires_grad=False) if bias else None)

    def set_packed(
        self,
        qdata: Tensor,
        s_rel: Tensor,
        s_channel: Tensor,
        codebook: Tensor | None = None,
        bias: Tensor | None = None,
    ) -> None:
        self._buffers["qdata"] = qdata
        self._buffers["s_rel"] = s_rel
        self._buffers["s_channel"] = s_channel
        self._buffers["codebook"] = codebook.float() if codebook is not None else None
        if bias is not None:
            self._parameters["bias"] = nn.Parameter(bias, requires_grad=False)

    def clear_to_meta(self) -> None:
        for name in ("qdata", "s_rel", "s_channel", "codebook"):
            buf = self._buffers.get(name)
            if buf is not None and buf.device.type != "meta":
                self._buffers[name] = torch.empty(buf.shape, dtype=buf.dtype, device="meta")
        if self._parameters.get("bias") is not None and self._parameters["bias"].device.type != "meta":
            b = self._parameters["bias"]
            self._parameters["bias"] = nn.Parameter(torch.empty(b.shape, dtype=b.dtype, device="meta"), requires_grad=False)

    @property
    def weight(self) -> Tensor:
        """Materialize full BF16 weight in original basis (for diagnostics / compatibility)."""
        w_rot = dequantize_w4a8_rotated(
            self.qdata, self.s_rel, self.s_channel, self.codebook,
            group_size=self.group_size, bits=self.bits, out_dtype=torch.float32,
        )
        return (rotate_groups(w_rot, self.convrot_groupsize) if self.convrot_groupsize else w_rot).to(torch.bfloat16)

    def forward(self, x: Tensor) -> Tensor:
        out = _FrozenW4A8.apply(
            x, self.qdata, self.s_rel, self.s_channel, self.codebook,
            self.group_size, self.convrot_groupsize, self.bits,
        )
        return out if self.bias is None else out + self.bias.to(out.dtype)
