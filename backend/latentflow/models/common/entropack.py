"""Generic EntroPack (E8 + tile-rANS) reader & frozen autograd layers for LatentFlow training.

Supports both sharded (``model.safetensors.index.json``) and unified single-file
``.safetensors`` checkpoints in ``magi2_entropack_v1`` / ``magi2_entropack_v2`` /
``entropack_v1`` format. Lazy-imports ``entropack`` so users on W4A8/QTIP/BF16
never need ``cupy`` or ``entropack`` installed.
"""

from __future__ import annotations

import json
import os
import struct
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_SUPPORTED_FORMATS = ("magi2_entropack_v1", "magi2_entropack_v2", "entropack_v1")

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any], dict[str, Any]]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    meta_raw = hdr.pop("__metadata__", {}) or {}
    return 8 + hdr_len, hdr, meta_raw


def is_entropack_path(path: str | Path) -> bool:
    """Return True if ``path`` is a sharded EntroPack directory or unified ``.safetensors`` file."""
    p = Path(path)
    if p.is_file() and p.suffix == ".safetensors":
        try:
            _, _, meta_raw = _read_safetensors_header(p)
            return meta_raw.get("entropack_format") in _SUPPORTED_FORMATS
        except Exception:
            return False
    idx = p / "model.safetensors.index.json"
    if not idx.is_file():
        return False
    try:
        meta = json.loads(idx.read_text(encoding="utf-8")).get("metadata", {})
        return meta.get("format") in _SUPPORTED_FORMATS
    except Exception:
        return False


def _patch_entropack_device_caps() -> None:
    """Compat shim for PyTorch < 2.10 where _CudaDeviceProperties lacks max_threads_per_block."""
    try:
        from entropack.backends.cuda import device as ep_dev  # type: ignore
    except Exception:
        return
    if getattr(ep_dev.caps, "_lf_patched", False):
        return
    _orig_caps = ep_dev.caps

    def _safe_caps(index: int | None = None):
        if index is None:
            index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        if hasattr(props, "max_threads_per_block"):
            return _orig_caps(index)
        max_tpb = 1024
        try:
            import cupy  # type: ignore

            max_tpb = int(cupy.cuda.Device(index).attributes.get("MaxThreadsPerBlock", 1024))
        except Exception:
            pass
        return ep_dev.DeviceCaps(
            index=index,
            name=props.name,
            compute_capability=(props.major, props.minor),
            total_memory=props.total_memory,
            sm_count=props.multi_processor_count,
            max_threads_per_block=max_tpb,
            warp_size=32,
        )

    _safe_caps._lf_patched = True  # type: ignore[attr-defined]
    ep_dev.caps = _safe_caps


def _import_entropack():
    try:
        import entropack as ep  # type: ignore

        _patch_entropack_device_caps()
        return ep
    except ImportError as exc:
        cuda_ver = getattr(torch.version, "cuda", None) or ""
        cupy_pkg = '"cupy-cuda13x>=14"' if str(cuda_ver).startswith("13") else '"cupy-cuda12x<14"'
        raise ImportError(
            "EntroPack training requires the optional `entropack` package. Install safely without modifying torch:\n"
            f'  pip install "numpy>=1.23" "dahuffman>=0.4" {cupy_pkg}\n'
            "  pip install --no-deps entropack"
        ) from exc


class EntroPackSlabReader:
    """Cross-platform reader for sharded or single-file EntroPack checkpoints."""

    def __init__(
        self,
        model_path: str | Path,
        device: torch.device,
        ram_cache_gb: float = 0.0,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.device = torch.device(device)
        self.ram_cache_bytes = int(max(0.0, ram_cache_gb) * (1024**3))
        self.is_single_file = self.model_path.is_file()

        if self.is_single_file:
            _, hdr, raw_meta = _read_safetensors_header(self.model_path)
            self.meta: dict[str, Any] = {
                "format": raw_meta.get("entropack_format", "magi2_entropack_v1"),
                "target_bpp": float(raw_meta.get("target_bpp", 2.3)),
                "non_moe_bpp": float(raw_meta.get("non_moe_bpp", 6.0)),
                "chunk_experts": int(raw_meta.get("chunk_experts", 64)),
                "total_comp_bytes": self.model_path.stat().st_size,
            }
            self.weight_map: dict[str, str] = {k: self.model_path.name for k in hdr}
            self._base_dir = self.model_path.parent
        else:
            idx_obj = json.loads((self.model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.meta = dict(idx_obj.get("metadata", {}))
            if self.meta.get("format") not in _SUPPORTED_FORMATS:
                raise ValueError(f"Not an EntroPack index: {self.model_path}")
            self.weight_map = dict(idx_obj["weight_map"])
            self._base_dir = self.model_path

        self.chunk_experts = int(self.meta.get("chunk_experts", 64))
        self.target_bpp = float(self.meta.get("target_bpp", 2.3))
        self.non_moe_bpp = float(self.meta.get("non_moe_bpp", 6.0))
        raw_psb = self.meta.get("per_shard_bpp") or {}
        self.per_shard_bpp: dict[str, float] = {str(k): float(v) for k, v in raw_psb.items()}

        self._ep = _import_entropack()
        self._moe_cfg = self._ep.EntroPackLossyConfig(target_bpp=self.target_bpp)
        self._non_moe_cfg = self._ep.EntroPackLossyConfig(target_bpp=self.non_moe_bpp)
        self._bpp_cfgs: dict[float, Any] = {
            self.target_bpp: self._moe_cfg,
            self.non_moe_bpp: self._non_moe_cfg,
        }

        self._lock = threading.Lock()
        self._fds: dict[str, int] = {}
        self._fd_locks: dict[str, threading.Lock] = {}
        self._shard_hdr: dict[str, tuple[int, dict[str, Any]]] = {}
        self._ram_cache: OrderedDict[str, Tensor] = OrderedDict()
        self._ram_used = 0
        self._ep_meta_cache: dict[str, tuple[dict[str, Any], int, tuple[int, ...], torch.dtype]] = {}
        try:
            from entropack.compression import compressed_tensor as _ep_ct  # type: ignore

            self._ct_parse_fn = _ep_ct._parse_quant_state
            self._ct_views_fn = _ep_ct._views
            self._ct_parse_dtype_fn = _ep_ct._parse_dtype
        except Exception:
            self._ct_parse_fn = None
            self._ct_views_fn = None
            self._ct_parse_dtype_fn = None

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def __contains__(self, key: str) -> bool:
        return key in self.weight_map

    def close(self) -> None:
        with self._lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()
            self._fd_locks.clear()
            self._shard_hdr.clear()
            self._ram_cache.clear()
            self._ram_used = 0
            self._ep_meta_cache.clear()

    def _open_shard(self, shard_name: str) -> tuple[int, int, dict[str, Any]]:
        with self._lock:
            fd = self._fds.get(shard_name)
            if fd is None:
                path = self._base_dir / shard_name
                if shard_name not in self._shard_hdr:
                    dstart, hdr, _ = _read_safetensors_header(path)
                    self._shard_hdr[shard_name] = (dstart, hdr)
                fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
                self._fds[shard_name] = fd
                self._fd_locks[shard_name] = threading.Lock()
            dstart, hdr = self._shard_hdr[shard_name]
        return fd, dstart, hdr

    def _read_at(self, shard_name: str, fd: int, length: int, offset: int) -> bytes:
        if hasattr(os, "pread"):
            return os.pread(fd, length, offset)
        flk = self._fd_locks.setdefault(shard_name, threading.Lock())
        with flk:
            os.lseek(fd, offset, os.SEEK_SET)
            return os.read(fd, length)

    def read_raw_cpu(self, key: str) -> Tensor:
        with self._lock:
            cached = self._ram_cache.get(key)
            if cached is not None:
                self._ram_cache.move_to_end(key)
                return cached
        shard_name = self.weight_map[key]
        fd, dstart, hdr = self._open_shard(shard_name)
        info = hdr[key]
        s0, s1 = info["data_offsets"]
        nbytes = s1 - s0
        dtype = _SAFETENSORS_DTYPES[info["dtype"]]
        shape = info["shape"]
        if nbytes == 0:
            return torch.empty(shape, dtype=dtype)
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        done = 0
        while done < nbytes:
            chunk = self._read_at(shard_name, fd, nbytes - done, dstart + s0 + done)
            if not chunk:
                raise EOFError(f"Short read on {shard_name}:{key}")
            mv[done : done + len(chunk)] = chunk
            done += len(chunk)
        t = torch.frombuffer(buf, dtype=dtype).view(*shape)
        if self.ram_cache_bytes > 0 and nbytes <= self.ram_cache_bytes:
            with self._lock:
                while self._ram_used + nbytes > self.ram_cache_bytes and self._ram_cache:
                    _, old = self._ram_cache.popitem(last=False)
                    self._ram_used -= old.numel() * old.element_size()
                self._ram_cache[key] = t
                self._ram_used += nbytes
        return t

    def _cfg_for_key(self, key: str, is_non_moe: bool) -> Any:
        if is_non_moe:
            return self._non_moe_cfg
        shard = self.weight_map.get(key)
        bpp = self.per_shard_bpp.get(shard) if shard is not None else None
        if bpp is None:
            return self._moe_cfg
        cfg = self._bpp_cfgs.get(bpp)
        if cfg is None:
            cfg = self._ep.EntroPackLossyConfig(target_bpp=bpp)
            self._bpp_cfgs[bpp] = cfg
        return cfg

    def decompress_blob(self, key: str, blob_cpu: Tensor, device: torch.device, is_non_moe: bool = False) -> Tensor:
        """Transfer one compressed uint8 slab to ``device`` and decode on GPU (zero D2H JSON stall)."""
        if key not in self._ep_meta_cache and self._ct_parse_fn is not None and self._ct_parse_dtype_fn is not None:
            try:
                meta, off = self._ct_parse_fn(blob_cpu)
                self._ep_meta_cache[key] = (meta, off, tuple(meta["shape"]), self._ct_parse_dtype_fn(meta["dtype"]))
            except Exception:
                pass
        blob_dev = blob_cpu.to(device, non_blocking=True)
        parsed = self._ep_meta_cache.get(key)
        if parsed is not None and self._ct_views_fn is not None:
            meta, off, shape, dt = parsed
            ct = torch.Tensor._make_wrapper_subclass(
                self._ep.CompressedTensor, shape, dtype=dt, device=blob_dev.device, requires_grad=False
            )
            ct.entropack_quant_state = blob_dev
            ct.header = meta["header"]
            ct.encoded_dtype = dt
            ct.buffers = self._ct_views_fn(blob_dev, meta, off)
            ct.validate()
        else:
            ct = self._ep.CompressedTensor.from_state_dict({"entropack_quant_state": blob_dev})
        return self._ep.decompress(ct, self._cfg_for_key(key, is_non_moe=is_non_moe))

    def load_slab_tensor(self, slab_key: str, device: torch.device, is_non_moe: bool = False) -> Tensor:
        return self.decompress_blob(slab_key, self.read_raw_cpu(slab_key), device, is_non_moe=is_non_moe)


class _FrozenEntroPackLinearFn(torch.autograd.Function):
    """Differentiable frozen EntroPack linear (keeps only compressed uint8 blob in autograd ctx)."""

    @staticmethod
    def forward(ctx, x: Tensor, reader: EntroPackSlabReader, slab_key: str, r0: int | None, r1: int | None, bias: Tensor | None) -> Tensor:
        w = reader.load_slab_tensor(slab_key, x.device, is_non_moe=True)
        if r0 is not None and r1 is not None:
            w = w[r0:r1]
        y = F.linear(x, w.to(x.dtype), None if bias is None else bias.to(x.dtype))
        ctx.reader = reader
        ctx.slab_key = slab_key
        ctx.r0 = r0
        ctx.r1 = r1
        ctx.has_bias = bias is not None
        ctx.in_dtype = x.dtype
        ctx.device = x.device
        ctx.save_for_backward()
        return y

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        w = ctx.reader.load_slab_tensor(ctx.slab_key, ctx.device, is_non_moe=True)
        if ctx.r0 is not None and ctx.r1 is not None:
            w = w[ctx.r0 : ctx.r1]
        grad_x = (grad_out.to(w.dtype) @ w).to(ctx.in_dtype)
        return grad_x, None, None, None, None, None


class EntroPackLinear(nn.Module):
    """Drop-in frozen ``nn.Linear`` replacement backed by one compressed EntroPack slab."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(0, dtype=torch.bfloat16, device="meta"), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16, device="meta"), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self._ep_reader: EntroPackSlabReader | None = None
        self._slab_key: str | None = None
        self._r0: int | None = None
        self._r1: int | None = None

    def set_slab(
        self,
        reader: EntroPackSlabReader,
        slab_key: str,
        r0: int | None = None,
        r1: int | None = None,
        bias: Tensor | None = None,
    ) -> None:
        self._ep_reader = reader
        self._slab_key = slab_key
        self._r0 = r0
        self._r1 = r1
        if bias is not None and self.bias is not None:
            self.bias = nn.Parameter(bias.detach(), requires_grad=False)

    def clear_to_meta(self) -> None:
        self._ep_reader = None
        self._slab_key = None
        self._r0 = None
        self._r1 = None

    def forward(self, x: Tensor) -> Tensor:
        if self._ep_reader is None or self._slab_key is None:
            raise RuntimeError("EntroPackLinear forward called without an attached slab.")
        if x.requires_grad:
            return _FrozenEntroPackLinearFn.apply(x, self._ep_reader, self._slab_key, self._r0, self._r1, self.bias)
        w = self._ep_reader.load_slab_tensor(self._slab_key, x.device, is_non_moe=True)
        if self._r0 is not None and self._r1 is not None:
            w = w[self._r0 : self._r1]
        return F.linear(x, w.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


class FrozenEntroPackMoEExpertFn(torch.autograd.Function):
    """Differentiable wrt routed ``rows`` without storing unpacked BF16 expert weights in VRAM."""

    @staticmethod
    def forward(ctx, rows: Tensor, w_gu_bf16: Tensor, w_dn_bf16: Tensor, swiglu_fn, gu_key: str, dn_key: str, local_e: int, chunk_experts: int, d_expert: int, d_head: int, reader: EntroPackSlabReader) -> Tensor:
        gu = F.linear(rows, w_gu_bf16.to(rows.dtype))
        h = swiglu_fn(gu)
        out = F.linear(h, w_dn_bf16.to(h.dtype))
        ctx.save_for_backward(rows)
        ctx.swiglu_fn = swiglu_fn
        ctx.gu_key = gu_key
        ctx.dn_key = dn_key
        ctx.local_e = local_e
        ctx.chunk_experts = chunk_experts
        ctx.d_expert = d_expert
        ctx.d_head = d_head
        ctx.reader = reader
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (rows,) = ctx.saved_tensors
        w_gu = ctx.reader.load_slab_tensor(ctx.gu_key, rows.device, is_non_moe=False).reshape(
            ctx.chunk_experts, 2 * ctx.d_expert, ctx.d_head
        )[ctx.local_e]
        w_dn = ctx.reader.load_slab_tensor(ctx.dn_key, rows.device, is_non_moe=False).reshape(
            ctx.chunk_experts, ctx.d_head, ctx.d_expert
        )[ctx.local_e]
        with torch.enable_grad():
            r_req = rows.detach().requires_grad_(True)
            h = ctx.swiglu_fn(F.linear(r_req, w_gu.to(r_req.dtype)))
            out = F.linear(h, w_dn.to(h.dtype))
            (grad_rows,) = torch.autograd.grad(out, r_req, grad_out)
        return (grad_rows,) + (None,) * 10
