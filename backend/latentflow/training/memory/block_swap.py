"""DynamicVRAM block swapping & layer streaming: frozen weights of offloaded transformer blocks wait in
pinned system RAM and visit the GPU only while their block runs, with asynchronous CUDA-stream prefetch
overlapping H2D PCIe copies of block ``i + 1`` with GPU compute of block ``i``."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterable, Iterator

import torch
from torch import nn
from torch.func import functional_call


def move_frozen(module: nn.Module, device: torch.device) -> None:
    for parameter in module.parameters():
        if not parameter.requires_grad:
            parameter.data = parameter.data.to(device, non_blocking=True)
    for owner in module.modules():
        for name, buffer in owner._buffers.items():
            if buffer is not None:
                owner._buffers[name] = buffer.to(device, non_blocking=True)


def pin(module: nn.Module) -> None:
    """Page-locked system memory makes the copies to the GPU faster (and asynchronous)."""
    for parameter in module.parameters():
        if not parameter.requires_grad and parameter.device.type == "cpu":
            parameter.data = parameter.data.pin_memory()
    for owner in module.modules():
        for name, buffer in owner._buffers.items():
            if buffer is not None and buffer.device.type == "cpu":
                owner._buffers[name] = buffer.pin_memory()


@contextmanager
def stream_module(module: nn.Module, device: torch.device) -> Iterator[nn.Module]:
    """DynamicVRAM single-module streaming: temporarily move a CPU module's parameters/buffers to ``device``
    for inference (e.g. giant text encoders / Plato's Key donors on 8–16 GB GPUs) and restore them on exit."""
    if device.type != "cuda":
        yield module
        return
    saved_params: list[tuple[nn.Module, str, nn.Parameter, torch.Tensor]] = []
    saved_buffers: list[tuple[nn.Module, str, torch.Tensor]] = []
    try:
        for owner in module.modules():
            for name, p in list(owner._parameters.items()):
                if p is not None and p.device != device:
                    saved_params.append((owner, name, p, p.data))
                    p.data = p.data.to(device, non_blocking=True)
            for name, b in list(owner._buffers.items()):
                if b is not None and b.device != device:
                    saved_buffers.append((owner, name, b))
                    owner._buffers[name] = b.to(device, non_blocking=True)
        yield module
    finally:
        for owner, name, p, orig_data in saved_params:
            p.data = orig_data
            owner._parameters[name] = p
        for owner, name, b in saved_buffers:
            owner._buffers[name] = b


class BlockSwapper:
    """Block swapper with DynamicVRAM double-buffered CUDA-stream prefetch."""

    def __init__(
        self,
        blocks: Iterable[nn.Module],
        device: torch.device,
        pinned: bool = False,
        async_prefetch: bool = True,
    ) -> None:
        self.device = device
        ordered = list(blocks)
        self.blocks = {id(block) for block in ordered}
        self._next_block: dict[int, nn.Module] = {
            id(ordered[i]): ordered[i + 1] for i in range(len(ordered) - 1)
        }
        self._copy_stream = (
            torch.cuda.Stream(device=device)
            if (async_prefetch and device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        self._prefetched: dict[int, tuple[dict[str, torch.Tensor], Any]] = {}
        if pinned and device.type == "cuda":
            for block in ordered:
                pin(block)

    def _copy_frozen(self, block: nn.Module) -> dict[str, torch.Tensor]:
        copies = {
            name: p.to(self.device, non_blocking=True)
            for name, p in block.named_parameters()
            if not p.requires_grad
        }
        copies.update(
            {name: b.to(self.device, non_blocking=True) for name, b in block.named_buffers()}
        )
        return copies

    def _schedule_prefetch(self, block: nn.Module) -> None:
        if self._copy_stream is None or id(block) in self._prefetched:
            return
        with torch.cuda.stream(self._copy_stream):
            copies = self._copy_frozen(block)
            ev = torch.cuda.Event()
            ev.record(self._copy_stream)
        self._prefetched[id(block)] = (copies, ev)

    def clear_prefetch(self) -> None:
        self._prefetched.clear()

    def run(self, block: nn.Module, *args: Any) -> Any:
        """Call ``block`` on temporary GPU copies of its frozen tensors while asynchronously prefetching
        the next swapped block on a secondary CUDA stream."""
        bid = id(block)
        if bid not in self.blocks:
            return block(*args)
        entry = self._prefetched.pop(bid, None)
        if entry is not None:
            copies, ev = entry
            if self._copy_stream is not None:
                torch.cuda.current_stream(self.device).wait_event(ev)
        else:
            copies = self._copy_frozen(block)
        nxt = self._next_block.get(bid)
        if nxt is not None and id(nxt) in self.blocks:
            self._schedule_prefetch(nxt)
        return functional_call(block, copies, args)
