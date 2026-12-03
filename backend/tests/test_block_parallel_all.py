"""Tests for universal block-parallel placement across all 6 native backends."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from torch import nn

from latentflow.models.common.assistant import Assistant
from latentflow.training.backends.flux2_klein import Flux2KleinBackend
from latentflow.training.backends.ltx2 import Ltx2Backend
from latentflow.training.backends.minimax_h3_image import MiniMaxH3ImageBackend
from latentflow.training.backends.minimax_h3_video import MiniMaxH3VideoBackend
from latentflow.training.backends.moss_image import MossImageBackend
from latentflow.training.backends.qwen_image21 import QwenImage21Backend
from latentflow.training.memory.block_devices import BlockDevices, move_tree, place_blocks_across_devices
from latentflow.training.memory.plan import MemoryPlan


def test_all_six_backends_advertise_block_parallel():
    for cls in (
        Flux2KleinBackend,
        MiniMaxH3ImageBackend,
        MiniMaxH3VideoBackend,
        QwenImage21Backend,
        MossImageBackend,
        Ltx2Backend,
    ):
        assert getattr(cls, "supports_block_parallel", False) is True


def test_move_tree_handles_nested_dataclasses():
    @dataclass
    class Stream:
        x: torch.Tensor
        meta: str

    s = Stream(x=torch.zeros(2, 3), meta="video")
    moved = move_tree({"streams": [s, (torch.ones(1), 7)]}, torch.device("cpu"))
    assert isinstance(moved["streams"][0], Stream)
    assert moved["streams"][0].meta == "video"
    assert moved["streams"][0].x.shape == (2, 3)
    assert moved["streams"][1][1] == 7


def test_place_blocks_across_devices_rejects_cpu_swap_and_moves_top_level_params():
    class H3LikeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)
            self.adaln_t_table = nn.Parameter(torch.ones(3, 4), requires_grad=False)
            self.register_buffer("table_buf", torch.ones(2, 2))
            self.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4)])

        def forward(self, x):
            return self.proj(x)

    model = H3LikeModel()
    with pytest.raises(RuntimeError, match="CPU block swapping"):
        place_blocks_across_devices(
            model,
            list(model.blocks),
            [torch.device("cpu"), torch.device("cpu")],
            MemoryPlan(quantization=None, swapped_blocks=1),
        )

    runner = place_blocks_across_devices(
        model,
        list(model.blocks),
        [torch.device("cpu"), torch.device("cpu")],
        MemoryPlan(quantization="fp8", swapped_blocks=0),
    )
    assert isinstance(runner, BlockDevices)
    assert len(runner.placement) == 4
    assert model.adaln_t_table.device.type == "cpu"
    assert model.table_buf.device.type == "cpu"
    out = runner.run(model.blocks[0], torch.randn(2, 4))
    assert out.shape == (2, 4)


def test_assistant_resolves_target_device_per_module(tmp_path):
    from safetensors.torch import save_file

    model = nn.Sequential(nn.Linear(4, 4, bias=False))
    ckpt = tmp_path / "assist.safetensors"
    save_file(
        {
            "diffusion_model.0.lora_A.weight": torch.ones(2, 4),
            "diffusion_model.0.lora_B.weight": torch.ones(4, 2),
        },
        str(ckpt),
    )
    assist = Assistant(model, ckpt, torch.device("cpu"), weight=0.5)
    assert assist.layers == 1
    y = model(torch.ones(1, 4))
    assert y.shape == (1, 4)


def test_block_devices_returns_dataclass_tensors_to_primary_device():
    @dataclass
    class Pair:
        x: torch.Tensor
        note: str

    class MirrorBlock(nn.Module):
        def forward(self, pair: Pair) -> Pair:
            return Pair(x=pair.x + 1.0, note=pair.note)

    b0, b1 = MirrorBlock(), MirrorBlock()
    runner = BlockDevices([b0, b1], [torch.device("cpu"), torch.device("cpu")])
    out = runner.run(b1, Pair(x=torch.zeros(2, 3), note="ok"))
    assert isinstance(out, Pair)
    assert out.note == "ok"
    assert out.x.device == runner.primary
    assert torch.allclose(out.x, torch.ones(2, 3))


def test_lora_linear_uses_stored_device_without_expanding_quantized_weight():
    from latentflow.models.common.convrot import ConvRotLinear
    from latentflow.models.common.lora import LoRALinear

    class ExplodingConvRot(ConvRotLinear):
        @property
        def weight(self):
            raise AssertionError("LoRALinear.__init__ should inspect .stored.device instead of expanding .weight")

    base = ExplodingConvRot(4, 4, bias=False, group=0)
    lora = LoRALinear(base, rank=2, alpha=2.0, use_dora=False, device=None)
    assert lora.lora_down.device == base.stored.device
    assert lora.lora_up.device == base.stored.device


def test_assistant_inspects_buffers_on_bias_free_convrot(tmp_path):
    from safetensors.torch import save_file
    from latentflow.models.common.convrot import ConvRotLinear

    model = nn.Sequential(ConvRotLinear(4, 4, bias=False, group=0)).to("meta")
    ckpt = tmp_path / "assist_convrot.safetensors"
    save_file(
        {
            "diffusion_model.0.lora_A.weight": torch.ones(2, 4),
            "diffusion_model.0.lora_B.weight": torch.ones(4, 2),
        },
        str(ckpt),
    )
    assist = Assistant(model, ckpt, torch.device("cpu"), weight=0.5)
    assert assist.layers == 1
    assert model[0].stored.device.type == "meta"
    hook = next(iter(model[0]._forward_hooks.values()))
    hook_devices = [cell.cell_contents.device for cell in (hook.__closure__ or ()) if isinstance(cell.cell_contents, torch.Tensor)]
    assert hook_devices and all(d.type == "meta" for d in hook_devices)
