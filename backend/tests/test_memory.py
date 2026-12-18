from __future__ import annotations

import pytest
import torch
from torch import nn

from latentflow.models.common.lora import inject_lora
from latentflow.training.memory import QUANTIZATIONS, apply_memory_plan, memory_plan_from, quantize_linear
from latentflow.training.memory.plan import unsupported_memory


@pytest.mark.parametrize("kind,tolerance", [("fp8_e4m3", 0.08), ("fp8_scaled", 0.08), ("qint8 (quanto)", 0.02), ("nf4 (QLoRA)", 0.2)])
def test_quantized_layers_stay_close_to_the_original(kind: str, tolerance: float) -> None:
    torch.manual_seed(0)
    layer = nn.Linear(70, 90, bias=True)
    x = torch.randn(4, 70)
    small = quantize_linear(layer, kind, torch.device("cpu"))
    error = float((small(x) - layer(x)).norm() / layer(x).norm())
    assert error < tolerance, error
    assert small.stored.numel() * small.stored.element_size() <= layer.weight.numel()
    assert isinstance(small, nn.Linear) and small.weight.shape == layer.weight.shape


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(8, 16)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(16, 16), nn.SiLU()) for _ in range(3))
        self.runner = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inp(x)
        for block in self.blocks:
            x = x + (block(x) if self.runner is None else self.runner(block, x))
        return x


def test_swapped_and_quantized_blocks_still_train_the_lora() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net()
    plan = memory_plan_from({"quantization": "qint8 (quanto)", "offload_strategy": "block_swap_cpu", "block_swap_layers": 2})
    swapper = apply_memory_plan(net, list(net.blocks), plan, device)
    net.runner = swapper.run
    trainable = inject_lora(net, [r"0"], 4, 4.0, device=device)
    net(torch.randn(2, 8, device=device)).pow(2).mean().backward()
    assert all(p.device.type == device.type and p.grad is not None for p in trainable)
    assert net.blocks[2][0].base.stored.device.type == "cpu"  # the module keeps its tensors in system memory
    assert net.blocks[0][0].base.stored.device.type == device.type


def test_unimplemented_memory_options_are_refused() -> None:
    assert not unsupported_memory({"quantization": "int8convrot"})
    assert unsupported_memory({"quantization": "mxfp4"}) and unsupported_memory({"offload_strategy": "cpu_offload_optimizer"})
    assert not unsupported_memory({"quantization": "none (bf16)", "offload_strategy": "none"})
    assert not memory_plan_from({}).active


def test_swapped_blocks_work_with_gradient_checkpointing() -> None:
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net()
    swapper = apply_memory_plan(net, list(net.blocks), memory_plan_from({"offload_strategy": "sequential_cpu_offload"}), device)
    net.runner = lambda block, x: checkpoint(lambda y: swapper.run(block, y), x, use_reentrant=False)
    trainable = inject_lora(net, [r"0"], 4, 4.0, adapter=True, device=device)
    net(torch.randn(2, 8, device=device)).pow(2).mean().backward()
    assert all(p.grad is not None for p in trainable)


def test_tensors_of_the_model_itself_follow_it_with_block_swap() -> None:
    """MiniMax-H3 keeps its time curve on the model itself, outside every block: with block swap it was left on the
    CPU and the first step failed ("indices should be either on cpu or on the same device")."""
    import torch
    from torch import nn

    from latentflow.training.memory.plan import MemoryPlan, apply_memory_plan

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = nn.Parameter(torch.zeros(4, 2), requires_grad=False)
            self.register_buffer("scale", torch.ones(2))
            self.head = nn.Linear(2, 2)
            self.blocks = nn.ModuleList(nn.Linear(2, 2) for _ in range(3))

    model = Model()
    swapper = apply_memory_plan(model, model.blocks, MemoryPlan(swapped_blocks=2), torch.device("meta"))
    assert model.table.device.type == "meta" and model.scale.device.type == "meta"
    assert isinstance(model.table, nn.Parameter) and "scale" in dict(model.named_buffers())
    assert model.head.weight.device.type == "meta" and model.blocks[0].weight.device.type == "meta"
    assert model.blocks[2].weight.device.type == "cpu"  # a swapped block stays on the CPU until it runs
    assert swapper is not None
