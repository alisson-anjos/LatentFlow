from types import SimpleNamespace

import torch

from latentflow.models.qwen3_vl.config import TextConfig
from latentflow.models.qwen3_vl.text import LanguageModel
from latentflow.models.qwen_text.encoder import TextFeatureEncoder
from latentflow.training.platos_optimizer import adapter_optimizer
from latentflow.training.platos_text_adapter import text_error, train_text_adapter


def test_native_adapter_training_updates_lora_and_keeps_base_frozen():
    torch.manual_seed(12)
    config = TextConfig(vocab_size=16, hidden_size=8, intermediate_size=16, num_layers=2,
                        num_heads=2, num_kv_heads=1, head_dim=4, mrope_section=(1, 1, 0))
    model = LanguageModel(config).eval()
    base = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    encoder = TextFeatureEncoder(model, None, torch.device("cpu"))
    encoder.tokenize = lambda text, limit: ([1, 2, 3], [(0, 1), (2, 3), (4, 5)])
    key = SimpleNamespace(R=torch.randn(8, 6), scale=torch.ones(1), donor_mean=torch.zeros(8),
                          target_mean=torch.zeros(6), metadata={})
    events = []
    pairs = train_text_adapter(encoder, ["one", "two"], torch.randn(2, 6), [-1], key,
                               steps=3, rank=2, alpha=2, learning_rate=.001,
                               on_step=lambda step, loss: events.append((step, loss)))
    assert len(events) == 3 and pairs
    assert text_error(encoder, ["one"], torch.randn(1, 6), [-1], key) > 0
    assert any(torch.count_nonzero(up) for down, up in pairs.values())
    for name, before in base.items():
        parent, _, leaf = name.rpartition(".")
        module = model.get_submodule(parent)
        parameter = getattr(module.base if hasattr(module, "base") else module, leaf)
        torch.testing.assert_close(parameter, before)
        assert not parameter.requires_grad


def test_the_fitted_projection_moves_relative_to_its_own_size() -> None:
    projection = torch.nn.Parameter(torch.randn(64, 96) * 1e-4)
    start = projection.detach().clone()
    optimizer = adapter_optimizer([torch.nn.Parameter(torch.zeros(4))], projection, 0.002)
    for _ in range(5):
        optimizer.zero_grad()
        (projection * torch.randn_like(projection)).sum().backward()
        optimizer.step()
    assert float((projection.detach() - start).norm() / start.norm()) < 0.02
