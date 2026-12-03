from __future__ import annotations

import torch

from latentflow.models.moss_image.sampling import schedule
from latentflow.models.moss_image.text_encoder import Qwen35Config, Qwen35TextModel, delta_rule
from latentflow.models.moss_image.transformer import MossConfig, MossTransformer

TEXT = Qwen35Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_layers=4, num_heads=4, num_kv_heads=2, head_dim=8,
                    rotary_dim=4, key_heads=2, value_heads=4, key_dim=8, value_dim=8)


def test_text_model_is_causal() -> None:
    torch.manual_seed(0)
    model = Qwen35TextModel(TEXT).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    full = model(torch.tensor([[1, 2, 3, 4, 5, 6]]))
    torch.testing.assert_close(model(torch.tensor([[1, 2, 3]])), full[:, :3], atol=1e-5, rtol=1e-4)
    assert [layer.full for layer in model.layers] == [False, False, False, True]


def test_delta_rule_remembers_the_last_value_of_a_key() -> None:
    key = torch.nn.functional.normalize(torch.randn(8), dim=0).expand(1, 3, 1, 8)
    values = torch.tensor([1.0, 2.0, 5.0]).view(1, 3, 1, 1).expand(1, 3, 1, 4)
    out = delta_rule(key, key, values, torch.zeros(1, 3, 1), torch.ones(1, 3, 1))  # no decay, full correction
    torch.testing.assert_close(out[0, :, 0, 0], torch.tensor([1.0, 2.0, 5.0]) * 8 ** -0.5, atol=1e-4, rtol=1e-4)


def test_transformer_and_schedule() -> None:
    torch.manual_seed(0)
    config = MossConfig(width=32, ffn=48, heads=2, layers=2, text_dim=16, frequencies=8, channels=4)
    model = MossTransformer(config)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.05)
    out = model(torch.randn(1, 4, 2, 3), torch.tensor([500.0]), torch.randn(1, 5, 16))
    assert out.shape == (1, 4, 2, 3)
    out.pow(2).mean().backward()
    assert all(p.grad is not None for p in model.layers.parameters())
    levels = schedule(20)
    assert levels[0] == 1 and levels[-1] == 0 and bool((levels[:-1] > levels[1:]).all())
