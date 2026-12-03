from __future__ import annotations

import torch

from latentflow.models.common.convrot import ConvRotLinear, hadamard
from latentflow.models.minimax_h3 import image_sampling as sampling
from latentflow.models.minimax_h3.image_transformer import ImageConfig, ImageTransformer
from latentflow.models.minimax_h3.image_vae import ImageAutoEncoder
from latentflow.training.memory.plan import memory_plan_from


def test_int8_layer_multiplies_in_the_rotated_basis() -> None:
    torch.manual_seed(0)
    layer = ConvRotLinear(8, 3, False, 4)
    layer.stored.copy_(torch.randint(-127, 128, (3, 8), dtype=torch.int8))
    layer.scale.fill_(0.01)
    assert torch.allclose(hadamard(4, torch.device("cpu")) @ hadamard(4, torch.device("cpu")), torch.eye(4), atol=1e-6)
    expanded = (layer.stored.float() * 0.01).reshape(3, 2, 4) @ hadamard(4, torch.device("cpu"))
    x = torch.randn(5, 8, requires_grad=True)
    out = layer(x)
    torch.testing.assert_close(out, x @ expanded.reshape(3, 8).t())
    out.sum().backward()
    torch.testing.assert_close(x.grad, expanded.reshape(3, 8).sum(0).expand(5, 8))


def test_patching_and_layout() -> None:
    latent = torch.randn(1, 24, 4, 6)
    torch.testing.assert_close(sampling.unpatchify(sampling.patchify(latent), 4, 6), latent)
    plan = sampling.layout(torch.tensor([1, 0, 1]), [(4, 4)], (4, 6), torch.device("cpu"))
    assert plan.reference_rows == 4 and plan.positions.shape == (3 + 4 + 6, 3)
    assert plan.tags.tolist() == [1, 0, 1] + [0] * 10 and plan.time_index.tolist() == [0] * 3 + [1] * 4 + [0] * 6
    assert sampling.canvas(1024, 1024) == (2048, 2048)


def test_tiny_transformer_and_autoencoder_shapes() -> None:
    torch.manual_seed(0)
    config = ImageConfig(layers=2, refiner_layers=1, width=64, heads=2, head_dim=128, hidden=32, text_dim=16, time_grid=9)
    model = ImageTransformer(config)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    plan = sampling.layout(torch.ones(3, dtype=torch.long), [], (4, 4), torch.device("cpu"))
    out = model(torch.randn(4, 96), torch.randn(3, 16), plan.positions, torch.tensor([0.5]), plan.time_index, plan.tags, 2)
    assert out.shape == (4, 96)
    vae = ImageAutoEncoder(widths=(32, 32, 32, 32, 32, 32), blocks=1, decoder_layers=1, decoder_width=128)
    mean, _ = vae.encode(torch.randn(1, 3, 64, 96), tiling=False)
    assert mean.shape == (1, 24, 4, 6) and vae.decode(mean, tiling=False).shape == (1, 3, 64, 96)


def test_published_int8_needs_no_further_quantization() -> None:
    plan = memory_plan_from({"architecture": "MiniMax-H3-Image", "quantization": "int8convrot"})
    assert plan.quantization is None and not plan.active
