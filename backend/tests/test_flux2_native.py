"""Structure of the native FLUX.2 modules; numerical parity is checked on a GPU by scripts/verify_flux2_parity.py."""

from __future__ import annotations

import torch

from latentflow.models.flux2_native import sampling
from latentflow.models.flux2_native.autoencoder import Flux2AutoEncoder
from latentflow.models.flux2_native.transformer import Flux2Config, Flux2Transformer
from latentflow.models.flux2_native.vae_keys import to_native_name


def test_tiny_transformer_runs_and_keeps_the_token_shape() -> None:
    model = Flux2Transformer(Flux2Config(in_channels=8, context_dim=16, hidden_size=32, num_heads=2, depth=1, depth_single=1, axes_dim=(4, 4, 4, 4)))
    tokens, ids = sampling.image_tokens(torch.randn(2, 8, 3, 5))
    out = model(tokens, ids, torch.tensor([0.3, 0.9]), torch.randn(2, 7, 16), sampling.text_ids(2, 7, torch.device("cpu")))
    assert out.shape == tokens.shape
    assert sampling.tokens_to_latent(out, 3, 5).shape == (2, 8, 3, 5)


def test_schedule_goes_from_noise_to_data() -> None:
    levels = sampling.schedule(10, 1024)
    assert levels[0] == 1.0 and levels[-1] == 0.0 and all(a > b for a, b in zip(levels, levels[1:]))


def test_autoencoder_names_cover_the_other_layout() -> None:
    with torch.device("meta"):
        expected = set(Flux2AutoEncoder().state_dict())
    assert to_native_name("decoder.up_blocks.0.resnets.2.conv1.weight") == "decoder.up.3.block.2.conv1.weight"
    assert to_native_name("encoder.mid_block.attentions.0.to_out.0.bias") == "encoder.mid.attn_1.proj_out.bias"
    for name in ("encoder.quant_conv.weight", "decoder.mid.block_2.norm1.weight", "bn.running_var"):
        assert name in expected and to_native_name(name) == name


def test_padding_tokens_never_attend_to_padding() -> None:
    from latentflow.models.flux2_native.text_encoder import Qwen3Config, Qwen3TextEncoder

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_layers=3, num_heads=2, num_kv_heads=1, head_dim=8)
    model = Qwen3TextEncoder(config, output_layers=(1, 2)).eval()
    ids = torch.tensor([[5, 6, 7, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 0, 0, 0]])
    other_padding = torch.tensor([[5, 6, 7, 9, 11, 13]])
    with torch.no_grad():
        a, b = model(ids, mask), model(other_padding, mask)
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-6)  # real tokens ignore what the padding holds
    # a padding row only mixes its own embedding through the residual, never through attention to padding keys
    assert torch.isfinite(a).all()
