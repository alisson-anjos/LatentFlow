from __future__ import annotations

import torch

from latentflow.models.flux2_native.text_encoder import OUTPUT_LAYERS
from latentflow.models.flux2_native.transformer import Flux2Transformer
from latentflow.models.flux2_native.variants import FOUR_B, NINE_B, variant_for


def test_the_size_follows_the_selected_model() -> None:
    assert variant_for({"architecture": "FLUX.2-Klein-9B"}) is NINE_B
    assert variant_for({"model_repo_or_path": "black-forest-labs/FLUX.2-klein-base-9B"}) is NINE_B
    assert variant_for({"architecture": "FLUX.2-Klein-4B"}) is FOUR_B and variant_for({}) is FOUR_B


def test_encoder_and_transformer_widths_agree() -> None:
    for variant in (FOUR_B, NINE_B):
        assert variant.transformer.context_dim == len(OUTPUT_LAYERS) * variant.text_encoder.hidden_size
        with torch.device("meta"):
            model = Flux2Transformer(variant.transformer)
        assert len(model.double_blocks) == variant.transformer.depth
        assert model.txt_in.in_features == variant.transformer.context_dim
