from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from latentflow.models.qwen3_vl.config import TextConfig
from latentflow.models.qwen3_vl.text import LanguageModel
from latentflow.models.qwen_text.encoder import build_language_model, config_from

TINY = {"model_type": "qwen3", "vocab_size": 64, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 3,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8, "rope_theta": 10000.0}


def test_a_checkpoint_loads_layer_by_layer_with_and_without_quantization(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config, prefixes = config_from(TINY)
    source = LanguageModel(config)
    for parameter in source.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    file = tmp_path / "model.safetensors"
    save_file({"model." + k: v.contiguous() for k, v in source.state_dict().items()}, str(file))
    tokens, positions = torch.tensor([[1, 2, 3, 4]]), torch.arange(4).expand(3, -1)
    wanted = source(source.embed_tokens(tokens), positions)[0]
    loaded = build_language_model(config, [file], prefixes, torch.device("cpu"), torch.float32, None)
    torch.testing.assert_close(loaded(loaded.embed_tokens(tokens), positions)[0], wanted)
    small = build_language_model(config, [file], prefixes, torch.device("cpu"), torch.float32, "nf4 (QLoRA)")
    assert float((small(small.embed_tokens(tokens), positions)[0] - wanted).norm() / wanted.norm()) < 0.5


def test_unknown_architectures_are_refused() -> None:
    with pytest.raises(RuntimeError, match="not implemented"):
        config_from({"model_type": "t5"})
    assert config_from({"model_type": "qwen3_vl", "text_config": TINY})[1] == ("model.language_model.", "model.")


def test_padded_batches_give_each_prompt_the_same_states_as_alone(tmp_path: Path) -> None:
    from latentflow.models.qwen_text.encoder import TextFeatureEncoder

    torch.manual_seed(0)
    config, _ = config_from(TINY)
    model = LanguageModel(config).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    encoder = TextFeatureEncoder(model, None, torch.device("cpu"))
    together = encoder.batch_states([[1, 2], [3, 4, 5, 6]], [-1, -2, 0])
    for index, selected in zip((-1, -2, 0), together):
        for row, ids in enumerate(([1, 2], [3, 4, 5, 6])):
            torch.testing.assert_close(selected[row], encoder.hidden_states(ids)[index])
