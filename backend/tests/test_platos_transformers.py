import pytest
import torch


def test_transformers_extracts_real_hidden_states_with_offsets(tmp_path):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from latentflow.vlm.features import TransformersFeatures

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    fast.save_pretrained(tmp_path)
    model = transformers.BertModel(transformers.BertConfig(vocab_size=3, hidden_size=8, intermediate_size=16,
                                                         num_hidden_layers=2, num_attention_heads=2))
    model.save_pretrained(tmp_path)
    features = TransformersFeatures(str(tmp_path), "fp32", torch.device("cpu"))
    ids, offsets = features.tokenize("hello world", 16)
    assert offsets == [(0, 5), (6, 11)]
    states = features.batch_states([ids, ids[:1]], [-1, 0])
    assert states[0][0].shape == (2, 8) and states[0][1].shape == (1, 8)
    with torch.inference_mode():
        expected = features.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states[-1][0]
    torch.testing.assert_close(states[0][0], expected)
    with pytest.raises(RuntimeError, match="outside"):
        features.batch_states([ids], [99])


def test_tokenizer_falls_back_to_the_compat_folder(tmp_path):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from latentflow.vlm.features import _fast_tokenizer

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    # the root has no tokenizer files: only the standard one in tokenizer-compat/ can be loaded
    transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(tmp_path / "tokenizer-compat")
    assert _fast_tokenizer(str(tmp_path))("hello", return_offsets_mapping=True)["offset_mapping"] == [(0, 5)]
    with pytest.raises(RuntimeError, match="fast tokenizer"):
        _fast_tokenizer(str(tmp_path / "missing"))


def test_auto_backend_is_native_only_for_native_encoders(tmp_path):
    import json
    from latentflow.engine.platos_key_engine import resolve_feature_backend

    for kind, expected in (("qwen3", "native"), ("qwen3_vl", "native"), ("qwen4_moe", "transformers"), ("gemma3", "transformers")):
        folder = tmp_path / kind
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"model_type": kind}))
        assert resolve_feature_backend(str(folder)) == expected


def test_prefill_slices_padding_and_matches_serial_rows():
    from types import SimpleNamespace
    from latentflow.vlm.features import TransformersFeatures

    class Backbone(torch.nn.Module):
        language_model = torch.nn.Identity()

        def forward(self, input_ids, attention_mask, **kwargs):
            embeddings = torch.stack([input_ids, attention_mask], dim=-1).float()
            return SimpleNamespace(hidden_states=(embeddings, embeddings + 1))

    encoder = TransformersFeatures.__new__(TransformersFeatures)
    encoder.model = SimpleNamespace(model=Backbone())
    encoder.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    encoder.device = torch.device("cpu")
    prompts = [[3, 5, 6], [8]]
    serial = encoder.prefill_states(prompts, [0, 1])
    batched = encoder.prefill_states(prompts, [0, 1], batch_prompts=True)
    for expected_layer, actual_layer in zip(serial, batched, strict=True):
        for expected, actual in zip(expected_layer, actual_layer, strict=True):
            torch.testing.assert_close(actual, expected)
    assert batched[0][1].shape == (1, 2)
