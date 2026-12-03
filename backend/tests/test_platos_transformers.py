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
