import asyncio
import json

import pytest
import torch

import latentflow.nodes
from latentflow.core import GraphCompiler, GraphPayload
from latentflow.execution import ExecutionContext, execute_graph
from latentflow.training.language import format_row, pack, score
from latentflow.training.validation import evaluate


def tiny_model(folder):
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers
    words = ["?", "user", "assistant", "hello", "world", "green", "red", "end"]
    raw = Tokenizer(models.WordLevel({w:i for i,w in enumerate(words)}, unk_token="?"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="?", eos_token="end")
    tokenizer.chat_template = "{% for m in messages %}{{ m.role + ' ' + m.content + ' end ' }}{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    tokenizer.save_pretrained(folder)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=8, max_position_embeddings=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                      bos_token_id=1, eos_token_id=7, attn_implementation="eager"))
    model.save_pretrained(folder)
    return tokenizer, model.eval()


def test_packing_isolation(tmp_path):
    tok, model = tiny_model(tmp_path)
    rows = [format_row({"instruction":"hello", "output":word}, tok, 64) for word in ("green", "red")]
    assert rows[0].labels == [-100]*4 + [5,7]
    packed = pack(rows, 64)[0]
    with torch.no_grad():
        assert torch.allclose(score(model, packed, False), sum(score(model, r, False) for r in rows), atol=1e-5)


def test_lora_graph(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda:False)
    tiny_model(tmp_path)
    data = tmp_path / "rows.jsonl"
    data.write_text(json.dumps({"instruction":"hello", "output":"world"})+"\n")
    nodes = {"model":("llm_model", dict(path=str(tmp_path))), "data":("llm_dataset_loader", dict(path=str(data))),
             "fmt":("llm_chat_formatter",{}), "train":("llm_sft_loss",dict(steps=2)), "eval":("llm_evaluator",{})}
    edges = [("model","fmt","model"), ("data","fmt","data"), ("fmt","train","tokens"), ("model","train","model"),
             ("train","eval","model"), ("fmt","eval","tokens")]
    graph = GraphPayload(nodes=[dict(id=k,type=t,params=p) for k,(t,p) in nodes.items()],
                         edges=[dict(id=str(i),source=a,target=b,source_handle=h,target_handle=h)
                                for i,(a,b,h) in enumerate(edges)])
    async def log(*args):
        pass
    results = asyncio.run(execute_graph(ExecutionContext(GraphCompiler.compile(graph),tmp_path,log)))
    assert results["eval"].values["metrics"]["perplexity"] > 0
    assert (results["train"].values["model"].adapter / "adapter_model.safetensors").exists()


def test_validation_reproducible():
    class Backend:
        transformer = torch.nn.Linear(2, 2)
        dtype = torch.float32
        def predict(self, noisy, sigma, cond):
            assert not torch.is_grad_enabled() and not self.transformer.training
            return noisy
    backend = Backend()
    samples = [(torch.ones(1,2), {}, [])]
    state = torch.get_rng_state()
    assert evaluate(backend, samples, "cpu") == evaluate(backend, samples, "cpu")
    assert torch.equal(state, torch.get_rng_state()) and backend.transformer.training
