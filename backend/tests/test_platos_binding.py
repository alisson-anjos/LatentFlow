import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from latentflow.engine import platos_binding_workflow as workflow
from latentflow.training import platos_binding as binding
from latentflow.training.atlas_trace import ForwardTrace


class Words:
    def encode(self, text):
        return list(text.encode())


def test_binding_residual_and_unseen_roles():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(60, 3, 5, generator=g)
    y = x + x.roll(1, -1) * .3 + .2
    key = binding.solve(x[:48], y[:48], .001)
    score = binding.evaluate(x[48:], y[48:], key)
    assert score["key"]["mse"] < score["mean"]["mse"] < score["identity"]["mse"]
    text = "Swap the car with the truck."
    states = torch.randn(len(text)+40, 5, generator=g)
    modified = binding.apply_binding(states, Words(), text, "car", "truck", key)
    changed = (modified!=states).any(1).nonzero().flatten().tolist()
    assert changed == [40+text.index("car")+2, 40+text.index("truck")+4, 40+len(text)-1]
    with pytest.raises(ValueError, match="Missing role"):
        binding.anchors(Words(), text, "cat", "truck")


def test_binding_rejects_split_leakage(tmp_path):
    path = tmp_path / "pairs.jsonl"
    rows = []
    for i in range(4):
        for j in (0, 1):
            (tmp_path/f"{i}-{j}").touch()
        rows.append(dict(video=f"{i}-0", reference=f"{i}-1", old="box", new="ball",
                         split="fit" if i<2 else "validation"))
    path.write_text("\n".join(map(json.dumps, rows)))
    assert len(binding.pairs(path, 4)) == 4
    rows[-1]["video"] = "0-0"
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="crosses"):
        binding.pairs(path, 4)


def test_same_media_once_per_prompt_and_only_first_natural_recorded(tmp_path, monkeypatch):
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokenizer = Words()
            self.layers = nn.Sequential(nn.Identity(), nn.ReLU())
            self.calls = []

        def encode_segments(self, segments):
            self.calls.append(segments)
            ids = torch.tensor(self.tokenizer.encode(segments[-1])).float()[:, None]
            return self.layers(ids), None

    encoder = Encoder()
    marker = object()
    monkeypatch.setattr(workflow, "media", lambda row: None)
    monkeypatch.setattr(workflow, "reference_segments", lambda prompt, refs: [marker, prompt])
    trace = ForwardTrace(3)
    x, y = workflow.extract(encoder, dict(video=tmp_path/"1", old="car", new="bus"), lambda: False, trace)
    assert x.shape == y.shape == (2, 3, 1)
    assert len(encoder.calls)==3 and all(c[0] is marker for c in encoder.calls)
    assert not trace.failed and trace.order==[1, 2, 3] and trace.edges


def test_alignment_shares_axes_and_counts_paraphrases_once(tmp_path):
    rows = [dict(video=tmp_path / name, old=name, new="car") for name in ("boat", "bike")]
    x = torch.eye(6).reshape(2, 3, 6).repeat_interleave(2, dim=0)
    points = workflow.alignment_points(x, x, binding.solve(x, x, 1.), rows)
    assert len({p["label"] for p in points}) == 12
    for p in points:
        assert p["top1"] and p["cos"] == pytest.approx(1.)
        for axis in "xyz":
            assert p["b"+axis] == p["d"+axis] == p["t"+axis]


def test_explicit_picture_never_falls_back_to_edited_video(tmp_path):
    path = tmp_path / "pairs.jsonl"
    rows = []
    for i in range(4):
        (tmp_path / f"{i}.mp4").touch()
        (tmp_path / f"{i}.png").touch()
        rows.append(dict(video=f"{i}.mp4", reference="unused.mp4", independent_reference=f"{i}.png",
                         old="box", new="ball", split="fit" if i < 2 else "validation"))
    path.write_text("\n".join(map(json.dumps, rows)))
    assert binding.pairs(path, 4)[0]["reference"] == tmp_path / "0.png"
    rows[0]["independent_reference"] = None
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="independent"):
        binding.pairs(path, 4)
