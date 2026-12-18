import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from latentflow.training import h3_swap_roles as roles


def test_disjoint_role_pairs_in_both_directions(tmp_path):
    p = tmp_path / "pairs.jsonl"
    rows = [dict(split=s, old=a, new=b, instruction=f"Turn {a} into {b}.")
            for s, a, b in [("fit", "red car", "truck"), ("validation", "truck", "red car")]]
    p.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="crosses"):
        roles.dataset(p, 2)
    with pytest.raises(ValueError, match="Calibration"):
        roles.dataset(p, 1)


def test_roles_reject_unrelated_or_ambiguous_requests():
    for text in ("Keep the car in the garage.", "Do not replace a car with a bike.",
                 "Replace the cars and the people with toys."):
        with pytest.raises(ValueError):
            roles.infer(text, None, None)
    with pytest.raises(ValueError):
        roles.labels(["car", "car", "bus"], "car", "bus")
    with pytest.raises(ValueError):
        roles.decode(["car", "with", "car"], [1, 0, 2])


def test_contextual_ridge_roundtrip(tmp_path):
    class Tokenizer:
        def encode(self, text, **kwargs):
            return SimpleNamespace(ids=[sum(text.encode()) % 120])

    file = tmp_path / "input.safetensors"
    gen = torch.Generator().manual_seed(7)
    save_file({"model.embed_tokens.weight": torch.randint(-127, 128, (128, 5120),
                                                         dtype=torch.int8, generator=gen)}, file)
    key = roles.initialize(file)
    tokens = roles.words("Use the red car instead of the bus.")
    labels = roles.labels(tokens, "bus", "red car")
    assert roles.decode(tokens, labels) == ("bus", "red car")
    x = roles.features([tokens], Tokenizer(), key).double()
    y = torch.nn.functional.one_hot(torch.tensor(labels), 3).double()
    key["readout"] = roles.solve(x.T @ x, x.T @ y, 0.005)
    dest = tmp_path / "roles.safetensors"
    save_file(key, dest)
    assert roles.infer(" ".join(tokens), Tokenizer(), load_file(dest)) == ("bus", "red car")
    assert "<Picture 1>" in roles.instruction("bus", "red car")
