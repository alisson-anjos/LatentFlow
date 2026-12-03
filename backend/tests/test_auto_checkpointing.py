from types import SimpleNamespace

import torch

from latentflow.training.memory import checkpointing


def _resolve(monkeypatch, card_gb, weights_gb, load):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=int(card_gb * 1024**3)))
    monkeypatch.setattr(checkpointing, "estimate_model_bytes", lambda model: int(weights_gb * 1024**3))
    return checkpointing.resolve_checkpoint_blocks(None, 42, True, "auto", torch.device("cuda"), 1, load)[1]


def test_auto_keeps_checkpointing_for_large_pictures_on_a_48_gb_card(monkeypatch) -> None:
    assert _resolve(monkeypatch, 44.4, 18, checkpointing.training_load(1024)) == "auto->full"
    assert _resolve(monkeypatch, 44.4, 18, checkpointing.training_load(512)) == "auto->off"
    assert _resolve(monkeypatch, 95, 18, checkpointing.training_load(1024)) == "auto->off"
    assert _resolve(monkeypatch, 95, 18, checkpointing.training_load(1024, frames=49)) == "auto->full"
    assert _resolve(monkeypatch, 60, 18, checkpointing.training_load(1024)) == "auto->partial_50"
