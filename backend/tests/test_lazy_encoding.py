"""Dataset Encoding 'first use': items are encoded when a step first draws them, once, saved to the disk cache."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from latentflow.engine.data_pipeline import Item
from latentflow.training.encode_cache import EncodeCache
from latentflow.training.lazy_samples import LazySamples
from latentflow.training.trainer import TrainingRun


def test_each_item_is_encoded_once_and_completion_runs_once() -> None:
    calls, done = [], []
    samples = LazySamples(3, lambda index: calls.append(index) or torch.ones(1, requires_grad=False) * index,
                          on_complete=lambda: done.append(True))
    assert len(samples) == 3 and samples.encoded == 0
    assert float(samples[2]) == 2 and float(samples[2]) == 2
    samples[0], samples[1]
    samples[1]
    assert calls == [2, 0, 1] and done == [True] and samples.complete


def test_encoding_inside_a_step_builds_no_graph() -> None:
    weight = torch.ones(2, requires_grad=True)
    samples = LazySamples(1, lambda index: weight * 2)
    assert not samples[0].requires_grad


class FakeBackend:
    name = "fake"
    owns_samples = True
    prompt_sees_references = False
    supports_references = True

    def __init__(self) -> None:
        self.encoded: list[str] = []
        self.text_released = 0

    def load_vae(self) -> None: ...

    def load_text_encoder(self) -> None: ...

    def expect_captions(self, captions: list[str]) -> None: ...

    def release_text_encoder(self) -> None:
        self.text_released += 1

    def encode_item(self, item: Item, caption: str):
        self.encoded.append(item.path.name)
        return torch.zeros(1, 4, 2, 2), {"embeds": torch.zeros(3, 8)}, [], Image.new("RGB", (8, 8))


def _run(tmp_path: Path, backend: FakeBackend, cache: EncodeCache | None) -> TrainingRun:
    run = TrainingRun.__new__(TrainingRun)
    run.backend, run.cache, run.masked = backend, cache, None
    run.infos, run.mask_weights = [], []
    run.stages = SimpleNamespace(enter=lambda *a, **k: None)
    run.session = SimpleNamespace(stop_event=threading.Event())
    run.config = SimpleNamespace(sampler={}, trigger_word="")
    return run


def _items(tmp_path: Path) -> list[Item]:
    return [Item(path=tmp_path / f"clip{i}.mp4", caption=f"caption {i}") for i in range(3)]


def _report():
    return SimpleNamespace(report=lambda *a, **k: None)


def test_first_use_encodes_nothing_before_training_and_saves_each_item_to_the_disk_cache(tmp_path: Path) -> None:
    backend = FakeBackend()
    cache = EncodeCache(tmp_path / "cache", {"setup": 1})
    run = _run(tmp_path, backend, cache)
    samples, _, _ = run._encode(_items(tmp_path), [], _report(), decodes=False, lazy=True)
    assert backend.encoded == [] and backend.text_released == 0  # nothing yet; the text encoder stays for the items
    assert [info.name for info in run.infos] == ["clip0.mp4", "clip1.mp4", "clip2.mp4"] and run.infos[1].thumbnail == ""

    latent, conditioning, references = samples[1]
    assert backend.encoded == ["clip1.mp4"] and run.infos[1].latent_shape == "[1, 4, 2, 2]"
    samples[1]
    assert backend.encoded == ["clip1.mp4"]  # reused
    samples[0], samples[2]
    assert backend.text_released == 1  # every item is encoded: the encoders leave the GPU

    # the next run reads all of them from the disk cache
    again = FakeBackend()
    rerun = _run(tmp_path, again, EncodeCache(tmp_path / "cache", {"setup": 1}))
    samples, _, _ = rerun._encode(_items(tmp_path), [], _report(), decodes=False, lazy=True)
    [samples[i] for i in range(3)]
    assert again.encoded == []


def test_before_training_stays_the_default_behaviour(tmp_path: Path) -> None:
    backend = FakeBackend()
    run = _run(tmp_path, backend, None)
    samples, _, _ = run._encode(_items(tmp_path), [], _report(), decodes=False)
    assert isinstance(samples, list) and backend.encoded == ["clip0.mp4", "clip1.mp4", "clip2.mp4"]
    assert backend.text_released == 1 and len(run.infos) == 3


def test_the_option_reaches_the_training_config() -> None:
    import latentflow.nodes  # noqa: F401
    from latentflow.core.registry import NodeRegistry

    spec = NodeRegistry.get("trainer_engine").spec
    option = next(p for p in spec.params if p.name == "encode_timing")
    assert option.default == "before_training" and option.options == ["before_training", "first_use"]
