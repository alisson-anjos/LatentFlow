"""One DMD2 round keeps one graph at a time, and the saved layer inputs share their host buffers."""

from __future__ import annotations

import random

import pytest
import torch

from latentflow.models.magi2.transformer import HostSlots
from latentflow.training.dmd2.objective import Dmd2Objective
from latentflow.training.dmd2.settings import Clip
from tests.test_dmd2 import backend, tiny  # noqa: F401


def test_the_features_alone_are_the_features_of_a_whole_prediction(tiny) -> None:  # noqa: F811
    model = backend(tiny)
    torch.manual_seed(0)
    clip = Clip(64, 64, 0.4, 12.5)
    noisy = model.few_step_noise(clip)
    words = {"embeds": torch.randn(5, model.cfg.text_dim)}
    with torch.no_grad():
        _, whole = model.few_step_predict_with_video_features(noisy, [0.7, 0.6], words, clip)
        assert torch.equal(whole, model.few_step_video_features(noisy, [0.7, 0.6], words, clip))


def test_a_saved_input_comes_back_the_same(monkeypatch) -> None:
    monkeypatch.setattr(HostSlots, "BLOCK", 64)
    for x in (torch.randn(37, 6).to(torch.bfloat16), torch.randn(3, 5, 7), torch.zeros(0, 4)):
        assert torch.equal(HostSlots().put(x).to(x.device), x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned memory needs a GPU")
def test_prompts_of_many_lengths_share_the_blocks(monkeypatch) -> None:
    monkeypatch.setattr(HostSlots, "BLOCK", 2**18)
    slots, rng = HostSlots(), random.Random(0)
    most = 0
    for _ in range(30):
        x = torch.randn(rng.randrange(1000, 9000), 64, device="cuda")
        saved = [slots.put(x) for _ in range(4)]
        most = max(most, sum(len(s.blocks) for s in saved))
        assert all(torch.equal(s.to(x.device), x) for s in saved)
        for s in saved:
            slots.give_back(s)
        assert len(slots.free) == most  # never more than the longest one needs


def test_the_critic_head_compares_clips_of_one_format_only() -> None:
    clean = [torch.zeros(4, 11, 22, 40)]
    assert Dmd2Objective._same_format(clean, {"x0_v": torch.zeros(4, 11, 22, 40)})
    assert not Dmd2Objective._same_format(clean, {"x0_v": torch.zeros(4, 12, 22, 40)})
    assert not Dmd2Objective._same_format(clean, {"x0_v": torch.zeros(4, 11, 32, 56)})
    assert not Dmd2Objective._same_format(clean, None)


def test_every_clip_format_has_its_own_examples(tmp_path) -> None:
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from latentflow.training.dmd2.critic import read_teacher_pairs

    for i, shape in enumerate(((4, 11, 22, 40), (4, 11, 32, 56), (4, 11, 32, 56))):
        save_file({"x0_video": torch.zeros(shape), "text": torch.zeros(3, 8)}, str(tmp_path / f"pair_{i}.safetensors"))
    holder = SimpleNamespace(real_pairs=read_teacher_pairs(tmp_path), _pair_shapes=None)
    found = Dmd2Objective._pairs_by_shape(holder)
    assert {shape: len(pairs) for shape, pairs in found.items()} == {(4, 11, 22, 40): 1, (4, 11, 32, 56): 2}


def test_the_late_steps_start_from_a_noised_real_clip() -> None:
    import random
    from types import SimpleNamespace

    from latentflow.training.dmd2.settings import Dmd2Settings, Stream

    seen: list[tuple[list[float], torch.Tensor]] = []

    def predict(parts, times, conditioning, clip):
        seen.append((list(times), parts[0].clone()))
        return [torch.zeros_like(p) for p in parts]

    holder = SimpleNamespace(
        backend=SimpleNamespace(few_step_noise=lambda clip: [torch.ones(2, 3, 4, 4), torch.ones(5, 2)], few_step_predict=predict),
        streams=(Stream("video", 7.0), Stream("sound", 3.0, is_sound=True)), settings=Dmd2Settings(phased=True),
        roles=SimpleNamespace(use=lambda bank: None), _bank_for_time=lambda t: "high" if t >= 0.88 else "low", rng=random.Random(0))
    assert {Dmd2Objective._real_start_step(holder, 4) for _ in range(40)} == {2, 3}  # 0.875 and 0.70
    known = [torch.full((2, 3, 4, 4), 5.0), torch.full((5, 2), 5.0)]
    Dmd2Objective._rollout(holder, {}, Clip(64, 64, 0.8, 12.5), 4, 3, start=(3, known))
    assert len(seen) == 1 and abs(seen[0][0][0] - 0.7) < 1e-6
    assert torch.allclose(seen[0][1], torch.full((2, 3, 4, 4), 0.3 * 5.0 + 0.7))


def test_noise_levels_per_number_of_steps() -> None:
    import pytest

    from latentflow.training.dmd2.settings import Stream, parse_levels, step_levels

    streams, text = (Stream("video", 7.0), Stream("sound", 3.0, is_sound=True)), "4: shift 5, 6: logsnr"
    near = lambda found, want: all(abs(a - b) < 2e-3 for a, b in zip(found, want, strict=True))
    assert near([t[0] for t in step_levels(4, streams, text)], [1, 0.9375, 0.8333, 0.625, 0])
    assert near([t[1] for t in step_levels(4, streams, text)], [1, 0.9, 0.75, 0.5, 0])  # the sound keeps its own shift
    assert near([t[0] for t in step_levels(6, streams, text)], [1, 0.991, 0.964, 0.875, 0.644, 0.318, 0])
    assert near([t[1] for t in step_levels(6, streams, text)], [1, 0.978, 0.921, 0.75, 0.436, 0.167, 0])
    assert step_levels(4, streams) == step_levels(4, streams, "6: logsnr") == [[s.level(1 - i / 4) for s in streams] for i in range(5)]
    for wrong in ("4 shift 5", "4: shift 0", "2: logsnr", "4: fast"):
        with pytest.raises(ValueError):
            parse_levels(wrong)
