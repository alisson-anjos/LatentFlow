"""Training that starts from a degraded copy instead of the clean clip."""

from __future__ import annotations

import pytest
import torch

from latentflow.engine.noise_schedule import degraded_start
from latentflow.models.minimax_h3 import video_sequence as sequence
from latentflow.training.backends.minimax_h3_video import MiniMaxH3VideoBackend

SHAPE = (1, 24, 3, 4, 6)


def test_the_velocity_leads_from_the_degraded_copy_to_the_clean_clip() -> None:
    clean, start, noise = torch.randn(3, *SHAPE)
    noisy, velocity = degraded_start(clean, start, noise, 0.6)
    assert torch.allclose(noisy - 0.6 * velocity, clean, atol=1e-5)
    assert torch.allclose(noisy, 0.4 * start + 0.6 * noise)


def test_a_clean_start_is_the_usual_training() -> None:
    clean, noise = torch.randn(2, *SHAPE)
    noisy, velocity = degraded_start(clean, clean, noise, 0.3)
    assert torch.allclose(noisy, 0.7 * clean + 0.3 * noise) and torch.allclose(velocity, noise - clean, atol=1e-5)


def test_the_guide_becomes_the_start_and_leaves_the_references() -> None:
    backend = MiniMaxH3VideoBackend.__new__(MiniMaxH3VideoBackend)
    guide, picture = torch.randn(SHAPE), {"ref": object(), "video": torch.zeros(1, 96), "audio": None}
    entry = {"guide": sequence.Guide(0, SHAPE[2]), "video": sequence.patchify_video(guide), "audio": None}
    start, rest = backend.split_guide([picture, entry], SHAPE)
    assert torch.equal(start, guide) and rest == [picture]
    with pytest.raises(RuntimeError, match="no guide video"):
        backend.split_guide([picture], SHAPE)
    with pytest.raises(RuntimeError, match="size and length"):
        backend.split_guide([entry], (1, 24, 2, 4, 6))
