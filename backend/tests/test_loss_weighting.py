import torch

from latentflow.training.loss_weighting import clip_gradients, min_snr_weight, steps_for_epochs


def test_min_snr_lowers_easy_steps_and_is_off_at_zero() -> None:
    assert min_snr_weight(0.05, 0) == 1.0
    assert min_snr_weight(0.05, 5) < min_snr_weight(0.5, 5)
    assert abs(min_snr_weight(0.5, 5) - 0.5) < 1e-6  # SNR 1: 1 / 2


def test_zero_clip_only_measures() -> None:
    p = torch.nn.Parameter(torch.zeros(3)); p.grad = torch.tensor([30.0, 40.0, 0.0])
    assert clip_gradients([p], 0) == 50.0 and torch.equal(p.grad, torch.tensor([30.0, 40.0, 0.0]))
    clip_gradients([p], 1.0)
    assert abs(float(p.grad.norm()) - 1.0) < 1e-4


def test_epochs_count_every_item() -> None:
    assert steps_for_epochs(10, 3, 4) == 9 and steps_for_epochs(8, 2, 4) == 4
