from __future__ import annotations

import torch

from latentflow.models.qwen_image21.autoencoder import average_down, duplicate_up
from latentflow.models.qwen_image21.sampling import schedule
from latentflow.models.qwen_image21.transformer import QwenImage21Config, QwenImage21Transformer, layout_for

TINY = QwenImage21Config(channels=4, layers=2, heads=2, head_dim=8, context_dim=6, axes=(2, 2, 4))


def test_layout_expands_vision_slots_and_marks_the_target() -> None:
    slots = torch.tensor([0, 0, 1, 1, 0], dtype=torch.bool)  # a conditioning picture of 2 slots inside the prompt
    layout = layout_for(slots, [(2, 4), (4, 4)], TINY)
    assert layout.picture.shape[0] == 3 + 8 + 16 and int(layout.target.sum()) == 16
    assert layout.block[:2].tolist() == [-1, -1] and layout.block[2:10].tolist() == [0] * 8 and layout.prefix == 11


def test_the_target_depends_on_the_prompt_and_trains_every_block() -> None:
    torch.manual_seed(0)
    model = QwenImage21Transformer(TINY)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.1)
    latents, sigma = torch.randn(1, 4, 4, 4), torch.tensor([0.5])
    slots = torch.zeros(5, dtype=torch.bool)
    text = torch.randn(1, 5, 6)
    out = model(latents, sigma, text, slots)
    assert out.shape == latents.shape
    assert not torch.allclose(out, model(latents, sigma, text + 1.0, slots))
    edit_slots = torch.tensor([0, 1, 1, 0, 0], dtype=torch.bool)
    edited = model(latents, sigma, text, edit_slots, [torch.randn(1, 4, 2, 4)])
    edited.pow(2).mean().backward()
    assert all(p.grad is not None for p in model.transformer_blocks.parameters())


def test_schedule_and_parameter_free_resampling() -> None:
    sigmas = schedule(10, 4096)
    assert sigmas[0] == 1 and sigmas[-1] == 0 and abs(float(sigmas[-2]) - 0.02) < 1e-6 and bool((sigmas[:-1] > sigmas[1:]).all())
    x = torch.ones(1, 2, 4, 4)
    down = average_down(x, 4, 2, 2)  # the missing first frame is zero, so half of every group is empty
    assert down.shape == (1, 4, 2, 2) and float(down.mean()) == 0.5
    assert duplicate_up(x, 2, 2, 2).shape == (1, 2, 8, 8)
