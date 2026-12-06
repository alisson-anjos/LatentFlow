"""Ideogram 4 latent patchification, resolution-aware logit-normal schedule, velocity adapter, and Euler sampler."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor

from latentflow.models.ideogram4.transformer import (
    IMAGE_POSITION_OFFSET,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    SEQUENCE_PADDING_INDICATOR,
    Ideogram4Transformer2DModel,
)

_LOGSNR_MIN = -6.0
_LOGSNR_MAX = 10.0


def _logit_normal_schedule(u: Tensor, mean: float, std: float) -> Tensor:
    u = torch.as_tensor(u, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t_min = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MAX))
    t_max = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MIN))
    return t.clamp(t_min, t_max)


def get_ideogram4_sigmas(
    num_steps: int,
    width: int,
    height: int,
    mu: float = 0.0,
    std: float = 1.75,
    device: torch.device | None = None,
) -> Tensor:
    mean = mu + 0.5 * math.log((width * height) / (512 * 512))
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    sigmas = (1.0 - _logit_normal_schedule(u, mean, std)).flip(0)
    sigmas[-1] = 0.0
    return sigmas.to(device=device, dtype=torch.float32)


def patchify_latents(z: Tensor, patch_size: int = 2) -> Tensor:
    b, ae_ch, h8, w8 = z.shape
    ph = pw = patch_size
    gh, gw = h8 // ph, w8 // pw
    return z.view(b, ae_ch, gh, ph, gw, pw).permute(0, 3, 5, 1, 2, 4).reshape(b, ph * pw * ae_ch, gh, gw)


def unpatchify_latents(z: Tensor, patch_size: int = 2) -> Tensor:
    b, c, gh, gw = z.shape
    ph = pw = patch_size
    ae_ch = c // (ph * pw)
    return z.view(b, ph, pw, ae_ch, gh, gw).permute(0, 3, 4, 1, 5, 2).reshape(b, ae_ch, gh * ph, gw * pw)


def predict_velocity(
    transformer: Ideogram4Transformer2DModel,
    latents: Tensor,
    t: Tensor,
    llm_features: Tensor,
    text_mask: Tensor,
) -> Tensor:
    """Run Ideogram 4 on packed [text | image] sequence. ``t=1`` is noise, ``t=0`` is clean;
    returns velocity ``noise - clean`` of shape ``[B, 128, gh, gw]``."""
    device = latents.device
    b, c, gh, gw = latents.shape
    num_img = gh * gw
    num_txt = llm_features.shape[1]
    seq_len = num_txt + num_img

    image_tokens = latents.permute(0, 2, 3, 1).reshape(b, num_img, c)
    text_mask_bool = text_mask.to(device) > 0
    text_mask_long = text_mask_bool.long()

    x = torch.cat([torch.zeros(b, num_txt, c, device=device, dtype=image_tokens.dtype), image_tokens], dim=1)
    llm_full = torch.cat(
        [llm_features, torch.zeros(b, num_img, llm_features.shape[-1], device=device, dtype=llm_features.dtype)],
        dim=1,
    )

    indicator = torch.zeros(b, seq_len, dtype=torch.long, device=device)
    indicator[:, :num_txt] = text_mask_long * LLM_TOKEN_INDICATOR
    indicator[:, num_txt:] = OUTPUT_IMAGE_INDICATOR

    segment_ids = torch.ones(b, seq_len, dtype=torch.long, device=device)
    segment_ids[:, :num_txt] = torch.where(
        text_mask_bool,
        torch.ones_like(text_mask_long),
        torch.full_like(text_mask_long, SEQUENCE_PADDING_INDICATOR),
    )

    text_pos = (text_mask_long.cumsum(dim=-1) - 1).clamp(min=0)
    text_pos_3d = text_pos.unsqueeze(-1).expand(-1, -1, 3)

    h_idx = torch.arange(gh, device=device).view(-1, 1).expand(gh, gw).reshape(-1)
    w_idx = torch.arange(gw, device=device).view(1, -1).expand(gh, gw).reshape(-1)
    t_idx = torch.zeros_like(h_idx)
    image_pos_3d = (torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET).unsqueeze(0).expand(b, -1, -1)
    position_ids = torch.cat([text_pos_3d, image_pos_3d], dim=1)

    out = transformer(
        llm_features=llm_full,
        x=x,
        t=1.0 - t,
        position_ids=position_ids,
        segment_ids=segment_ids,
        indicator=indicator,
    )
    vel = out[:, num_txt:].reshape(b, gh, gw, c).permute(0, 3, 1, 2)
    return -vel


@torch.no_grad()
def sample(
    predict: Callable[[Tensor, Tensor, bool], Tensor],
    noise: Tensor,
    width: int,
    height: int,
    steps: int = 20,
    cfg: float = 3.5,
) -> Tensor:
    x = noise
    levels = get_ideogram4_sigmas(steps, width, height, device=x.device).tolist()
    for s_cur, s_nxt in zip(levels[:-1], levels[1:]):
        sigma = torch.tensor([s_cur], device=x.device, dtype=torch.float32)
        v = predict(x, sigma, True)
        if cfg > 1.0 + 1e-4:
            v_uncond = predict(x, sigma, False)
            v = v_uncond + cfg * (v - v_uncond)
        x = x + (s_nxt - s_cur) * v.to(x.dtype)
    return x
