"""Ideogram 4 latent patchification, resolution-aware logit-normal schedule, velocity adapter, and Euler sampler."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor

from latentflow.models.ideogram4.transformer import (
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    SEQUENCE_PADDING_INDICATOR,
    Ideogram4_6Transformer2DModel,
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


def get_ideogram4_6_sigmas(
    num_steps: int,
    width: int,
    height: int,
    mu: float = 1.0,
    std: float = 1.0,
    alpha: float = 0.5,
    device: torch.device | None = None,
) -> Tensor:
    """Resolution-aware LogitNormal schedule for Ideogram 4.6 dev (logsnr in [-15, 18])."""
    mean = mu + alpha * math.log((width * height) / (512 * 512))
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t_min = 1.0 / (1.0 + math.exp(0.5 * 18.0))
    t_max = 1.0 / (1.0 + math.exp(0.5 * (-15.0)))
    sigmas = (1.0 - t.clamp(t_min, t_max)).flip(0)
    sigmas[-1] = 0.0
    return sigmas.to(device=device, dtype=torch.float32)


def repack_reference_latent(latents_128: Tensor) -> tuple[Tensor, tuple[int, int]]:
    """Convert normalized patch_size=2 latent ``[B, 128, gh, gw]`` to Ideogram 4.6 reference tokens
    ``[B, ref_gh * ref_gw, 512]`` (``reference_patch_size = 4``, ``4*4*32 = 512``)."""
    # Undo patch_size=2 -> [B, 32, gh*2, gw*2]
    z32 = unpatchify_latents(latents_128, patch_size=2)
    b, ae_ch, lh, lw = z32.shape
    pad_h = (4 - (lh % 4)) % 4
    pad_w = (4 - (lw % 4)) % 4
    if pad_h or pad_w:
        z32 = torch.nn.functional.pad(z32, (0, pad_w, 0, pad_h), mode="replicate")
        _, _, lh, lw = z32.shape
    rgh, rgw = lh // 4, lw // 4
    # Match pipeline_ideogram4_6._encode_reference_image:
    # (B, 32, rgh, 4, rgw, 4) -> permute(0, 2, 4, 3, 5, 1) -> (B, rgh*rgw, 512)
    tokens = z32.view(b, ae_ch, rgh, 4, rgw, 4).permute(0, 2, 4, 3, 5, 1).reshape(b, rgh * rgw, 4 * 4 * ae_ch)
    return tokens, (rgh, rgw)


def reference_position_ids(
    grids: list[tuple[int, int]],
    start_position: int,
    device: torch.device,
) -> Tensor:
    """Compute (t, h, w) MRoPE position IDs for one or more reference images."""
    blocks = []
    next_start = 0
    for grid_h, grid_w in grids:
        offset = next_start + 1
        h_idx = torch.arange(grid_h, device=device).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w, device=device).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        blocks.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + offset)
        next_start = offset + max(grid_h, grid_w)
    pos = torch.cat(blocks, dim=0)
    return pos - int(pos.min().item()) + start_position


def predict_velocity_4_6(
    transformer: Ideogram4_6Transformer2DModel,
    latents: Tensor,
    t: Tensor,
    llm_features: Tensor,
    text_mask: Tensor,
    references: list[Tensor] | None = None,
) -> Tensor:
    """Run Ideogram 4.6 on packed ``[text | ref_latents | image]`` sequence.

    ``t=1`` is noise, ``t=0`` is clean; returns velocity ``noise - clean`` of shape ``[B, 128, gh, gw]``.
    """
    device = latents.device
    b, c, gh, gw = latents.shape
    num_img = gh * gw
    num_txt = llm_features.shape[1]

    ref_tokens_list: list[Tensor] = []
    ref_grids: list[tuple[int, int]] = []
    if references:
        for ref_lat in references:
            rtok, rgrid = repack_reference_latent(ref_lat.to(device=device, dtype=latents.dtype))
            if rtok.shape[0] == 1 and b > 1:
                rtok = rtok.expand(b, -1, -1)
            ref_tokens_list.append(rtok)
            ref_grids.append(rgrid)
    ref_cat = torch.cat(ref_tokens_list, dim=1) if ref_tokens_list else None
    num_ref = ref_cat.shape[1] if ref_cat is not None else 0

    cond_len = num_txt + num_ref
    seq_len = cond_len + num_img

    image_tokens = latents.permute(0, 2, 3, 1).reshape(b, num_img, c)
    text_mask_bool = text_mask.to(device) > 0
    text_mask_long = text_mask_bool.long()

    x = torch.cat([torch.zeros(b, cond_len, c, device=device, dtype=image_tokens.dtype), image_tokens], dim=1)
    llm_full = torch.cat(
        [llm_features, torch.zeros(b, num_ref + num_img, llm_features.shape[-1], device=device, dtype=llm_features.dtype)],
        dim=1,
    )
    ref_dim = transformer.config.ref_in_channels
    ref_full = torch.zeros(b, seq_len, ref_dim, device=device, dtype=image_tokens.dtype)
    if ref_cat is not None:
        ref_full[:, num_txt:cond_len] = ref_cat

    indicator = torch.zeros(b, seq_len, dtype=torch.long, device=device)
    indicator[:, :num_txt] = text_mask_long * LLM_TOKEN_INDICATOR
    if num_ref > 0:
        indicator[:, num_txt:cond_len] = INPUT_IMAGE_LATENT_INDICATOR
    indicator[:, cond_len:] = OUTPUT_IMAGE_INDICATOR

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

    if num_ref > 0:
        ref_pos_list = []
        for bi in range(b):
            n_t = int(text_mask_long[bi].sum().item())
            ref_pos_list.append(reference_position_ids(ref_grids, start_position=n_t, device=device))
        ref_pos_3d = torch.stack(ref_pos_list, dim=0)
        position_ids = torch.cat([text_pos_3d, ref_pos_3d, image_pos_3d], dim=1)
    else:
        position_ids = torch.cat([text_pos_3d, image_pos_3d], dim=1)

    out = transformer(
        llm_features=llm_full,
        x=x,
        ref_latents=ref_full,
        t=1.0 - t,
        position_ids=position_ids,
        segment_ids=segment_ids,
        indicator=indicator,
    )
    vel = out[:, cond_len:].reshape(b, gh, gw, c).permute(0, 3, 1, 2)
    return -vel


@torch.no_grad()
def sample_4_6(
    predict: Callable[[Tensor, Tensor, bool], Tensor],
    noise: Tensor,
    width: int,
    height: int,
    steps: int = 20,
    cfg: float = 1.0,
) -> Tensor:
    x = noise
    levels = get_ideogram4_6_sigmas(steps, width, height, device=x.device).tolist()
    for s_cur, s_nxt in zip(levels[:-1], levels[1:]):
        sigma = torch.tensor([s_cur], device=x.device, dtype=torch.float32)
        v = predict(x, sigma, True)
        if cfg > 1.0 + 1e-4:
            v_uncond = predict(x, sigma, False)
            v = v_uncond + cfg * (v - v_uncond)
        x = x + (s_nxt - s_cur) * v.to(x.dtype)
    return x
