"""Losses for promptable segmentation: one-to-one query matching, mask and presence terms."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = logits.sigmoid().flatten()
    t = target.float().flatten()
    return 1.0 - (2.0 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)


def focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    t = target.float()
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    p_t = p * t + (1 - p) * (1 - t)
    a_t = alpha * t + (1 - alpha) * (1 - t)
    return (a_t * ce * (1 - p_t) ** gamma).mean()


@torch.no_grad()
def match_query(mask_logits: torch.Tensor, query_logits: torch.Tensor, target: torch.Tensor) -> int:
    """Index of the query whose mask best fits ``target`` (dice cost plus a small score term)."""
    p = mask_logits.sigmoid().flatten(1)
    t = target.float().flatten()[None]
    dice = (2 * (p * t).sum(-1) + 1) / (p.sum(-1) + t.sum(-1) + 1)
    return int((dice + 0.1 * query_logits.sigmoid()).argmax().item())


def referring_loss(
    query_logits: torch.Tensor,  # [Q]
    mask_logits: torch.Tensor,  # [Q, h, w]
    presence_logit: torch.Tensor | None,
    target: torch.Tensor | None,  # [h, w] bool, None for an absent referent
    mask_weight: float = 1.0,
    score_weight: float = 1.0,
    presence_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """DETR-style single-referent loss; for an absent referent every score is pushed down."""
    labels = torch.zeros_like(query_logits)
    parts: dict[str, float] = {}
    total = query_logits.new_zeros(())
    if target is not None and bool(target.any()):
        j = match_query(mask_logits, query_logits, target)
        labels[j] = 1.0
        m_loss = focal_loss(mask_logits[j], target) * 20.0 + dice_loss(mask_logits[j], target)
        total = total + mask_weight * m_loss
        parts["mask"] = float(m_loss.detach())
    s_loss = focal_loss(query_logits, labels) * float(query_logits.numel()) / 10.0
    total = total + score_weight * s_loss
    parts["score"] = float(s_loss.detach())
    if presence_logit is not None:
        pres_t = torch.tensor(1.0 if labels.any() else 0.0, device=presence_logit.device)
        p_loss = F.binary_cross_entropy_with_logits(presence_logit, pres_t)
        total = total + presence_weight * p_loss
        parts["presence"] = float(p_loss.detach())
    return total, parts
