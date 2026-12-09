"""Trainable coupling from Molmo3 instance states to SAM 3.1 prompts.

Per Molmo3 instance it reads three internal signals:

- the hidden states at ``<|SEG_MASK|>`` and at the ``<|POINT_PATCH|>`` that chose its anchor:
  Molmo3's own query for "this instance", already conditioned on the prompt (any language) and on
  reference images;
- the soft native mask that query scores over the target image;
- the presence probability of the pointing head.

and turns them into SAM prompt tokens: ``n_query_tokens`` projected from the two hidden states,
plus one token pooled from SAM's own image features with the native mask as soft weights (the
soft counterpart of SAM's box/point pooling, without coordinates). A zero-initialised conv turns
the native mask into a dense map added to SAM's image features, so an untrained fusion leaves the
image side exactly as SAM sees it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _logit(p: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    p = p.clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)


class GroundingPromptAdapter(nn.Module):
    format_name = "grounding_prompt_adapter_v1"

    def __init__(self, d_molmo: int = 2560, d_sam: int = 256, n_query_tokens: int = 4, hidden: int = 1024, token_rms: float = 1.0):
        super().__init__()
        self.d_molmo, self.d_sam, self.n_query_tokens, self.hidden = d_molmo, d_sam, n_query_tokens, hidden
        self.query_proj = nn.Sequential(
            nn.LayerNorm(2 * d_molmo),
            nn.Linear(2 * d_molmo, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_query_tokens * d_sam),
        )
        self.pool_proj = nn.Sequential(nn.LayerNorm(2 * d_sam), nn.Linear(2 * d_sam, d_sam), nn.GELU(), nn.Linear(d_sam, d_sam))
        self.type_emb = nn.Parameter(torch.randn(n_query_tokens + 1, d_sam) * 0.02)
        self.presence_emb = nn.Parameter(torch.zeros(d_sam))
        self.token_norm = nn.LayerNorm(d_sam)
        self.token_scale = nn.Parameter(torch.tensor(float(token_rms)))
        self.pool_temperature = nn.Parameter(torch.tensor(1.0))
        self.dense = nn.Sequential(nn.Conv2d(2, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, d_sam, 1))
        nn.init.zeros_(self.dense[-1].weight)
        nn.init.zeros_(self.dense[-1].bias)

    def config(self) -> dict[str, int | float]:
        return {"d_molmo": self.d_molmo, "d_sam": self.d_sam, "n_query_tokens": self.n_query_tokens, "hidden": self.hidden}

    def instance_tokens(
        self,
        query: torch.Tensor,  # [d_molmo]
        point_query: torch.Tensor,  # [d_molmo]
        prior: torch.Tensor,  # [H, W] soft native mask on SAM's feature grid
        presence: torch.Tensor,  # scalar probability
        sam_feat: torch.Tensor,  # [1, C, H, W]
        sam_pos: torch.Tensor,  # [1, C, H, W]
    ) -> torch.Tensor:
        """``[n_query_tokens + 1, d_sam]`` prompt tokens for one instance."""
        q = self.query_proj(torch.cat([query, point_query], -1).float()).view(self.n_query_tokens, self.d_sam)
        weights = F.softmax((_logit(prior.float()) / self.pool_temperature.clamp(min=0.05)).flatten(), dim=0)
        feat = sam_feat[0].float().flatten(1)  # [C, HW]
        pos = sam_pos[0].float().flatten(1)
        pooled = self.pool_proj(torch.cat([feat @ weights, pos @ weights], -1))
        tokens = torch.cat([q, pooled[None]], 0) + self.type_emb
        tokens = tokens + self.presence_emb * _logit(presence.float()).clamp(-8.0, 8.0)
        return self.token_norm(tokens) * self.token_scale

    def dense_prior(self, priors: list[torch.Tensor]) -> torch.Tensor | None:
        """Union of the instances' native masks -> ``[1, d_sam, H, W]`` added to SAM's features."""
        if not priors:
            return None
        union = torch.stack([p.float() for p in priors], 0).amax(0)
        x = torch.stack([union, _logit(union) / 8.0], 0)[None]
        return self.dense(x)

    def forward(self, instances: list[dict], sam_feat: torch.Tensor, sam_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """All instances -> (prompt ``[S, 1, d_sam]``, dense ``[1, d_sam, H, W]`` or None)."""
        tokens = [
            self.instance_tokens(i["query"], i["point_query"], i["prior"], i["presence"], sam_feat, sam_pos) for i in instances
        ]
        prompt = torch.cat(tokens, 0)[:, None, :]
        return prompt, self.dense_prior([i["prior"] for i in instances])
