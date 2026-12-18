"""Experimental H3 post-projection branch."""

import torch
from torch import nn
from torch.nn.functional import rms_norm


class LocalReferenceResidual(nn.Module):
    """Update target rows between H3 attention and its native AdaLN gate.

    h: out_proj result for the packed sequence. Each selected target row has a
    matching guide row, a temporal feature, and a visibility confidence.
    picture: pooled native picture state. An external tracker provides features
    on the target grid. This module does not consume output pixels or x0.
    """

    def __init__(self, width=5376, feature_dim=1024, rank=32):
        super().__init__()
        self.target = nn.Linear(width, rank, bias=False)
        self.guide = nn.Linear(width, rank, bias=False)
        self.picture = nn.Linear(width, rank, bias=False)
        self.track = nn.Linear(feature_dim, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(
        self, h, source_start, target_start, target_stop, picture, features, visibility
    ):
        n = target_stop - target_start
        if not (
            0
            <= source_start
            < source_start + n
            <= target_start
            < target_stop
            <= h.shape[0]
        ):
            raise ValueError(
                "Expected aligned source and target grids in packed H3 attention"
            )
        if (
            visibility.shape != (n,)
            or features.size(0) != n
            or picture.shape != (h.size(1),)
        ):
            raise ValueError("Invalid feature or visibility dimensions")
        i = (visibility > 0).nonzero().flatten()
        if not i.numel():
            return h

        def unit(x):
            return rms_norm(x.float(), (x.shape[-1],), eps=1e-6)

        hidden = self.target(unit(h[target_start + i])) + self.guide(
            unit(h[source_start + i])
        )
        hidden = hidden + self.picture(unit(picture)) + self.track(unit(features[i]))
        delta = self.up(torch.nn.functional.silu(hidden)) * visibility[i, None].clamp(
            0, 1
        ).to(h.dtype)
        return torch.index_add(h, 0, target_start + i, delta.to(h.dtype))
