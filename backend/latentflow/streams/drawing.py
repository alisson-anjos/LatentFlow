"""Pairs for training realism: the real clip as the target, a drawing of it as its guide."""

from __future__ import annotations

from latentflow.streams.base import stream_node
from latentflow.streams.melt import melt_clip
from latentflow.streams.pairs import GuidePairs, pair_params
from latentflow.transforms.base import number


@stream_node
class DrawingPairs(GuidePairs):
    name, title = "video_drawing", "Drawing Pairs"
    description = ("Turns each real clip into a flat drawing, aligned with it, and uses the drawing as the guide of the real clip. The guide has "
                   "no texture, so a LoRA trained on the pairs learns to invent real skin, hair and cloth: sharpness and realism.")
    icon = "brush"
    params = pair_params("drawing_pairs", (
        number("simplify", "Simplify", 1.0, 0.3, 3.0, 0.05, description="How much texture is removed. 1 leaves shapes, colours and expressions; higher "
               "turns small things into plain areas."),
        number("ink", "Outlines", 0.75, 0.0, 1.0, 0.05, description="Darkness of the lines around shapes. It varies between clips, and a third of "
               "them get none, so the LoRA does not depend on lines. 0 turns them off."),
        number("melted_share", "Melted Share", 0.0, 0.0, 1.0, 0.05, description="Part of the clips that get melted detail, crumbs and motion streaks "
               "instead of a drawing, like the artifacts of a fast video model. 0.3 means about 3 in 10."),
    ))

    def change(self, frames, p, rng, device):
        from latentflow.engine.drawing import drawing, random_style

        if rng.random() < p["melted_share"]:
            return melt_clip(frames, (0.5, 1.2), 0.5, 1.6, rng, device)
        return drawing(frames, random_style(rng, p["simplify"], p["ink"]), device)
