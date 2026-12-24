"""Pairs for training a repair: the sharp clip as the target, the same clip with melted detail as its guide."""

from __future__ import annotations

import threading

from latentflow.streams.base import stream_node
from latentflow.streams.pairs import GuidePairs, pair_params
from latentflow.transforms.base import number

_GPU = threading.Lock()  # clips are read and written side by side, but melted one at a time


def melt_clip(frames, strength: tuple[float, float], crumble: float, streak: float, rng, device: str):
    from latentflow.engine.detail_melt import melt

    with _GPU:
        return melt(frames, rng.uniform(*strength), rng.randrange(2**31), crumble * rng.uniform(0.5, 1.5), streak * rng.uniform(0.5, 1.5), device)


@stream_node
class MeltDetail(GuidePairs):
    name, title = "video_melt_detail", "Melted Detail Pairs"
    description = ("Copies each clip with its small detail out of place, as video models on merged (1x4x4) tokens draw it, and "
                   "uses that copy as the guide of the sharp clip. Training on the pairs teaches a LoRA to repair the effect.")
    icon = "droplets"
    params = pair_params("melted_pairs", (
        number("strength_min", "Weakest Effect", 0.4, 0.0, 4.0, 0.05, description="Every clip gets a strength between the two values. 1 is the effect measured on MiniMax-H3."),
        number("strength_max", "Strongest Effect", 1.1, 0.0, 4.0, 0.05, description="Upper end of the strength. Above about 1.3 straight lines turn into waves."),
        number("crumble", "Crumbling", 0.4, 0.0, 3.0, 0.05, description="Tears edges and fine texture into crumbs, in patches and mostly where "
               "things move. 0 only displaces the detail."),
        number("streak", "Motion Streaks", 0.0, 0.0, 3.0, 0.05, description="Draws fine lines along the motion, like a comb, where textured things "
               "move fast. 0 turns them off."),
    ))

    def check(self, p) -> None:
        if p["strength_min"] > p["strength_max"]:
            raise ValueError("Melted Detail Pairs: the weakest effect is above the strongest one.")

    def change(self, frames, p, rng, device):
        return melt_clip(frames, (p["strength_min"], p["strength_max"]), p["crumble"], p["streak"], rng, device)
