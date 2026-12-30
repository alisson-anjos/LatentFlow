"""The settings of a DMD2 training, read from its nodes."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from latentflow.core.types import CompiledPlan, GraphNode


@dataclass(frozen=True)
class Stream:
    """One thing that the model generates, with its own noise schedule."""

    name: str
    shift: float
    is_sound: bool = False

    def level(self, u: float) -> float:
        return self.shift * u / (1.0 + (self.shift - 1.0) * u)

    def position(self, level: float) -> float:
        return level / (self.shift - (self.shift - 1.0) * level)


@dataclass(frozen=True)
class Clip:
    width: int
    height: int
    seconds: float
    fps: float
    weight: float = 1.0

    def __str__(self) -> str:
        return f"{self.width}x{self.height} {self.seconds:g}s {self.fps:g}fps"


_CLIP = re.compile(r"^(\d+)\s*[x×]\s*(\d+)\s+([\d.]+)\s*s\s+([\d.]+)\s*fps(?:\s+[x×]?\s*([\d.]+))?$", re.IGNORECASE)


def parse_clips(text: str) -> tuple[Clip, ...]:
    """One clip per line: ``448x256 3.3s 12.5fps 2`` (the last number is how often it is drawn, 1 when missing)."""
    clips = []
    for line in filter(None, (raw.strip() for raw in str(text or "").splitlines())):
        found = _CLIP.match(line)
        if not found:
            raise ValueError(f"Noise Clips: cannot read '{line}'. Write one clip per line, such as '640x352 3.3s 12.5fps 1'.")
        width, height, seconds, fps, weight = found.groups()
        clip = Clip(int(width), int(height), float(seconds), float(fps), float(weight or 1))
        if min(clip.width, clip.height, clip.seconds, clip.fps, clip.weight) <= 0:
            raise ValueError(f"Noise Clips: every number must be above 0 in '{line}'.")
        clips.append(clip)
    if not clips:
        raise ValueError("Noise Clips: write at least one clip, such as '640x352 3.3s 12.5fps'.")
    return tuple(clips)


def draw_clip(clips: tuple[Clip, ...], rng: random.Random) -> Clip:
    return rng.choices(clips, weights=[clip.weight for clip in clips])[0]


def parse_steps(text: str) -> tuple[int, ...]:
    try:
        steps = tuple(int(part) for part in str(text).replace(";", ",").split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(f"DMD2: 'Generation Steps' must be whole numbers, such as '6, 8' (found '{text}').") from exc
    if not steps or min(steps) < 1:
        raise ValueError("DMD2: 'Generation Steps' needs at least one number, such as '6, 8'.")
    return steps


@dataclass(frozen=True)
class Dmd2Settings:
    steps: tuple[int, ...] = (6, 8)
    fake_lr: float = 1.2e-4
    fake_updates: int = 2
    rounds: int = 2  # rounds of fake updates per generator update
    warmup: int = 0  # 0: automatic
    ema: float = 0.92
    clamp: float = 3.0
    noise_min: float = 0.05
    noise_max: float = 0.78
    even_share: float = 0.0
    sound_weight: float = 0.8
    learn_blocks: str = ""
    learn_modules: str = ""
    keep_start: float = 0.0
    fake_lora: str = ""
    seed: int = 42

    def warmup_rounds(self, continues: bool, has_fake: bool) -> int:
        """The fake score first has to learn what the generator makes. A LoRA that is already good makes something
        far from the base model, so it takes longer."""
        if has_fake:
            return 0
        return self.warmup or (20 if continues else 6)

    @classmethod
    def of(cls, p: dict[str, Any]) -> "Dmd2Settings":
        d = cls()

        def number(name: str, default: float) -> float:
            value = p.get(name)
            return float(default if value is None or value == "" else value)

        found = cls(
            steps=parse_steps(p.get("generation_steps") or "6, 8"), fake_lr=number("fake_learning_rate", d.fake_lr),
            fake_updates=max(1, int(number("fake_updates", d.fake_updates))), rounds=max(1, int(number("rounds_per_step", d.rounds))),
            warmup=max(0, int(number("warmup_rounds", 0))), ema=number("ema_decay", d.ema), clamp=number("gradient_clamp", d.clamp),
            noise_min=number("noise_min", d.noise_min), noise_max=number("noise_max", d.noise_max),
            even_share=number("even_noise_share", 0.0), sound_weight=number("sound_weight", d.sound_weight),
            learn_blocks=str(p.get("learn_blocks") or "").strip(), learn_modules=str(p.get("learn_modules") or "").strip(),
            keep_start=number("keep_start", 0.0), fake_lora=str(p.get("fake_lora_path") or "").strip(), seed=int(number("seed", d.seed)),
        )
        if not 0 <= found.noise_min < found.noise_max <= 1:
            raise ValueError("DMD2: 'Lowest Noise' must be below 'Highest Noise', both between 0 and 1.")
        return found


def _only(plan: CompiledPlan, kind: str) -> GraphNode | None:
    linked = {e.source for e in plan.edges}
    nodes = [n for node_id, n in plan.nodes_by_id.items() if n.type == kind and node_id in linked]
    if len(nodes) > 1:
        raise ValueError(f"A DMD2 training uses one '{kind}' node, this workflow has {len(nodes)}.")
    return nodes[0] if nodes else None


def dmd2_node(plan: CompiledPlan) -> GraphNode | None:
    """The DMD2 Distillation node that drives the Trainer Engine, if there is one."""
    node = _only(plan, "dmd2_distillation")
    if node is None:
        return None
    drives = any(e.source == node.id and plan.nodes_by_id[e.target].type == "trainer_engine" for e in plan.edges)
    return node if drives else None


def clips_of(plan: CompiledPlan) -> tuple[Clip, ...]:
    node = _only(plan, "noise_clips")
    if node is None:
        raise ValueError("DMD2: connect a Noise Clips node to the Noisy Latent input of the Generative Backbone.")
    return parse_clips(node.params.get("clips") or "")
