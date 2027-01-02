"""The settings of a DMD2 training, read from its nodes."""

from __future__ import annotations

import random
import math
import re
from dataclasses import dataclass, replace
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


def parse_levels(text: str) -> dict[int, str]:
    """``4: shift 5, 6: logsnr``: the noise levels for a number of steps. Steps without an entry use the model's own shift."""
    found: dict[int, str] = {}
    for part in filter(None, (raw.strip().lower() for raw in re.split(r"[,;\n]", str(text or "")))):
        match = re.match(r"^(\d+)\s*:\s*(model|logsnr|shift\s*\d+(?:\.\d+)?)$", part)
        if not match or (match[2].startswith("shift") and float(match[2][5:]) <= 0) or (match[2] == "logsnr" and int(match[1]) < 3):
            raise ValueError(f"DMD2: cannot read '{part}' in 'Noise Levels per Steps'. Write for example '4: shift 5, 6: logsnr'.")
        found[int(match[1])] = match[2]
    return found


def step_levels(steps: int, streams: tuple[Stream, ...], levels: str = "") -> list[list[float]]:
    """The noise of every stream before each step, and 0 at the end. ``shift`` changes the first stream only, as the
    video shift of the sampler does; ``logsnr`` is the grid of the sampler ``unipc2_bh2_logsnr``."""
    kind = parse_levels(levels).get(steps, "model")
    u = [1.0 - i / steps for i in range(steps + 1)]
    if kind == "logsnr":
        bound = math.log(15)
        u = [1.0, *(1 / (1 + math.exp(2 * bound * i / (steps - 2) - bound)) for i in range(steps - 1)), 0.0]
    if kind.startswith("shift"):
        streams = (replace(streams[0], shift=float(kind[5:])), *streams[1:])
    return [[stream.level(x) for stream in streams] for x in u]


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
    # --- F1 / gc558 extensions (all off by default for 100% backward compatibility) ---
    phased: bool = False                    # 2 student banks: student_high (t >= phase_split_t) + student_low (t < split)
    phase_split_t: float = 0.88             # exact noise threshold splitting high-motion vs low-detail banks
    learn_phase: str = "both"               # which student bank learns: "both", "high" or "low"; the other one stays as it is
    resume_warmup: int = 0                  # critic rounds before the first student step of a resumed run
    audio_anchor_weight: float = 0.0        # AudioAnchor MSE weight against frozen teacher audio prediction
    video_gan_weight: float = 0.0           # Video-only critic GAN weight (adv_vjp_norm_a is strictly 0.0)
    critic_gan_lr: float = 1e-4             # learning rate for VideoCriticHead
    real_latents_path: str = ""             # folder or .tar of teacher/real pair_*.safetensors (Warm-Start + Video GAN)
    warmstart_steps: int = 0                # Stage 1 ODE / Reflow warm-start steps before DMD2
    warmstart_lr: float = 3e-5              # Stage 1 peak learning rate (linearly warmed up from 0.02x)
    i2v_ratio: float = 0.0                  # fraction of steps conditioned on clean frame 0 from real pairs
    real_start_ratio: float = 0.0           # fraction of steps where the student finishes a partly noised real clip
    levels: str = ""                        # noise levels per number of steps, such as "4: shift 5, 6: logsnr"
    grpo_steps: int = 0                     # Stage 3 Flow-GRPO RL polish steps after DMD2
    grpo_group_size: int = 4                # G stochastic rollouts per prompt
    grpo_kl_weight: float = 0.02            # KL video anchor against Stage 2 DMD2 reference
    grpo_min_sde_next_t: float = 0.05       # --min-sde-next-t floor for SDE transitions
    grpo_lr: float = 5e-6                   # Stage 3 Flow-GRPO learning rate
    grpo_reward_weights: str = "sharpness=0.5,motion=0.5,audio_energy=0.2"

    def warmup_rounds(self, continues: bool, has_fake: bool) -> int:
        """The fake score first has to learn what the generator makes. A LoRA that is already good makes something
        far from the base model, so it takes longer."""
        if has_fake:
            return self.resume_warmup
        return self.warmup or (20 if continues else 6)

    @classmethod
    def of(cls, p: dict[str, Any]) -> "Dmd2Settings":
        d = cls()

        def number(name: str, default: float) -> float:
            value = p.get(name)
            return float(default if value is None or value == "" else value)

        def flag(name: str, default: bool) -> bool:
            value = p.get(name)
            if value is None or value == "":
                return default
            return bool(value) if not isinstance(value, str) else value.strip().lower() in ("1", "true", "yes", "on")

        found = cls(
            steps=parse_steps(p.get("generation_steps") or "6, 8"), fake_lr=number("fake_learning_rate", d.fake_lr),
            fake_updates=max(1, int(number("fake_updates", d.fake_updates))), rounds=max(1, int(number("rounds_per_step", d.rounds))),
            warmup=max(0, int(number("warmup_rounds", 0))), ema=number("ema_decay", d.ema), clamp=number("gradient_clamp", d.clamp),
            noise_min=number("noise_min", d.noise_min), noise_max=number("noise_max", d.noise_max),
            even_share=number("even_noise_share", 0.0), sound_weight=number("sound_weight", d.sound_weight),
            learn_blocks=str(p.get("learn_blocks") or "").strip(), learn_modules=str(p.get("learn_modules") or "").strip(),
            keep_start=number("keep_start", 0.0), fake_lora=str(p.get("fake_lora_path") or "").strip(), seed=int(number("seed", d.seed)),
            phased=flag("phased", d.phased),
            phase_split_t=number("phase_split_t", d.phase_split_t),
            learn_phase=str(p.get("learn_phase") or d.learn_phase).strip().lower(),
            resume_warmup=max(0, int(number("resume_warmup_rounds", d.resume_warmup))),
            audio_anchor_weight=max(0.0, number("audio_anchor_weight", d.audio_anchor_weight)),
            video_gan_weight=max(0.0, number("video_gan_weight", d.video_gan_weight)),
            critic_gan_lr=number("critic_gan_lr", d.critic_gan_lr),
            real_latents_path=str(p.get("real_latents_path") or "").strip(),
            warmstart_steps=max(0, int(number("warmstart_steps", d.warmstart_steps))),
            warmstart_lr=number("warmstart_lr", d.warmstart_lr),
            i2v_ratio=min(1.0, max(0.0, number("i2v_ratio", d.i2v_ratio))),
            real_start_ratio=min(1.0, max(0.0, number("real_start_ratio", d.real_start_ratio))),
            levels=str(p.get("step_noise_levels") or "").strip(),
            grpo_steps=max(0, int(number("grpo_steps", d.grpo_steps))),
            grpo_group_size=max(2, int(number("grpo_group_size", d.grpo_group_size))),
            grpo_kl_weight=max(0.0, number("grpo_kl_weight", d.grpo_kl_weight)),
            grpo_min_sde_next_t=min(0.95, max(0.0, number("grpo_min_sde_next_t", d.grpo_min_sde_next_t))),
            grpo_lr=number("grpo_lr", d.grpo_lr),
            grpo_reward_weights=str(p.get("grpo_reward_weights") or d.grpo_reward_weights).strip(),
        )
        parse_levels(found.levels)
        if not 0 <= found.noise_min < found.noise_max <= 1:
            raise ValueError("DMD2: 'Lowest Noise' must be below 'Highest Noise', both between 0 and 1.")
        if found.learn_phase not in ("both", "high", "low"):
            raise ValueError("DMD2: 'Phase That Learns' must be both, high or low.")
        if not 0.05 <= found.phase_split_t <= 0.99:
            raise ValueError("DMD2: 'Phase Split t' must be between 0.05 and 0.99.")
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
