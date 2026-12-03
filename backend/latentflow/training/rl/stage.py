"""Reads the RL Objective of a graph and runs one rollout, scoring and policy update when it is due."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from latentflow.core.cancel import check
from latentflow.core.types import CompiledPlan, GraphNode
from latentflow.models.common.lora import lora_disabled
from latentflow.training.rl import grpo
from latentflow.training.rl.judge import Judge

#: the part of the predicted noise that is drawn anew at every transition
ETA = 0.4


@dataclass
class Round:
    rewards: list[float]
    policy: float
    divergence: float
    pictures: list[tuple[float, Any, str]] = field(default_factory=list)  # (reward, image, prompt)
    notes: list[str] = field(default_factory=list)


class RlStage:
    def __init__(self, objective: GraphNode, judge: GraphNode) -> None:
        self.node_id, self.judge_id = objective.id, judge.id
        self.weight = float(objective.params.get("reward_weight", 0.25))
        self.beta = float(objective.params.get("kl_beta", 0.04))
        self.group = max(2, int(objective.params.get("group_size", 4)))
        self.every = max(1, int(judge.params.get("eval_every", 5)))
        self.judge = Judge(judge)
        self.latest: Round | None = None

    def due(self, step: int) -> bool:
        return step % self.every == 0

    def run(self, step: int, backend: Any, latent_shape: torch.Size, conditioning: dict, references: list, prompt: str,
            folder: Path, backward: Callable[[torch.Tensor], None]) -> Round:
        """Sample a group, score it and add the policy gradient to the trainable weights."""
        with backend.assistant_off():  # the policy is the model as it will be used
            return self._round(step, backend, latent_shape, conditioning, references, prompt, folder, backward)

    def _round(self, step: int, backend: Any, latent_shape: torch.Size, conditioning: dict, references: list, prompt: str,
               folder: Path, backward: Callable[[torch.Tensor], None]) -> Round:
        extra = {"references": references} if references else {}

        def velocity(latent: torch.Tensor, level: float) -> torch.Tensor:
            sigma = torch.tensor([level], device=backend.device, dtype=torch.float32)
            return backend.predict(latent.to(backend.dtype), sigma, conditioning, **extra).float()

        def base_velocity(latent: torch.Tensor, level: float) -> torch.Tensor:
            with lora_disabled(backend.transformer):
                return velocity(latent, level)

        folder.mkdir(parents=True, exist_ok=True)
        generator = torch.Generator("cpu").manual_seed(1000003 * step)
        samples, result = [], Round([], 0.0, 0.0)
        for number in range(self.group):
            check()
            with torch.no_grad():
                noise = torch.randn(latent_shape, generator=generator).to(backend.device)
                final, transitions = grpo.rollout(velocity, noise, backend.rollout_levels(), ETA, generator)
            image = backend.decode_latent(final)
            path = folder / f"step{step:06d}_{number}.png"
            image.save(path)
            reward, note = self.judge.score(path, prompt)
            result.notes.append(f"sample {number + 1}: {'no score' if reward is None else f'{reward:g}/10'} ({note})")
            if reward is not None:
                samples.append(transitions)
                result.rewards.append(reward)
                result.pictures.append((reward, image, prompt))
        if len(samples) >= 2:
            for transitions, advantage in zip(samples, grpo.advantages(result.rewards)):
                check()
                chosen = random.choice(transitions)  # one transition per sample keeps the memory flat
                policy, divergence = grpo.policy_loss(velocity, base_velocity, chosen, advantage, ETA)
                backward(self.weight * (policy + self.beta * divergence) / len(samples))
                result.policy += float(policy.detach()) / len(samples)
                result.divergence += float(divergence.detach()) / len(samples)
        self.latest = result
        return result

    def terms(self, result: Round) -> dict[str, dict[str, Any]]:
        mean = sum(result.rewards) / len(result.rewards) if result.rewards else 0.0
        total = result.policy + self.beta * result.divergence
        return {
            self.node_id: {"label": "RL policy", "card": "Policy loss", "color": "#f43f5e", "raw": result.policy,
                           "weight": self.weight, "weighted": self.weight * total},
            self.judge_id: {"label": "VLM reward", "card": "Mean reward", "color": "#f59e0b", "raw": mean,
                            "weight": 0.0, "weighted": 0.0},
        }

    def close(self) -> None:
        self.judge.close()


def build_rl_stage(plan: CompiledPlan) -> RlStage | None:
    objective = next((n for n in plan.nodes_by_id.values() if n.type == "rl_objective"), None)
    if objective is None:
        return None
    source = next((plan.nodes_by_id[e.source] for e in plan.edges
                   if e.target == objective.id and e.target_handle == "reward"), None)
    if source is None or source.params.get("role") != "rl_reward_judge":
        raise RuntimeError("RL Objective: connect the reward of a VLM node in the 'rl_reward_judge' role.")
    return RlStage(objective, source)
