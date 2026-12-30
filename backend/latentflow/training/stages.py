"""Tells the UI which node is doing work right now.

Nothing here is decorative: ``enter`` is called by the training loop immediately before the
corresponding computation, from the worker thread that performs it.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable

from latentflow.core.types import CompiledPlan

#: stage -> node types that can represent it, most specific first
STAGES: dict[str, tuple[str, ...]] = {
    "route_data": ("dataset_switch",),
    "load_data": ("dataset_loader", "load_image"),
    "augment": ("dataset_augment",),
    "encode_image": ("vae_encoder", "latent_cache", "segmentation_model"),
    "encode_text": ("text_encoder", "latent_cache"),
    "read_prompts": ("text_embeddings", "prompt_set"),
    "load_model": ("dit_model", "arch_compile", "segmentation_model"),
    "attach_lora": ("lora_adapter", "patch_plan", "dit_model"),
    "fit_key": ("spatial_key", "merged_middle"),
    "match": ("spatial_key", "merged_middle", "trainer_engine"),
    "timestep": ("noise_schedule_switch", "noise_scheduler"),
    "adapt": ("tensor_adapter",),
    "forward": ("dit_model", "arch_train_scratch", "segmentation_model"),
    "loss": ("dmd2_distillation", "loss_gate", "custom_loss", "segmentation_loss", "trainer_engine", "arch_train_scratch"),
    "backward": ("dit_model", "arch_train_scratch", "tensor_adapter"),
    "schedule": ("lr_scheduler",),
    "optimize": ("optimizer", "trainer_engine", "arch_train_scratch"),
    "sample": ("noise_clips", "sample_generator", "arch_sample", "trainer_engine", "arch_train_scratch"),
    "decode": ("vae_decoder", "sample_generator", "arch_sample"),
    "validate": ("validation_evaluator", "trainer_engine"),
    "prior": ("base_distillation", "prior_preservation"),
    "language_forward": ("llm_model",),
    "llm_sft_loss": ("llm_sft_loss",),
    "llm_alignment_objective": ("llm_alignment_objective",),
    "llm_grpo": ("llm_grpo",),
    "llm_reward_model": ("llm_reward_model",),
    "llm_ppo": ("llm_ppo",),
    "language_optimizer": ("optimizer", "llm_sft_loss", "llm_alignment_objective", "llm_grpo", "llm_ppo", "llm_reward_model"),
    "checkpoint": ("checkpoint_sync", "trainer_engine", "arch_train_scratch"),
    "guard": ("training_guard",),
}


def resolve_stage_node(plan: CompiledPlan, stage: str) -> str | None:
    """Resolve the active node_id for a given pipeline stage across any LatentFlow graph."""
    by_type: dict[str, str] = {}
    for node_id, node in plan.nodes_by_id.items():
        by_type.setdefault(node.type, node_id)
    return next((by_type[t] for t in STAGES.get(stage, ()) if t in by_type), None)


class StageReporter:
    def __init__(self, loop: asyncio.AbstractEventLoop, plan: CompiledPlan, session: Any,
                 broadcast: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self._loop, self._session, self._broadcast = loop, session, broadcast
        by_type: dict[str, str] = {}
        for node_id, node in plan.nodes_by_id.items():
            by_type.setdefault(node.type, node_id)
        self.nodes = {stage: next((by_type[t] for t in types if t in by_type), None) for stage, types in STAGES.items()}
        self.active_node_id: str | None = None
        self._current: str | None = None
        self._since = time.perf_counter()
        self._spent: dict[str, float] = {}

    def _close(self) -> None:
        now = time.perf_counter()
        if self._current is not None:
            self._spent[self._current] = self._spent.get(self._current, 0.0) + (now - self._since) * 1000.0
        self._since = now

    def drain(self) -> dict[str, float]:
        """Milliseconds spent per node since the last call."""
        self._close()
        spent, self._spent = self._spent, {}
        return spent

    def enter(self, stage: str, step: int = 0) -> None:
        """Safe to call from any thread. Stages without a node in the graph are skipped."""
        node_id = self.nodes.get(stage)
        self.active_node_id = node_id
        if node_id is None or node_id == self._current:
            return
        self._close()
        self._current = node_id
        event = {"type": "node_pulse", "node_id": node_id, "step": step, "stage": stage}
        if self._session is not None:
            event.update(tab_id=self._session.tab_id, run_id=self._session.run_id)
        asyncio.run_coroutine_threadsafe(self._broadcast(event), self._loop)
