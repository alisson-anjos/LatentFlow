"""Reinforcement learning on top of a flow matching trainer: the model samples, a judge scores, the LoRA is
pushed towards the better samples."""

from latentflow.training.rl.stage import RlStage, build_rl_stage

__all__ = ["RlStage", "build_rl_stage"]
