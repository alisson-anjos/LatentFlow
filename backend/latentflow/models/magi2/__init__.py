"""Pure-PyTorch MAGI-2 (482B MoE audio-video diffusion transformer) for W4A8 LoRA training."""

from latentflow.models.magi2.transformer import Magi2Config, Magi2Transformer

__all__ = ["Magi2Config", "Magi2Transformer"]
