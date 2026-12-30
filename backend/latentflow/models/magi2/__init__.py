"""MAGI-2 (482B mixture of experts, video and sound): the model, its weights and its LoRA files. See NOTICE and LICENSE."""

from latentflow.models.magi2.config import Magi2Config
from latentflow.models.magi2.transformer import Magi2Transformer

__all__ = ["Magi2Config", "Magi2Transformer"]
