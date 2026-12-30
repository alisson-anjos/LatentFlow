"""DMD2 (Distribution Matching Distillation): teaches a LoRA to generate in a few steps, from prompts alone.

``settings`` reads the nodes, ``inputs`` the prompts, ``roles`` keeps the three sets of adapter weights, ``objective``
has the mathematics and ``run`` is the training. What is special about a model stays in its backend (``few_step_*``).
"""

from latentflow.training.dmd2.settings import dmd2_node

__all__ = ["dmd2_node"]
