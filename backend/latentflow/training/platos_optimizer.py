"""Optimizer for a PK-LoRA bundle: fresh adapters beside a projection that already fits."""

import torch


def adapter_optimizer(adapters, projection, learning_rate):
    """Adam moves every weight by about the learning rate per step, whatever its size. The ridge projection's
    entries are far smaller than that rate, so its own rate is relative to their size and it is not decayed."""
    size = float(projection.detach().float().pow(2).mean().sqrt())
    return torch.optim.AdamW([{"params": list(adapters)},
                              {"params": [projection], "lr": learning_rate * size, "weight_decay": 0.0}],
                             lr=learning_rate)
