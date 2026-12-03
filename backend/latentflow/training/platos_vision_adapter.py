"""Native vision-tower LoRA and visual projection against paired frozen visual tokens."""

import random

import torch

from latentflow.models.common.lora import LoRALinear, inject_lora
from latentflow.models.qwen3_vl.preprocess import prepare
from latentflow.training.platos_optimizer import adapter_optimizer


def visual_features(tower, image, device, max_pixels):
    patches, grid = prepare(image, max_pixels)
    dtype = next(tower.parameters()).dtype
    return tower(patches.to(device=device, dtype=dtype), grid)[0]


def train_vision_adapter(tower, images, targets, key, *, device, steps, rank, alpha, learning_rate,
                         max_pixels=256 * 256, should_stop=lambda: False, on_step=lambda step, loss: None):
    if not images or len(images) != len(targets) or steps < 1:
        raise ValueError("Vision adapter training needs paired images, visual targets and optimizer steps.")
    parameters = inject_lora(tower, [r"attn\.(qkv|proj)$"], rank, alpha, device=device)
    projection = torch.nn.Parameter((key.R.float() * key.scale.float()).to(device))
    donor_mean, target_mean = key.donor_mean.float().to(device), key.target_mean.float().to(device)
    optimizer = adapter_optimizer(parameters, projection, learning_rate)
    completed = 0
    for step in range(1, steps + 1):
        if should_stop():
            break
        index = random.randrange(len(images))
        optimizer.zero_grad(set_to_none=True)
        features = visual_features(tower, images[index], device, max_pixels).float()
        prediction = (features - donor_mean) @ projection + target_mean
        target = targets[index].to(device).float()
        if prediction.shape != target.shape:
            raise RuntimeError(f"Paired vision token layouts differ: {prediction.shape} versus {target.shape}.")
        loss = torch.nn.functional.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Vision adapter loss became non-finite.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*parameters, projection], 1.)
        optimizer.step()
        completed += 1
        on_step(step, float(loss.detach()))
    if not completed:
        raise RuntimeError("Vision training stopped before its first update; no bundle exported.")
    pairs = {f"visual.{name}": (module.lora_down.detach().cpu(), module.lora_up.detach().cpu())
             for name, module in tower.named_modules() if isinstance(module, LoRALinear)}
    key.R = projection.detach().cpu().to(key.R.dtype).contiguous()
    key.scale = torch.ones_like(key.scale)
    key.metadata.update(vision_adapter_steps=str(completed), scale="1.0")
    return pairs
