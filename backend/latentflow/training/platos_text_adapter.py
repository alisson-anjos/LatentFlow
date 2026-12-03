"""Train native text-encoder LoRA and its projection against frozen target features."""

import random

import torch

from latentflow.models.common.lora import LoRALinear, inject_lora
from latentflow.training.platos_optimizer import adapter_optimizer


@torch.no_grad()
def text_error(encoder, prompts, targets, layers, key, max_tokens=256):
    """Mean squared error of the key on prompts, through the encoder as it is now (adapters included)."""
    device = encoder.device
    R, donor_mean = (key.R.float() * key.scale.float()).to(device), key.donor_mean.float().to(device)
    errors = []
    for prompt, target in zip(prompts, targets):
        ids, _ = encoder.tokenize(prompt, max_tokens)
        states = encoder.batch_states_grad([ids], layers)
        features = torch.cat([layer[0].float() for layer in states], dim=-1).mean(dim=0)
        prediction = (features - donor_mean) @ R + key.target_mean.float().to(device)
        errors.append(float(torch.nn.functional.mse_loss(prediction, target.to(device).float().reshape(-1))))
    return sum(errors) / len(errors)


def train_text_adapter(encoder, prompts, targets, layers, key, *, steps, rank, alpha, learning_rate,
                       max_tokens=256, should_stop=lambda: False, on_step=lambda step, loss: None):
    if not prompts or len(prompts) != len(targets):
        raise ValueError("Every calibration prompt needs one frozen target feature.")
    if steps < 1:
        raise ValueError("Text adapter training requires at least one optimizer step.")
    device = encoder.device
    adapters = inject_lora(encoder.model, [r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$"], rank, alpha, device=device)
    projection = torch.nn.Parameter((key.R.float() * key.scale.float()).to(device))
    donor_mean, target_mean = key.donor_mean.float().to(device), key.target_mean.float().to(device)
    optimizer = adapter_optimizer(adapters, projection, learning_rate)
    completed = 0
    for step in range(1, steps + 1):
        if should_stop():
            break
        index = random.randrange(len(prompts))
        ids, _ = encoder.tokenize(prompts[index], max_tokens)
        optimizer.zero_grad(set_to_none=True)
        states = encoder.batch_states_grad([ids], layers)
        features = torch.cat([layer[0].float() for layer in states], dim=-1).mean(dim=0)
        prediction = (features - donor_mean) @ projection + target_mean
        target = targets[index].to(device).float().reshape(-1)
        if prediction.shape != target.shape:
            raise RuntimeError(f"Projected feature shape {prediction.shape} differs from target {target.shape}.")
        loss = torch.nn.functional.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Text adapter loss became non-finite.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*adapters, projection], 1.)
        optimizer.step()
        completed += 1
        on_step(step, float(loss.detach()))
    if not completed:
        raise RuntimeError("Text adapter training stopped before its first update; no bundle exported.")
    pairs = {name: (module.lora_down.detach().cpu(), module.lora_up.detach().cpu())
             for name, module in encoder.model.named_modules() if isinstance(module, LoRALinear)}
    key.R = projection.detach().cpu().to(key.R.dtype).contiguous()
    key.scale = torch.ones_like(key.scale)
    key.metadata.update(scale="1.0", text_adapter_steps=str(completed), feature_pooling="sentence_mean")
    return pairs
