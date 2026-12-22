"""Single-process native PyTorch data parallelism with explicit gradient reduction.

Each device owns a full model replica. Frozen weights remain unchanged; trainable
gradients are summed onto the primary device before one optimizer update, then
the updated trainable weights are broadcast to every replica.
"""

from concurrent.futures import ThreadPoolExecutor
import random

import torch

from latentflow.engine.noise_schedule import sample_sigma_grid, sample_timesteps
from latentflow.models.common.adapters import AdapterSpec
from latentflow.training.control_flow import apply_noise_offset
from latentflow.training.loss_weighting import min_snr_weight


class NativeDataParallel:
    def __init__(self, primary, count, config, assistant_source="", assistant_weight=1.0):
        if count < 2 or count > torch.cuda.device_count():
            raise RuntimeError(f"Requested {count} GPUs; detected {torch.cuda.device_count()} CUDA devices.")
        self.backends = [primary]
        self.pool = ThreadPoolExecutor(max_workers=count, thread_name_prefix="latentflow-gpu")
        try:
            for index in range(1, count):
                replica = type(primary)(primary.params, torch.device(f"cuda:{index}"))
                replica.encoder_params = primary.encoder_params
                replica.patch_plan = primary.patch_plan
                replica.merged_middle = primary.merged_middle
                self.backends.append(replica)
                with torch.cuda.device(index):
                    replica.load_transformer(config.gradient_checkpointing)
                    if config.gradient_checkpointing:
                        from latentflow.training.memory.checkpointing import configure_gradient_checkpointing, training_load

                        configure_gradient_checkpointing(
                            replica.transformer,
                            config.gradient_checkpointing,
                            getattr(config, "grad_checkpoint_mode", "full"),
                            replica.device,
                            1,
                            training_load(config.resolution, config.video_frames if replica.supports_video else 1, config.batch_size),
                        )
                    if assistant_source and assistant_source.lower() != "none":
                        replica.load_assistant(assistant_source, assistant_weight)
                    rank = int(config.lora.get("rank", 16))
                    block_filter = str(config.lora.get("target_blocks", "") or "").strip()
                    lora_args = (
                        rank,
                        float(config.lora.get("alpha", rank)),
                        str(config.lora.get("target_modules", "")),
                        AdapterSpec.from_params(config.lora),
                    )
                    if block_filter:
                        replica.add_lora(*lora_args, block_filter=block_filter)
                    else:
                        replica.add_lora(*lora_args)
                    replica.transformer.train()
            self.parameters = [[p for p in backend.transformer.parameters() if p.requires_grad] for backend in self.backends]
            if any(len(group) != len(self.parameters[0]) for group in self.parameters):
                raise RuntimeError("GPU replicas have different trainable parameter counts.")
            self.broadcast()
        except BaseException:
            self.close()
            raise

    @torch.no_grad()
    def broadcast(self):
        for group in self.parameters[1:]:
            for source, target in zip(self.parameters[0], group):
                target.copy_(source.to(target.device))

    def backward(self, selections, samples, config, loss_fn, step, *, trace=None,
                 primary_loss_gate=None, step_state=None, noise_offset: float = 0.0):
        count = len(self.backends)

        def worker(index):
            backend = self.backends[index]
            with torch.cuda.device(backend.device):
                backend.transformer.zero_grad(set_to_none=True)
                total = 0.0
                last_x0 = None
                for position, (sample_index, level) in enumerate(selections[index]):
                    latent, conditioning, references = samples[sample_index]
                    clean = latent.to(backend.device)
                    sigma = torch.tensor([level], device=backend.device, dtype=torch.float32)
                    noise = apply_noise_offset(torch.randn_like(clean), noise_offset)
                    spread = sigma.view(-1, *([1] * (clean.ndim - 1)))
                    noisy = (1 - spread) * clean + spread * noise
                    args = (noisy.to(backend.dtype), sigma, conditioning)
                    kwargs = {"references": references} if references else {}
                    if trace is not None and index == 0 and position == 0:
                        prediction = trace.predict(backend, *args, **kwargs)
                    else:
                        prediction = backend.predict(*args, **kwargs)
                    if primary_loss_gate is not None and step_state is not None:
                        base_loss = primary_loss_gate(
                            step_state, pred=prediction.float(), target=(noise - clean).float(),
                            noise=noise.float(), latent=clean.float(), weight=1.0, step=step,
                        )
                    else:
                        base_loss = loss_fn(pred=prediction.float(), target=(noise - clean).float(),
                                            noise=noise.float(), latent=clean.float(), weight=1.0, step=step)
                    loss = base_loss * min_snr_weight(level, config.snr_gamma)
                    extra = backend.extra_loss()
                    if extra is not None:
                        loss = loss + extra
                    loss = loss / (count * config.grad_accum * config.batch_size)
                    loss.backward()
                    total += float(loss.detach())
                    if index == 0 and config.preview_x0:
                        last_x0 = (noisy - spread * prediction.detach().float()).cpu()
                return total, last_x0

        futures = [self.pool.submit(worker, index) for index in range(count)]
        # Always join all workers, including after an error, before any model can be released.
        outcomes, error = [], None
        for future in futures:
            try:
                outcomes.append(future.result())
            except BaseException as exc:
                error = error or exc
        if error is not None:
            raise error
        with torch.no_grad():
            for group in self.parameters[1:]:
                for destination, source in zip(self.parameters[0], group):
                    if source.grad is not None:
                        gradient = source.grad.to(destination.device)
                        if destination.grad is None:
                            destination.grad = gradient.clone()
                        else:
                            destination.grad.add_(gradient)
        return sum(outcome[0] for outcome in outcomes), outcomes[0][1]

    def selections(self, eligible, config, order, *, progress: float = 0.0, active_noise: dict | None = None):
        noise_cfg = active_noise if active_noise is not None else config.noise
        groups = []
        for backend in self.backends:
            chosen = []
            for _ in range(config.grad_accum * config.batch_size):
                if not order:
                    order.extend(random.sample(eligible, len(eligible)))
                level = (
                    sample_sigma_grid(backend.sigma_grid, noise_cfg, progress=progress)
                    if backend.sigma_grid
                    else 1.0 - float(sample_timesteps(noise_cfg, 1, progress=progress)[0])
                )
                chosen.append((order.pop(), level))
            groups.append(chosen)
        return groups

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.backends = []
        self.parameters = []
