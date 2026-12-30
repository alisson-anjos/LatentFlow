"""A DMD2 training run. One step of the Trainer Engine is one update of the generator."""

from __future__ import annotations

import asyncio
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from latentflow.engine.download_progress import LivePhaseReporter
from latentflow.engine.lr_schedule import compute_scheduled_lr
from latentflow.engine.optimizers import build_optimizer
from latentflow.execution.core import in_thread
from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.download_watch import listen
from latentflow.models.common.lora import matches_block_filter
from latentflow.training.config import unsupported_nodes, unwired_nodes
from latentflow.training.dmd2.inputs import Prompt, prompt_source, read_embeddings, read_prompts, save_embedding
from latentflow.training.dmd2.objective import AVERAGE, FAKE, GENERATOR, Dmd2Objective, Round
from latentflow.training.dmd2.roles import AdapterRoles
from latentflow.training.dmd2.settings import Dmd2Settings, clips_of, dmd2_node, draw_clip
from latentflow.training.resume import load_control_flow_state
from latentflow.training.stages import StageReporter
from latentflow.training.telemetry import SampleInfo
from latentflow.training.trainer import TrainingRun

#: what cannot do anything in a training without media: refused instead of ignored
NOT_USED = {"dataset_loader", "noise_scheduler", "custom_loss", "sample_generator", "vae_encoder", "vae_decoder", "perceptual_loss",
            "facial_pose_loss", "loss_mixer", "masked_loss", "loss_gate", "training_guard", "validation_evaluator",
            "prior_preservation", "base_distillation", "patch_plan", "merged_middle", "spatial_key", "rl_objective",
            "dataset_switch", "noise_schedule_switch"}


class Dmd2Run(TrainingRun):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.node = dmd2_node(self.plan)
        self.settings = Dmd2Settings.of(self.node.params)
        self.roles: AdapterRoles | None = None
        self.had_start = False  # the training began from a finished LoRA

    # --- before the training ------------------------------------------------------------------------------------
    def _check(self) -> None:
        nodes = list(self.plan.nodes_by_id.values())
        refused = sorted({n.type for n in nodes if not n.bypassed} & NOT_USED) + unsupported_nodes(nodes)
        if refused:
            raise RuntimeError(f"DMD2 distillation learns from prompts and noise, these nodes have no effect in it: "
                               f"{', '.join(refused)}. Remove or bypass them.")
        if not self.backend.supports_few_step:
            raise RuntimeError(f"DMD2 distillation is not available for {self.backend.name} yet (MAGI-2 only).")
        if self.config.num_gpus > 1 or self.config.distributed_strategy != "single_gpu":
            raise RuntimeError("DMD2 distillation runs on one GPU: set Distributed Strategy to single_gpu.")
        if self.config.grad_accum > 1:
            raise RuntimeError("DMD2 distillation has no gradient accumulation: set it to 1 on the Trainer Engine.")
        if not self.config.lora:
            raise RuntimeError("DMD2 distillation trains a LoRA: connect a LoRA Adapter to the Generative Backbone.")

    async def _prompts_ready(self, report: LivePhaseReporter) -> list[Prompt]:
        node = prompt_source(self.plan)
        reader = read_embeddings if node.type == "text_embeddings" else read_prompts
        self.stages.enter("read_prompts")
        prompts = await in_thread(reader, node.params, self._file)
        if node.type == "prompt_set":
            await self.log(f"[DMD2] Encoding {len(prompts)} prompts.")
            self.stages.enter("encode_text")
            keep = str(node.params.get("save_embeddings_to") or "").strip()
            await in_thread(self._encode_prompts, prompts, report, self._file(keep) if keep else None)
            if keep:
                await self.log(f"[DMD2] Encoded prompts saved in {keep}. A Text Embeddings node reads them next time.")
        return prompts

    def _encode_prompts(self, prompts: list[Prompt], report: LivePhaseReporter, keep: Path | None) -> None:
        backend = self.backend
        backend.load_text_encoder()
        try:
            texts = [p.text for p in prompts]

            def tell(done: int, total: int) -> None:
                report.report("encoding", "Encoding prompts", 100.0 * done / total, f"{done} / {total}")

            together = getattr(backend, "encode_prompts", None)
            if together:
                encoded = together(texts, tell)
            else:
                encoded = []
                for i, text in enumerate(texts):
                    encoded.append(backend.encode_prompt(text))
                    tell(i + 1, len(texts))
        finally:
            backend.release_text_encoder()
        for i, (prompt, conditioning) in enumerate(zip(prompts, encoded)):
            prompt.conditioning = conditioning
            if keep:
                save_embedding(keep, i, prompt)

    def _choose_what_learns(self) -> int:
        """Freeze the part of the LoRA that the DMD2 node leaves out. It stays in the file as it was."""
        s = self.settings
        words = [w.strip() for w in s.learn_modules.split(",") if w.strip()]
        learning = 0
        for key, p in self.roles.sets[GENERATOR].items():
            p.requires_grad_(matches_block_filter(key, s.learn_blocks) and (not words or any(w in key for w in words)))
            learning += p.requires_grad
        if not learning:
            raise RuntimeError("DMD2: 'Blocks That Learn' and 'Modules That Learn' leave nothing to train.")
        return learning

    # --- training -----------------------------------------------------------------------------------------------
    async def _run(self) -> None:
        config, s = self.config, self.settings
        self._check()
        self.stages = StageReporter(asyncio.get_running_loop(), self.plan, self.session, self.broadcast)
        for kind in unwired_nodes(self.plan):
            await self.log(f"'{kind}' is not connected to anything and is ignored.", "warn")
        spec = AdapterSpec.from_params(config.lora)
        rank = int(config.lora.get("rank", 32))
        alpha = float(config.lora.get("alpha", rank))
        clips = tuple(self.backend.few_step_clip(clip) for clip in clips_of(self.plan))
        await self.log("[DMD2] Clips: " + "; ".join(f"{clip} (x{clip.weight:g})" for clip in clips))
        resume, warm = await self._starting_point(spec)
        report = LivePhaseReporter(asyncio.get_running_loop(), self.session, self.broadcast, self._emit)
        listen(lambda repo, done, total: report.report(
            "downloading", f"Downloading {repo}", 100.0 * done / total, f"{done / 1e9:.1f} / {total / 1e9:.1f} GB"))
        prompts = await self._prompts_ready(report)

        self.stages.enter("load_model")
        started = time.perf_counter()
        await in_thread(self.backend.load_transformer, True)
        self.load_ms = (time.perf_counter() - started) * 1000.0
        self.stages.enter("attach_lora")
        torch.manual_seed(s.seed)
        await in_thread(self.backend.add_lora, rank, alpha, str(config.lora.get("target_modules", "") or ""), spec,
                        str(config.lora.get("target_blocks") or ""))
        roles = self.roles = AdapterRoles(self.backend.transformer, GENERATOR)
        roles.copy(GENERATOR, FAKE)  # a LoRA that does nothing yet: the fake score starts as the teacher
        source = resume.weights if resume else (self._file(warm) if warm else None)
        if source:
            layers, _ = await in_thread(self.backend.load_lora, source)
            await self.log(f"[DMD2] Continuing from {source.name}: {layers} modules loaded.")
        roles.copy(GENERATOR, AVERAGE)
        learning = self._choose_what_learns()
        total = len(roles.sets[GENERATOR])
        if learning < total:
            await self.log(f"[DMD2] {learning} of {total} LoRA weights learn, the others stay as they are.")
        generator = roles.parameters(GENERATOR)
        start = [p.detach().clone() for p in generator] if s.keep_start > 0 else []

        choice = dict(config.optimizer)
        if str(choice.get("optimizer_type", "AdamW")) in ("AdamW", ""):
            # no momentum: what the fake score says changes at every step
            optimizer = torch.optim.AdamW(generator, lr=config.learning_rate, betas=(0.0, 0.999),
                                          weight_decay=float(choice.get("weight_decay", 1e-3) or 0.0))
            label = "AdamW without momentum"
        else:
            optimizer, label = build_optimizer(choice, generator, config.learning_rate)
        if getattr(optimizer, "fused_backward", False):
            raise RuntimeError(f"DMD2 cannot use the optimizer {label}: it updates during the backward pass. Choose AdamW.")
        self.optimizer = optimizer
        fake_optimizer = torch.optim.AdamW(roles.parameters(FAKE), lr=s.fake_lr, betas=(0.0, 0.999), weight_decay=0.0)
        rng = random.Random(s.seed)
        self.had_start = bool(source)
        first, has_fake = (resume.step if resume else 0), False
        if resume:
            has_fake = await in_thread(self._restore, resume.optimizer_state, fake_optimizer, rng)
            await self.log("[Resume] The whole training continues where it stopped (both LoRAs, optimizers and random numbers)." if has_fake
                           else "[Resume] Only the LoRA was found, without its training state: the fake score learns again first.",
                           "info" if has_fake else "warn")
        clip_at = config.optimizer.get("grad_clip")
        objective = Dmd2Objective(self.backend, roles, s, optimizer, fake_optimizer, rng, float(1.0 if clip_at is None else clip_at) or math.inf,
                                  self.stages.enter)
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        await self.log(f"[DMD2] {len(prompts)} prompts, {'/'.join(map(str, s.steps))} generation steps, {label}. One training step is "
                       f"{s.rounds} rounds of a new clip and {s.fake_updates} fake score updates, then one update of the LoRA.")
        self.stages.drain()

        def draw() -> tuple[Prompt, Any]:
            return rng.choice(prompts), draw_clip(clips, rng)

        warmup = s.warmup_rounds(bool(source), has_fake)
        for i in range(warmup):
            if self.session.stop_event.is_set():
                return
            prompt, clip = draw()
            result = await in_thread(objective.round, prompt.conditioning, clip, False)
            await self.log(f"[DMD2] warm-up {i + 1}/{warmup}: the fake score learns what the LoRA makes, loss "
                           + ", ".join(f"{k} {v:.4f}" for k, v in result.fake_loss.items()))

        for notice in self.tracker.start():
            await self.log(notice)
        completed = 0
        for step in range(first + 1, config.steps + 1):
            if self.session.stop_event.is_set():
                break
            began = time.perf_counter()
            lr = compute_scheduled_lr(config.learning_rate, step, config.steps, config.lr_schedule or {"schedule_type": "constant"})
            for group, base in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base * lr / max(config.learning_rate, 1e-12)
            for turn in range(s.rounds):
                prompt, clip = draw()
                last = turn == s.rounds - 1
                result = await in_thread(objective.round, prompt.conditioning, clip, last)
                if self.session.stop_event.is_set() and not last:
                    break
            if not last:
                break
            if not all(map(math.isfinite, (*result.fake_loss.values(), result.generator_grad))):
                raise RuntimeError(f"DMD2: the training reached values that are not finite at step {step}. Lower the learning rates.")
            with torch.no_grad():
                for p, before in zip(generator, start):
                    p.lerp_(before, s.keep_start)
            # a new LoRA changes fast at first, the average must not hold on to its empty start
            decay = s.ema if self.had_start else min(s.ema, (1 + step) / (10 + step))
            roles.follow(AVERAGE, GENERATOR, decay)
            completed = step
            await self._report(step, result, prompt, lr, (time.perf_counter() - began) * 1000.0, len(prompts))
            await self._checkpoint_after_step(step, control_flow_state=self._state(fake_optimizer, rng))
        self.tracker.close()
        if completed:
            path = await self._checkpoint(completed, final=True, control_flow_state=self._state(fake_optimizer, rng))
            self._write_summary(completed, len(prompts), rank, path)

    def _write_summary(self, steps: int, prompts: int, rank: int, path: Path) -> None:
        import json

        (self.config.output_dir / "run_summary.json").write_text(json.dumps({
            "run_id": self.session.run_id, "model": self.backend.name, "method": "DMD2", "steps": steps, "prompts": prompts,
            "rank": rank, "generation_steps": list(self.settings.steps), "lora": path.name, "targets": self.backend.lora_targets,
        }, indent=2), encoding="utf-8")

    async def _report(self, step: int, result: Round, prompt: Prompt, lr: float, ms: float, count: int) -> None:
        loss = sum(result.fake_loss.values())
        terms: dict[str, dict] = {}
        for name, value in result.difference.items():
            terms[f"{self.node.id}:{name}"] = {"label": f"Difference to the teacher ({name})", "color": "#f472b6", "raw": value,
                                               "weight": 0.0, "weighted": 0.0}
        main = next(iter(result.difference.values()), 0.0)
        cards = {self.node.id: {"primary_label": "Difference to the teacher", "primary_value": f"{main:.4f}", "chart_key": "loss",
                                "chart_value": main, "details": {
                                    **{f"difference, {k}": round(v, 5) for k, v in result.difference.items()},
                                    **{f"fake score loss, {k}": round(v, 5) for k, v in result.fake_loss.items()},
                                    "clip": result.clip, "generation steps": result.steps}}}
        for node in self.plan.nodes_by_id.values():
            if node.type == "noise_clips":
                cards[node.id] = {"primary_label": "Clip", "primary_value": result.clip, "chart_value": 0.0}
            elif node.type in ("prompt_set", "text_embeddings"):
                cards[node.id] = {"primary_label": "Prompt", "primary_value": (prompt.text or prompt.name)[:60], "chart_value": 0.0,
                                  "details": {"prompts": count}}
        sample = SampleInfo(name=prompt.name, path="", caption=prompt.text, thumbnail="", latent_shape=result.clip,
                            text_shape=str(list(prompt.conditioning["embeds"].shape)))
        await self._report_step(step, loss, result.generator_grad, lr, ms, count, None, sample, [], terms, control_cards=cards)

    # --- files --------------------------------------------------------------------------------------------------
    async def _checkpoint(self, step: int, final: bool, tag: str = "", control_flow_state: dict[str, Any] | None = None) -> Path:
        """The LoRA file holds the average, which is steadier than the last step."""
        with self.roles.using(AVERAGE) if self.roles else nullcontext():
            return await super()._checkpoint(step, final, tag, control_flow_state)

    def _state(self, fake_optimizer: torch.optim.Optimizer, rng: random.Random) -> dict[str, Any]:
        if not self.config.save_optimizer_state:
            return {}
        return {"dmd2": {**{name: self.roles.state(name) for name in (GENERATOR, FAKE, AVERAGE)},
                         "fake_optimizer": fake_optimizer.state_dict(), "had_start": self.had_start, "random": rng.getstate(), "torch_random": torch.get_rng_state(),
                         "cuda_random": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None}}

    def _restore(self, file: Path | None, fake_optimizer: torch.optim.Optimizer, rng: random.Random) -> bool:
        from latentflow.training.resume import load_optimizer

        state = load_control_flow_state(file).get("dmd2") if file else None
        if not state:
            return False
        for name in (GENERATOR, FAKE, AVERAGE):
            self.roles.load(name, state[name])
        load_optimizer(self.optimizer, file)
        fake_optimizer.load_state_dict(state["fake_optimizer"])
        self.had_start = bool(state["had_start"])
        version, numbers, extra = state["random"]
        rng.setstate((version, tuple(numbers), extra))
        torch.set_rng_state(state["torch_random"])
        if state["cuda_random"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_random"], self.device)
        return True
