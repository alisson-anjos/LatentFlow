"""A DMD2 / F1 Phased-DMD2 (+ ODE Warm-Start + Video-Only Critic GAN + Flow-GRPO RL) training run.

One step of the Trainer Engine is one update of the generator (or active phase bank in Phased-DMD2).
"""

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
from latentflow.models.magi2 import lora_file as magi2_lora_file
from latentflow.training.config import unsupported_nodes, unwired_nodes
from latentflow.training.dmd2.critic import TeacherPair, VideoCriticHead, read_teacher_pairs
from latentflow.training.dmd2.grpo import REF_HIGH, REF_LOW, FlowGrpoPolish
from latentflow.training.dmd2.inputs import Prompt, prompt_source, read_embeddings, read_prompts, save_embedding
from latentflow.training.dmd2.objective import (
    AVERAGE,
    AVERAGE_HIGH,
    AVERAGE_LOW,
    FAKE,
    GENERATOR,
    GENERATOR_HIGH,
    GENERATOR_LOW,
    Dmd2Objective,
    Round,
)
from latentflow.training.dmd2.roles import AdapterRoles
from latentflow.training.dmd2.settings import Dmd2Settings, clips_of, dmd2_node, draw_clip
from latentflow.training.dmd2.warmstart import OdeWarmStart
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
        self._critic_head: VideoCriticHead | None = None
        self._critic_head_opt: torch.optim.Optimizer | None = None
        self._gen_optimizers: dict[str, torch.optim.Optimizer] = {}

    @property
    def _gen_banks(self) -> tuple[str, ...]:
        return (GENERATOR_HIGH, GENERATOR_LOW) if self.settings.phased else (GENERATOR,)

    @property
    def _avg_banks(self) -> tuple[str, ...]:
        return (AVERAGE_HIGH, AVERAGE_LOW) if self.settings.phased else (AVERAGE,)

    @property
    def _all_banks(self) -> tuple[str, ...]:
        return (*self._gen_banks, FAKE, *self._avg_banks)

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
        if self.settings.warmstart_steps > 0 and not self.settings.real_latents_path:
            raise RuntimeError("DMD2 ODE Warm-Start requires 'Real / Teacher Latents Path' (pair_*.safetensors folder or .tar).")
        if self.settings.video_gan_weight > 0 and not self.settings.real_latents_path:
            raise RuntimeError("DMD2 Video-Only Critic GAN requires 'Real / Teacher Latents Path' (pair_*.safetensors folder or .tar).")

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

    def _choose_what_learns(self) -> tuple[int, int]:
        """Freeze the part of the LoRA that the DMD2 node leaves out. It stays in the file as it was."""
        s = self.settings
        words = [w.strip() for w in s.learn_modules.split(",") if w.strip()]
        learning = 0
        total = 0
        for bank in self._gen_banks:
            for key, p in self.roles.sets[bank].items():
                p.requires_grad_(matches_block_filter(key, s.learn_blocks) and (not words or any(w in key for w in words)))
                learning += int(p.requires_grad)
                total += 1
        if not learning:
            raise RuntimeError("DMD2: 'Blocks That Learn' and 'Modules That Learn' leave nothing to train.")
        return learning, total

    def _make_gen_optimizer(self, params: list[torch.nn.Parameter], choice: dict[str, Any], lr: float) -> tuple[torch.optim.Optimizer, str]:
        if str(choice.get("optimizer_type", "AdamW")) in ("AdamW", ""):
            opt = torch.optim.AdamW(
                params, lr=lr, betas=(0.0, 0.999),
                weight_decay=float(choice.get("weight_decay", 1e-3) or 0.0),
            )
            return opt, "AdamW without momentum"
        opt, label = build_optimizer(choice, params, lr)
        if getattr(opt, "fused_backward", False):
            raise RuntimeError(f"DMD2 cannot use the optimizer {label}: it updates during the backward pass. Choose AdamW.")
        return opt, label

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

        real_pairs: list[TeacherPair] = []
        if s.real_latents_path:
            real_pairs = await in_thread(read_teacher_pairs, self._file(s.real_latents_path))
            await self.log(f"[DMD2] Loaded {len(real_pairs)} real/teacher latent pairs from {s.real_latents_path}.")

        self.stages.enter("load_model")
        started = time.perf_counter()
        await in_thread(self.backend.load_transformer, True)
        self.load_ms = (time.perf_counter() - started) * 1000.0
        self.stages.enter("attach_lora")
        torch.manual_seed(s.seed)
        await in_thread(self.backend.add_lora, rank, alpha, str(config.lora.get("target_modules", "") or ""), spec,
                        str(config.lora.get("target_blocks") or ""))

        first_bank = self._gen_banks[0]
        roles = self.roles = AdapterRoles(self.backend.transformer, first_bank)
        roles.copy(first_bank, FAKE)  # critic starts identical to frozen teacher
        for extra_bank in self._gen_banks[1:]:
            roles.copy(first_bank, extra_bank)

        source = resume.weights if resume else (self._file(warm) if warm else None)
        if source:
            if s.phased:
                banks_map = {GENERATOR_HIGH: GENERATOR_HIGH, GENERATOR_LOW: GENERATOR_LOW}
                layers, _ = await in_thread(magi2_lora_file.load_phased, self.backend.transformer, roles, banks_map, source)
            else:
                layers, _ = await in_thread(self.backend.load_lora, source)
            await self.log(f"[DMD2] Continuing from {source.name}: {layers} modules loaded.")

        for g_bank, a_bank in zip(self._gen_banks, self._avg_banks):
            roles.copy(g_bank, a_bank)

        learning, total = self._choose_what_learns()
        if learning < total:
            await self.log(f"[DMD2] {learning} of {total} LoRA weights learn, the others stay as they are.")

        choice = dict(config.optimizer)
        self._gen_optimizers = {}
        label = "AdamW without momentum"
        for bank in self._gen_banks:
            opt, label = self._make_gen_optimizer(roles.parameters(bank), choice, config.learning_rate)
            self._gen_optimizers[bank] = opt
        self.optimizer = self._gen_optimizers[first_bank]
        fake_optimizer = torch.optim.AdamW(roles.parameters(FAKE), lr=s.fake_lr, betas=(0.0, 0.999), weight_decay=0.0)

        if s.video_gan_weight > 0 and hasattr(self.backend, "few_step_video_feature_dim"):
            feat_dim = int(self.backend.few_step_video_feature_dim())
            self._critic_head = VideoCriticHead(feat_dim).to(self.device)
            self._critic_head_opt = torch.optim.AdamW(self._critic_head.parameters(), lr=s.critic_gan_lr, betas=(0.0, 0.999))
            await self.log(f"[DMD2] Video-Only Critic GAN enabled (feat_dim={feat_dim}, weight={s.video_gan_weight:g}, adv_audio=0.0).")

        rng = random.Random(s.seed)
        self.had_start = bool(source)
        first, has_fake = (resume.step if resume else 0), False
        if resume:
            has_fake = await in_thread(self._restore, resume.optimizer_state, fake_optimizer, rng)
            await self.log("[Resume] The whole training continues where it stopped (all LoRAs, optimizers and random numbers)." if has_fake
                           else "[Resume] Only the LoRA was found, without its training state: the fake score learns again first.",
                           "info" if has_fake else "warn")

        # --- Stage 1: ODE / Reflow Warm-Start (only on fresh runs before DMD2 step 1) ---
        clip_at = config.optimizer.get("grad_clip")
        grad_clip = float(1.0 if clip_at is None else clip_at) or math.inf
        if s.warmstart_steps > 0 and first == 0 and not self.had_start and real_pairs:
            await self.log(f"[Stage 1 · Warm-Start] Running {s.warmstart_steps} ODE/Reflow steps on {len(real_pairs)} teacher trajectories "
                           f"({'2-phase high/low' if s.phased else 'single-bank'}, split_t={s.phase_split_t:g})...")
            ws_opts = {
                bank: torch.optim.AdamW(roles.parameters(bank), lr=s.warmstart_lr, betas=(0.9, 0.999), weight_decay=1e-3)
                for bank in self._gen_banks
            }
            ws = OdeWarmStart(self.backend, roles, s, self._gen_banks, ws_opts, rng, grad_clip=grad_clip, stage=self.stages.enter)
            for wi in range(s.warmstart_steps):
                if self.session.stop_event.is_set():
                    break
                ws_t0 = time.perf_counter()
                pair = rng.choice(real_pairs)
                res_ws = await in_thread(ws.step, wi, s.warmstart_steps, pair)
                ws_dt = time.perf_counter() - ws_t0
                await self.log(
                    f"[Stage 1 · Warm-Start] step {wi + 1}/{s.warmstart_steps} ({res_ws.bank}, {res_ws.task_type}, "
                    f"t={res_ws.t:.3f}, knots={res_ws.used_knots}, {ws_dt:.1f}s): loss_v={res_ws.loss_video:.4f}, "
                    f"loss_a={res_ws.loss_audio:.4f}, gnorm={res_ws.gnorm:.3f}"
                )
                report.report(
                    "warmstart",
                    f"Stage 1 · Warm-Start ({res_ws.bank})",
                    100.0 * (wi + 1) / max(s.warmstart_steps, 1),
                    f"step {wi + 1}/{s.warmstart_steps} · loss_v={res_ws.loss_video:.4f} loss_a={res_ws.loss_audio:.4f} · {ws_dt:.1f}s/step",
                )
            for g_bank, a_bank in zip(self._gen_banks, self._avg_banks):
                roles.copy(g_bank, a_bank)
            self.had_start = True  # treat warm-started LoRA as initialized for DMD2 critic warmup
            self.stages.enter("checkpoint")
            await self._checkpoint(0, final=False, tag="warmstart", control_flow_state=self._state(fake_optimizer, rng))

        starts = {
            bank: [p.detach().clone() for p in roles.parameters(bank)] if s.keep_start > 0 else []
            for bank in self._gen_banks
        }
        base_lrs = {bank: [g["lr"] for g in opt.param_groups] for bank, opt in self._gen_optimizers.items()}

        objective = Dmd2Objective(
            self.backend,
            roles,
            s,
            self._gen_optimizers,
            fake_optimizer,
            rng,
            grad_clip,
            self.stages.enter,
            critic_head=self._critic_head,
            critic_head_optimizer=self._critic_head_opt,
            real_pairs=real_pairs,
        )
        mode_tag = f"Phased-DMD2 (split_t={s.phase_split_t:g})" if s.phased else "DMD2"
        await self.log(
            f"[{mode_tag}] {len(prompts)} prompts, {'/'.join(map(str, s.steps))} generation steps, {label}. "
            f"One training step is {s.rounds} rounds of a new clip and {s.fake_updates} critic updates, then one student update."
            + (f" AudioAnchor={s.audio_anchor_weight:g}." if s.audio_anchor_weight > 0 else "")
            + (f" VideoGAN={s.video_gan_weight:g}." if s.video_gan_weight > 0 else "")
        )
        self.stages.drain()

        def draw() -> tuple[Prompt, Any]:
            return rng.choice(prompts), draw_clip(clips, rng)

        # --- Stage 2: Critic warm-up + Phased/Classic DMD2 ---
        warmup = s.warmup_rounds(self.had_start, has_fake)
        for i in range(warmup):
            if self.session.stop_event.is_set():
                return
            prompt, clip = draw()
            result = await in_thread(objective.round, prompt.conditioning, clip, False)
            await self.log(f"[DMD2] warm-up {i + 1}/{warmup}: the fake score learns what the LoRA makes, loss "
                           + ", ".join(f"{k} {v:.4f}" for k, v in result.fake_loss.items()))

        for notice in self.tracker.start():
            await self.log(notice)
        completed = first
        for step in range(first + 1, config.steps + 1):
            if self.session.stop_event.is_set():
                break
            began = time.perf_counter()
            lr = compute_scheduled_lr(config.learning_rate, step, config.steps, config.lr_schedule or {"schedule_type": "constant"})
            for bank, opt in self._gen_optimizers.items():
                for group, base in zip(opt.param_groups, base_lrs[bank]):
                    group["lr"] = base * lr / max(config.learning_rate, 1e-12)
            last = False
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
            active_bank = result.active_bank
            if s.keep_start > 0:
                with torch.no_grad():
                    for p, before in zip(roles.parameters(active_bank), starts[active_bank]):
                        p.lerp_(before, s.keep_start)
            # a new LoRA changes fast at first, the average must not hold on to its empty start
            decay = s.ema if self.had_start else min(s.ema, (1 + step) / (10 + step))
            avg_target = (AVERAGE_HIGH if active_bank == GENERATOR_HIGH else AVERAGE_LOW) if s.phased else AVERAGE
            roles.follow(avg_target, active_bank, decay)
            completed = step
            await self._report(step, result, prompt, lr, (time.perf_counter() - began) * 1000.0, len(prompts))
            await self._checkpoint_after_step(step, control_flow_state=self._state(fake_optimizer, rng))

        # --- Stage 3: Optional Flow-GRPO RL polish ---
        if s.grpo_steps > 0 and not self.session.stop_event.is_set():
            await self.log(
                f"[Stage 3 · Flow-GRPO] Starting {s.grpo_steps} RL polish steps (G={s.grpo_group_size}, "
                f"kl={s.grpo_kl_weight:g}, min_sde_next_t={s.grpo_min_sde_next_t:g})..."
            )
            # Start Stage 3 from the stable Stage 2 EMA weights and snapshot frozen reference banks
            ref_banks = (REF_HIGH, REF_LOW) if s.phased else (REF_HIGH,)
            for g_bank, a_bank, r_bank in zip(self._gen_banks, self._avg_banks, ref_banks):
                roles.load(g_bank, roles.state(a_bank))
                roles.copy(g_bank, r_bank)
                for p in roles.sets[r_bank].values():
                    p.requires_grad_(False)
            grpo_opts = {
                bank: torch.optim.AdamW(roles.parameters(bank), lr=s.grpo_lr, betas=(0.9, 0.999), weight_decay=0.0)
                for bank in self._gen_banks
            }
            grpo = FlowGrpoPolish(self.backend, roles, s, self._gen_banks, ref_banks, grpo_opts, rng, grad_clip=grad_clip)
            for gi in range(s.grpo_steps):
                if self.session.stop_event.is_set():
                    break
                prompt, clip = draw()
                g_res = await in_thread(grpo.step, gi, prompt.conditioning, clip)
                avg_target = (AVERAGE_HIGH if g_res.bank == GENERATOR_HIGH else AVERAGE_LOW) if s.phased else AVERAGE
                roles.follow(avg_target, g_res.bank, 0.9)
                await self.log(
                    f"[Stage 3 · Flow-GRPO] step {gi + 1}/{s.grpo_steps} ({g_res.bank}): "
                    f"R={g_res.reward_mean:.4f}±{g_res.reward_std:.4f}, kl_v={g_res.kl_v:.5f}, "
                    f"a_rmse={g_res.audio_anchor_rmse:.4f}, ratio={g_res.ratio_mean:.3f}, gnorm={g_res.gnorm:.4f}"
                )

        self.tracker.close()
        if completed or s.warmstart_steps > 0 or s.grpo_steps > 0:
            path = await self._checkpoint(completed, final=True, control_flow_state=self._state(fake_optimizer, rng))
            self._write_summary(completed, len(prompts), rank, path)

    def _write_summary(self, steps: int, prompts: int, rank: int, path: Path) -> None:
        import json

        (self.config.output_dir / "run_summary.json").write_text(json.dumps({
            "run_id": self.session.run_id,
            "model": self.backend.name,
            "method": "Phased-DMD2" if self.settings.phased else "DMD2",
            "phased": self.settings.phased,
            "phase_split_t": self.settings.phase_split_t,
            "warmstart_steps": self.settings.warmstart_steps,
            "grpo_steps": self.settings.grpo_steps,
            "audio_anchor_weight": self.settings.audio_anchor_weight,
            "video_gan_weight": self.settings.video_gan_weight,
            "steps": steps,
            "prompts": prompts,
            "rank": rank,
            "generation_steps": list(self.settings.steps),
            "lora": path.name,
            "targets": self.backend.lora_targets,
        }, indent=2), encoding="utf-8")

    async def _report(self, step: int, result: Round, prompt: Prompt, lr: float, ms: float, count: int) -> None:
        loss = sum(result.fake_loss.values())
        terms: dict[str, dict] = {}
        for name, value in result.difference.items():
            terms[f"{self.node.id}:{name}"] = {"label": f"Difference to the teacher ({name})", "color": "#f472b6", "raw": value,
                                               "weight": 0.0, "weighted": 0.0}
        main = next(iter(result.difference.values()), 0.0)
        details: dict[str, Any] = {
            **{f"difference, {k}": round(v, 5) for k, v in result.difference.items()},
            **{f"fake score loss, {k}": round(v, 5) for k, v in result.fake_loss.items()},
            "clip": result.clip,
            "generation steps": result.steps,
        }
        if self.settings.phased:
            details["bank"] = result.active_bank
        if self.settings.audio_anchor_weight > 0:
            details["audio_anchor_mse"] = round(result.audio_anchor_mse, 5)
        if self.settings.video_gan_weight > 0:
            details["logit_real"] = round(result.logit_real, 3)
            details["logit_fake"] = round(result.logit_fake, 3)
            details["adv_vjp_v"] = round(result.adv_vjp_norm_v, 4)
        cards = {self.node.id: {"primary_label": "Difference to the teacher", "primary_value": f"{main:.4f}", "chart_key": "loss",
                                "chart_value": main, "details": details}}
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
        """The LoRA file holds the EMA average(s), which are steadier than the last step."""
        if not self.settings.phased or self.roles is None:
            with self.roles.using(AVERAGE) if self.roles else nullcontext():
                return await super()._checkpoint(step, final, tag, control_flow_state)

        # Save unified 2-bank phased LoRA (student_high + student_low) + standalone *_high / *_low files
        out_dir = self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        name = self.config.output_name
        if final:
            path = out_dir / f"{name}.safetensors"
        elif tag:
            path = out_dir / f"{name}_{tag}.safetensors"
        else:
            path = out_dir / f"{name}_step{step:06d}.safetensors"
        rank, alpha = self.backend.adapter_size
        meta = {
            "base_model": "MAGI-2",
            "trainer": "LatentFlow",
            "method": "phased_dmd2",
            "ss_steps": str(step),
            **getattr(self.backend.transformer, "_latentflow_metadata", {}),
        }
        banks = {GENERATOR_HIGH: AVERAGE_HIGH, GENERATOR_LOW: AVERAGE_LOW}
        await in_thread(
            magi2_lora_file.save_phased,
            self.backend.transformer,
            self.roles,
            banks,
            path,
            rank,
            alpha,
            self.settings.phase_split_t,
            meta,
        )
        if control_flow_state and self.config.save_optimizer_state:
            state_path = out_dir / "latest_optimizer_state.pt"
            await in_thread(
                torch.save,
                {
                    "step": step,
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "control_flow_state": control_flow_state,
                },
                state_path,
            )
        return path

    def _state(self, fake_optimizer: torch.optim.Optimizer, rng: random.Random) -> dict[str, Any]:
        if not self.config.save_optimizer_state:
            return {}
        payload: dict[str, Any] = {
            **{name: self.roles.state(name) for name in self._all_banks},
            "fake_optimizer": fake_optimizer.state_dict(),
            "gen_optimizers": {bank: opt.state_dict() for bank, opt in self._gen_optimizers.items()},
            "had_start": self.had_start,
            "random": rng.getstate(),
            "torch_random": torch.get_rng_state(),
            "cuda_random": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }
        if self._critic_head is not None:
            payload["critic_head"] = {k: v.detach().cpu() for k, v in self._critic_head.state_dict().items()}
        if self._critic_head_opt is not None:
            payload["critic_head_opt"] = self._critic_head_opt.state_dict()
        return {"dmd2": payload}

    def _restore(self, file: Path | None, fake_optimizer: torch.optim.Optimizer, rng: random.Random) -> bool:
        from latentflow.training.resume import load_optimizer

        state = load_control_flow_state(file).get("dmd2") if file else None
        if not state:
            return False
        for name in self._all_banks:
            if name in state:
                self.roles.load(name, state[name])
        if "gen_optimizers" in state:
            for bank, opt in self._gen_optimizers.items():
                if bank in state["gen_optimizers"]:
                    opt.load_state_dict(state["gen_optimizers"][bank])
        else:
            load_optimizer(self.optimizer, file)
        fake_optimizer.load_state_dict(state["fake_optimizer"])
        if self._critic_head is not None and "critic_head" in state:
            self._critic_head.load_state_dict(state["critic_head"])
        if self._critic_head_opt is not None and "critic_head_opt" in state:
            self._critic_head_opt.load_state_dict(state["critic_head_opt"])
        self.had_start = bool(state["had_start"])
        version, numbers, extra = state["random"]
        rng.setstate((version, tuple(numbers), extra))
        torch.set_rng_state(state["torch_random"])
        if state["cuda_random"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_random"], self.device)
        return True
