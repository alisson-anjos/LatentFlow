"""Model-agnostic flow-matching LoRA training loop."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import quote

import numpy as np
import torch
from PIL import Image

from latentflow.core.database import db_sample_exclusions
from latentflow.core.database import db_insert_metric, db_update_run_progress
from latentflow.core.loss_parser import compile_loss_expression
from latentflow.core.types import CompiledPlan
from latentflow.engine.alerts import AlertEngine
from latentflow.engine.checkpoint_sync import CheckpointSyncEngine
from latentflow.engine.data_pipeline import Item, fit_short_edge
from latentflow.engine.download_progress import LivePhaseReporter
from latentflow.engine.gpu import detect_hardware
from latentflow.engine.lr_schedule import compute_scheduled_lr
from latentflow.engine.trackers import ExperimentTracker
from latentflow.engine.noise_schedule import degraded_start, sample_sigma_grid, sample_timesteps
from latentflow.engine.dataset_stream import IMAGE_EXTS
from latentflow.engine.video import load_clip
from latentflow.engine.optimizers import build_optimizer
from latentflow.execution import ExecutionContext
from latentflow.execution.core import image_data_url, in_thread
from latentflow.execution.item_pictures import item_pictures
from latentflow.execution.live import LiveGraph
from latentflow.training.aux_losses import StepView, build_aux_stack
from latentflow.training.backends.base import TrainingBackend
from latentflow.training.config import TrainConfig, merged_middle_params, patch_plan_params, read_config, unsupported_nodes, unwired_nodes
from latentflow.training.data import collect_items
from latentflow.training.validation import base_prediction, connected, evaluate
from latentflow.training.memory.encoder import encoder_plan
from latentflow.training.memory.limit import vram_limit
from latentflow.training.diagnostics import BlockGradients
from latentflow.training.model_atlas import inspect_model
from latentflow.training.atlas_cost import AtlasCost
from latentflow.training.atlas_trace import ForwardTrace
from latentflow.training.stages import StageReporter
from latentflow.models.common.download_watch import listen
from latentflow.models.common.adapters import AdapterSpec
from latentflow.models.common.text_encoder_source import training_text_encoder_params
from latentflow.models.common.vae_source import training_vae_params
from latentflow.training.encode_cache import item_identity
from latentflow.training.encoding import Encoders, build_cache
from latentflow.training.node_history import NodeHistory
from latentflow.training.loss_weighting import clip_gradients, min_snr_weight, steps_for_epochs
from latentflow.training.masked_loss import MaskedLoss
from latentflow.training.run_chain import REFERENCE_PREFIX, resolve_path_reference
from latentflow.training.resume import find_latest_tab_checkpoint, find_resume_point, load_control_flow_state, load_optimizer, validate_resume_adapter
from latentflow.training.rl import build_rl_stage
from latentflow.training.conditions import TrainingState
from latentflow.training.control_flow import DatasetRouter, NoiseScheduleRouter, PrimaryLossGate, TrainingGuard, apply_noise_offset
from latentflow.training.lazy_samples import LazySamples
from latentflow.training.step_samples import step_samples
from latentflow.training.node_outputs import NodeOutputs, moment
from latentflow.training.telemetry import SampleInfo, gpu_state, node_cards

WORKSPACE = Path(__file__).resolve().parents[3] / "workspace"
#: the two passes over the targets before encoding (references are read later, with their target)
MEASURING = {"sizes": "Measuring the dataset: picture sizes", "frames": "Measuring the dataset: frame counts"}


class TrainingRun:
    def __init__(self, backend_cls: type[TrainingBackend], session: Any, plan: CompiledPlan, dit_params: dict[str, Any],
                 steps: int, lr: float, loss_formula: str,
                 emit_log: Callable[[Any, str, str], Awaitable[None]],
                 broadcast: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self.session, self.plan, self.broadcast, self._emit = session, plan, broadcast, emit_log
        self.config: TrainConfig = read_config(plan, steps, lr, loss_formula, WORKSPACE, session.run_id)
        if not torch.cuda.is_available() and os.environ.get("LATENTFLOW_ALLOW_CPU_WITH_GPU", "").lower() not in ("1", "true", "yes"):
            hw = detect_hardware()
            if hw.get("cuda_mismatch"):
                gpu_names = ", ".join(g.get("name", "NVIDIA GPU") for g in hw.get("gpus", [])) or "NVIDIA GPU"
                err_text = str(hw.get("cuda_error") or "")
                host_note = (
                    " (Host NVIDIA Fabric Manager is down on this SXM/NVSwitch node; redeploy on a healthy machine.)"
                    if ("802" in err_text or "system not yet initialized" in err_text.lower())
                    else ""
                )
                raise RuntimeError(
                    f"CUDA mismatch detected: found {gpu_names} (driver CUDA {hw.get('driver_cuda')}), "
                    f"but PyTorch {hw.get('torch_version')} (CUDA {hw.get('torch_cuda')}) cannot initialize CUDA "
                    f"({err_text}). Refusing silent CPU fallback.{host_note} "
                    f"Run '/app/scripts/ensure_gpu_runtime.py' to install a matching PyTorch wheel "
                    f"(or set LATENTFLOW_ALLOW_CPU_WITH_GPU=1 to override)."
                )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        params = training_text_encoder_params(plan, training_vae_params(plan, dit_params, WORKSPACE), WORKSPACE)
        self.backend = backend_cls(params, self.device)
        if self.config.distributed_strategy == "pytorch_block_parallel":
            if not getattr(self.backend, "supports_block_parallel", False):
                raise RuntimeError(f"Block parallel training is not supported by {self.backend.name}.")
            if not 2 <= self.config.num_gpus <= torch.cuda.device_count():
                raise RuntimeError("Block parallel training requires the requested number of visible CUDA GPUs.")
            self.backend.block_devices = tuple(torch.device(f"cuda:{index}") for index in range(self.config.num_gpus))
        self.backend.encoder_params = dict(next((n.params for n in plan.nodes_by_id.values() if n.type == "text_encoder"), {}))
        self.backend.patch_plan = patch_plan_params(plan)
        if self.backend.patch_plan and not self.backend.supports_patch_plan:
            raise RuntimeError(f"Patch Plan is not available for {self.backend.name} yet (MiniMax-H3 Video only).")
        self.backend.merged_middle = merged_middle_params(plan)
        if self.backend.merged_middle and not self.backend.supports_merged_middle:
            raise RuntimeError(f"Merged Middle is not available for {self.backend.name} yet (MiniMax-H3 Video only).")
        if self.backend.merged_middle:
            self.backend.size_multiple = max(64, self.backend.size_multiple)  # one merged token covers 64 px
        self.alerts = AlertEngine(plan, session, emit_log, broadcast)
        self.live = LiveGraph(session, broadcast)  # the data nodes run before the training loop
        self.sync = CheckpointSyncEngine(plan, session, emit_log)
        self.history = NodeHistory(plan, session.run_id, self.config.output_dir)
        self.stages: StageReporter | None = None  # created inside the event loop
        self.infos: list[SampleInfo] = []
        self.node_outputs: NodeOutputs | None = None
        self.items: list[Item] = []
        self.sample_references: list = []
        self.load_ms = 0.0
        self.masked = MaskedLoss.from_plan(plan)
        self.mask_weights: list[torch.Tensor | None] = []  # per sample, with Masked Loss
        self.lazy_samples: LazySamples | None = None  # Dataset Encoding 'first use', until every item is encoded
        self.optimizer: Any = None
        self.parallel: Any = None
        metrics_params = next((n.params for n in plan.nodes_by_id.values() if n.type == "metrics_monitor"), {})
        self.tracker = ExperimentTracker(metrics_params, plan.workflow_name, plan.summary)

    async def log(self, message: str, level: str = "info") -> None:
        await self._emit(self.session, level, message)

    def _context(self, plan: CompiledPlan) -> ExecutionContext:
        async def log(level: str, message: str) -> None:
            await self.log(message, level)

        return ExecutionContext(plan=plan, workspace=WORKSPACE, log=log, should_stop=self.session.stop_event.is_set,
                                on_progress=self.live.progress, on_event=self.live.event)

    def _file(self, raw: str) -> Path:
        return self._context(self.plan).resolve_path(raw)

    # --- preparation -----------------------------------------------------------------
    def _prompts(self) -> list[str]:
        from latentflow.core.sampling import sampling_requests

        return [prompt for prompt, _ in sampling_requests(self.config.sampler)[:4]]

    def _caption(self, item: Item) -> str:
        trigger, caption = self.config.trigger_word, item.caption
        if trigger and trigger not in caption:
            return f"{trigger}, {caption}" if caption else trigger
        return caption

    def _prompt(self, text: str, pictures: list) -> dict:
        def encode() -> dict:
            self.encoders.text()
            if self.backend.prompt_sees_references:
                return self.backend.encode_prompt(text, pictures)
            return self.backend.encode_prompt(text)

        if self.cache is None:
            return encode()
        seen = [p.tobytes() for p in pictures] if self.backend.prompt_sees_references else []
        return self.cache.fetch(self.cache.key("prompt", text, [hashlib.sha256(b).hexdigest() for b in seen]), encode)

    def _cached(self, parts: tuple, make):
        return make() if self.cache is None else self.cache.fetch(self.cache.key(*parts), make)

    def _picture(self, image) -> torch.Tensor:
        def encode() -> torch.Tensor:
            self.encoders.vae()
            return self.backend.encode_image(image)

        return self._cached(("picture", image.mode, image.size, hashlib.sha256(image.tobytes()).hexdigest()), encode)

    def _encode(self, items: list[Item], prompts: list[str], report: LivePhaseReporter, decodes: bool,
                lazy: bool = False):
        """The training samples and the sampler's prompts. ``lazy``: items are encoded when a step first draws them."""
        self.encoders = Encoders(self.backend, self.stages)
        if self.cache is None and not lazy:
            report.report("caching", "Loading VAE and text encoder", 5.0, force=True, log_line=True)
            self.encoders.vae()
            self.encoders.text()
        self._prompts_seen = {}
        self.backend.expect_captions([self._caption(item) for item in items])
        first_guides: list = []
        label = "Encoding clips, sound and captions" if self.backend.owns_samples else "Encoding latents and captions"
        if lazy:
            self.infos = [self._unencoded_info(item) for item in items]
            self.mask_weights = [None] * len(items)
            if items and not self.backend.owns_samples:
                first_guides = self._guides(items[0])
            samples: Any = LazySamples(len(items), lambda index: self._encode_lazily(index, items[index]),
                                       on_complete=lambda: self._release_encoders(decodes))
        else:
            samples = []
            for index, item in enumerate(items, start=1):
                if self.session.stop_event.is_set():
                    break
                sample, info, weight, guides = self._encode_item(item)
                first_guides = first_guides or guides
                samples.append(sample)
                self.infos.append(info)
                if self.masked is not None:
                    self.mask_weights.append(weight)
                report.report("caching", label, 100.0 * index / len(items), f"{index}/{len(items)}")
        from latentflow.core.sampling import sampling_requests

        self.sample_references = []
        conditioning, negative = [], []
        for prompt, paths in sampling_requests(self.config.sampler)[:len(prompts)]:
            pictures = first_guides
            if paths and self.backend.supports_references and not self.backend.owns_samples:
                pictures = []
                for path in paths:
                    try:
                        with Image.open(self._file(path)) as reference:
                            picture = reference.convert("RGB")
                        edges = getattr(self.backend, "reference_short_edges", None)
                        pictures.append(fit_short_edge(picture, *edges, self.backend.size_multiple) if edges
                                        else picture.resize(items[0].bucket))
                    except OSError as exc:
                        raise RuntimeError(f"Validation Sampler: cannot open reference '{path}': {exc}") from exc
            self.sample_references.append([self._picture(picture) for picture in pictures])
            conditioning.append(self._prompt(prompt, pictures))
            negative.append(self._prompt(str(self.config.sampler.get("negative_prompt") or ""), pictures))
        if decodes:  # samples, previews and image space losses read the autoencoder during training
            self.encoders.vae()
        if not lazy:  # first use: the items still need it (released once every item is encoded)
            self.backend.release_text_encoder()
        return samples, conditioning, negative

    def _guides(self, item: Item) -> list:
        return item.render_guides(getattr(self.backend, "reference_short_edges", None),
                                  getattr(self.backend, "size_multiple", 1))

    def _encode_item(self, item: Item) -> tuple[tuple, SampleInfo, torch.Tensor | None, list]:
        """One item -> (sample, its card, its loss mask weights, the guide pictures)."""
        self.stages.enter("augment" if item.augment else "load_data")
        caption = self._caption(item)
        if self.backend.owns_samples:
            key = ("clip", item_identity(item), caption)
            if getattr(self.backend, "local_mode", False):
                key += ("lf_h3_local_v1", item.path.parent / "track" / (item.path.stem + ".safetensors"))
            latent, conditioning, references, shown = self._cached(key, lambda: self._encode_clip(item, caption))
            picture = Image.fromarray(shown.numpy())
            mask_card, weight = self._mask(item, latent.shape)
            info = SampleInfo(**mask_card,
                name=item.path.name, path=str(item.path), caption=caption, thumbnail=image_data_url(picture, 320),
                latent_shape=str(list(latent.shape)), text_shape=str(list(conditioning["embeds"].shape)),
                guide_items=tuple(item_pictures(item, moment(item))[1]),
                guide_paths=item.guides,
                reference_shapes=tuple(f"{'guide' if 'guide' in r else 'reference'} {list(r['video'].shape)}"
                                       for r in references if r.get("video") is not None))
            return (latent, conditioning, references), info, weight, []
        clip = None
        if item.path.suffix.lower() in IMAGE_EXTS:
            image, _ = item.render()
        else:
            clip = load_clip(item.path, item.bucket, item.frames or 1, item.fps, item.start, item.video_transform())
            image = clip[len(clip) // 2]
        guides = self._guides(item)
        if guides and not self.backend.supports_references:
            raise RuntimeError(f"{self.backend.name} cannot train with guide / reference images.")
        # a prompt encoder that looks at the references gives a different result for every set of them
        key = (caption, item.guides if self.backend.prompt_sees_references else ())
        if key not in self._prompts_seen:
            self._prompts_seen[key] = self._prompt(caption, guides)

        def encode_target() -> torch.Tensor:
            self.encoders.vae()
            self.stages.enter("encode_image")
            return self.backend.encode_frames(clip) if clip else self.backend.encode_image(image)

        latent = self._cached(("target", item_identity(item)), encode_target)
        references = [self._picture(g) for g in guides]
        mask_card, weight = self._mask(item, latent.shape)
        info = SampleInfo(**mask_card,
            name=item.path.name, path=str(item.path), caption=caption, thumbnail=image_data_url(image, 320),
            latent_shape=str(list(latent.shape)), text_shape=str(list(self._prompts_seen[key]["embeds"].shape)),
            guide_thumbnail=image_data_url(guides[0], 320) if guides else None,
            guide_paths=item.guides,
            guide_items=tuple({"label": f"Input {i}", "kind": "image", "src": image_data_url(g, 240),
                               "filename": path.name, "folder": path.parent.name}
                              for i, (path, g) in enumerate(zip(item.guides, guides), 1)),
            reference_shapes=tuple(str(list(r.shape)) for r in references))
        return (latent, self._prompts_seen[key], references), info, weight, guides

    def _unencoded_info(self, item: Item) -> SampleInfo:
        """The card of an item no step has drawn yet (first use); replaced when it is encoded."""
        return SampleInfo(name=item.path.name, path=str(item.path), caption=self._caption(item), thumbnail="",
                          latent_shape="", text_shape="", guide_paths=item.guides)

    def _encode_lazily(self, index: int, item: Item) -> tuple:
        sample, info, weight, _ = self._encode_item(item)
        self.infos[index] = info
        self.mask_weights[index] = weight
        return sample

    def _release_encoders(self, decodes: bool) -> None:
        """Every item is encoded (first use): the text encoder, and the VAE unless something decodes, leave the GPU."""
        self.backend.release_text_encoder()
        if not decodes and hasattr(self.backend, "release_vae"):
            self.backend.release_vae()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _mask(self, item: Item, shape: torch.Size) -> tuple[dict[str, Any], torch.Tensor | None]:
        """What the item's card shows of its loss mask, and the mask's latent weights (Masked Loss)."""
        if self.masked is None:
            return {}, None
        from latentflow.engine.masks import coverage, render_mask

        mask = render_mask(item)
        if mask is None:
            return {}, None
        return ({"mask_thumbnail": image_data_url(mask.convert("RGB"), 320), "mask_coverage": coverage(mask)},
                self.masked.weights(mask, shape))

    def _encode_clip(self, item: Item, caption: str) -> tuple:
        self.encoders.vae()
        self.encoders.text()
        self.stages.enter("encode_image")
        latent, conditioning, references, picture = self.backend.encode_item(item, caption)
        return latent, conditioning, references, torch.from_numpy(np.array(picture.convert("RGB")))

    # --- sampling and checkpoints ------------------------------------------------
    async def _fit_spatial_key(self, params: dict[str, Any], samples: Any, count: int, config: TrainConfig) -> None:
        """Closed-form start of the Spatial Key: the frozen model and the merged one see the same noisy clips."""
        wanted = max(1, int(params.get("fit_samples", 32)))
        linear = str(params.get("start", "ridge")) == "ridge"
        await self.log(f"[Spatial Key] solving the start from {wanted} noisy clip(s)...")

        def fit() -> tuple[float, float | None] | None:
            self.stages.enter("fit_key", 0)
            rng = random.Random(1729)
            generator = torch.Generator(self.device).manual_seed(1729)

            order = [i for _ in range(-(-wanted // count)) for i in rng.sample(range(count), count)]

            def pairs():
                for index in range(wanted):
                    latent, cond, references = samples[order[index]]
                    clean = latent.to(self.device)
                    # the noise levels of the training, so the key fits the levels it is used at
                    level = (sample_sigma_grid(self.backend.sigma_grid, config.noise, progress=0.0) if self.backend.sigma_grid
                             else 1.0 - float(sample_timesteps(config.noise, 1, seed=1729 + index)[0]))
                    noise = torch.randn(clean.shape, generator=generator, device=self.device, dtype=clean.dtype)
                    sigma = torch.tensor([level], device=self.device, dtype=torch.float32)
                    noisy = ((1.0 - level) * clean + level * noise).to(self.backend.dtype)
                    yield (noisy, sigma, cond), ({"references": references} if references else {})

            return self.backend.fit_spatial_key(pairs(), float(params.get("ridge", 0.03)), linear)

        explained = await in_thread(fit)
        if explained is not None and linear:
            used, unseen = explained
            await self.log(f"[Spatial Key] the linear key restores {100.0 * used:.1f}% of the detail lost in the merged blocks"
                           + ("" if unseen is None else f", {100.0 * unseen:.1f}% on inputs it was not solved from"))

    async def _sample(self, step: int, prompts: list[str], conditioning: list, negative: Any) -> None:
        from latentflow.core.sampling import parse_sample_resolution, sample_frames_kwargs

        cfg = self.config.sampler
        width, height = parse_sample_resolution(cfg)
        frame_kw = sample_frames_kwargs(self.backend, cfg)
        self.stages.enter("sample", step)
        attention = str(cfg.get("sample_attention_backend", "auto"))

        def generate_sample(*args):
            from latentflow.training.attention import sdpa_context

            with sdpa_context(attention):
                return self.backend.sample(*args, **frame_kw)

        for number, (prompt, cond) in enumerate(zip(prompts, conditioning)):
            seed = int(cfg.get("seed", 42)) + (0 if cfg.get("fixed_seed", True) else step)
            image = await in_thread(
                generate_sample, cond, negative[number], width, height,
                int(cfg.get("inference_steps", 28)), float(cfg.get("cfg_scale", 4.0)), seed,
                *([self.sample_references[number]] if self.sample_references[number] else []))
            folder = self.config.output_dir / "samples"
            folder.mkdir(parents=True, exist_ok=True)
            image.save(folder / f"step{step:06d}_{number}.png")
            event: dict[str, Any] = {"step": step, "image": image_data_url(image), "prompt": prompt}
            if getattr(self.backend, "last_video", None):
                video_path = folder / f"step{step:06d}_{number}.mp4"
                await in_thread(self.backend.save_video, video_path)
                try:
                    rel = video_path.resolve().relative_to(WORKSPACE.resolve()).as_posix()
                except ValueError:
                    rel = str(video_path.resolve())
                event["video_url"] = f"/api/fs/preview?path={quote(rel, safe='')}"
            self.session.samples = (self.session.samples + [event])[-16:]
            await self.broadcast({"type": "sample_preview", "tab_id": self.session.tab_id, "run_id": self.session.run_id, **event})
            await self.log(f"[Sample] step {step}: {prompt[:80]}")

    async def _checkpoint(self, step: int, final: bool, tag: str = "", control_flow_state: dict[str, Any] | None = None) -> Path:
        manual = False if tag else self.session.save_now_event.is_set()
        # A request arriving during the write belongs to the next safe point.
        if manual:
            self.session.save_now_event.clear()
        self.stages.enter("checkpoint", step)
        suffix = f"_{tag}" if tag else ("" if final else f"_step{step:06d}")
        path = self.config.output_dir / f"{self.config.output_name}{suffix}.safetensors"
        from latentflow.training.checkpoint_metadata import checkpoint_metadata

        self.backend.transformer._latentflow_metadata = checkpoint_metadata(
            self.config, step, self.backend.name, self.config.save_training_metadata)
        await in_thread(self.backend.save_lora, path)
        if not tag and self.config.save_optimizer_state and self.optimizer is not None:
            state = path.parent / "latest_optimizer_state.pt"
            payload: dict[str, Any] = {"step": step, "optimizer_state_dict": self.optimizer.state_dict()}
            if control_flow_state:
                payload["control_flow_state"] = control_flow_state
            await in_thread(torch.save, payload, state)
        kind = "H3 local residual" if getattr(self.backend, "local_mode", False) else "LoRA"
        await self.log(f"[Checkpoint] {kind} saved ({path.stat().st_size / 1024**2:.1f} MB) -> {path}")
        if manual:
            await self.log(f"[Checkpoint] Manual save completed at step {step}.")
        await self.sync.sync_checkpoint(path, is_final=final)
        await self.alerts.evaluate("checkpoint", step=step, max_steps=self.config.steps, checkpoint_path=str(path))
        return path

    async def _checkpoint_after_step(self, step: int, control_flow_state: dict[str, Any] | None = None) -> None:
        scheduled = self.config.save_every and step % self.config.save_every == 0
        if step < self.config.steps and (scheduled or self.session.save_now_event.is_set()):
            await self._checkpoint(step, final=False, control_flow_state=control_flow_state)

    # --- loop ----------------------------------------------------------------------
    async def run(self) -> None:
        try:
            with vram_limit(self.config.vram_limit_gb, self.device):
                await self._run()
        except Exception as exc:
            owner = getattr(getattr(self, "stages", None), "active_node_id", None)
            if owner and not hasattr(exc, "latentflow_node_id"):
                setattr(exc, "latentflow_node_id", owner)
            raise
        finally:
            if self.parallel is not None:
                await in_thread(self.parallel.close)
                self.parallel = None
            if self.node_outputs is not None:
                self.node_outputs.close()

    async def _starting_point(self, spec: AdapterSpec) -> tuple[Any, str]:
        """The checkpoint to resume, and the LoRA to start from ('' for a new one)."""
        config = self.config
        warm = str(config.lora.get("init_from_lora_path", "") or "").strip()
        chained = await in_thread(resolve_path_reference, warm, WORKSPACE)
        if chained:
            warm = str(chained[0])
            await self.log(f"[Warm start] {REFERENCE_PREFIX}{chained[1]} -> {warm}")
        resume = find_resume_point(self._file(config.resume_from)) if config.resume_from else None
        if resume is None and config.resume_latest and not warm:
            backbone = next((node.params for node in self.plan.nodes_by_id.values() if node.type == "dit_model"), {})
            resume = await in_thread(find_latest_tab_checkpoint, self.session.tab_id, config.output_root or config.output_dir.parent,
                                     config.output_name, backbone)
        if resume:
            await self.log(f"[Resume] selected {resume.weights.name} (step {resume.step})")
            await in_thread(validate_resume_adapter, resume.weights, spec)
        elif not warm:
            await self.log("[Resume] Starting fresh. No checkpoint selected." if config.resume_latest
                           else "[Resume] Automatic checkpoint selection is disabled. Starting fresh.")
        if resume and config.stop_mode != "epochs" and resume.step >= config.steps:
            raise RuntimeError(f"Resume: {resume.weights.name} is already at step {resume.step}; set Max Steps above it "
                               "(it counts the total, including the steps already done).")
        if not resume and warm and not self._file(warm).is_file():
            raise RuntimeError(f"Warm start: LoRA not found: {warm}")
        return resume, warm

    async def _run(self) -> None:
        config = self.config
        refused = unsupported_nodes(list(self.plan.nodes_by_id.values()))
        if refused:
            raise RuntimeError(f"Real training does not support these nodes yet: {', '.join(refused)}. Remove or bypass them.")
        adapter = str(config.lora.get("adapter_type", "LoRA"))
        spec = AdapterSpec.from_params(config.lora)
        # checked before any encoding, so an impossible combination fails at once and not after the cache
        named = str(config.lora.get("distillation_adapter_path", "") or "").strip()
        wanted = named or self.backend.default_assistant
        only_key = bool(self.backend.merged_middle) and not self.backend.merged_middle.get("train_lora")
        if only_key and not named:
            wanted = ""  # nothing of the model is trained, and the key must fit the model as it generates
        if wanted and wanted.lower() != "none" and not spec.runs_base_layer:
            kind = f"{adapter} with weight decomposition" if spec.weight_decompose else adapter
            if named:
                raise RuntimeError(f"A training adapter does not combine with {kind}: use LoRA, LoHa, LoKr, GLoRA or "
                                   "Full (diff) without weight decomposition, or set the adapter path to 'none'.")
            await self.log(f"[{self.backend.name}] {kind} cannot use the model's de-distillation training adapter, so this "
                           "run trains without it; long runs on this checkpoint tend to break the pictures", "warn")
            wanted = ""

        if config.vram_limit_gb:
            await self.log(f"[Memory] the training is limited to {config.vram_limit_gb:g} GB of GPU memory")
        if encoder_plan(self.backend.encoder_params).active and not self.backend.saves_encoder_memory:
            await self.log(f"[Memory] {self.backend.name} loads its text encoder as published: the Text Encoder memory "
                           "settings have no effect", "warn")
        for kind in unwired_nodes(self.plan):
            await self.log(f"[Graph] '{kind}' is not connected to anything, so it is ignored.", "warn")
        resume, warm = await self._starting_point(spec)
        # the phase bar shows the dataset being measured (every clip is opened) before anything is encoded
        report = LivePhaseReporter(asyncio.get_running_loop(), self.session, self.broadcast, self._emit)
        held_out = []
        evaluator = connected(self.plan, "validation_evaluator")
        prior = connected(self.plan, "prior_preservation")
        prior_weight = float(prior.params.get("weight", .1)) if prior else 0
        if prior and config.distributed_strategy == "pytorch_data_parallel":
            raise ValueError("Prior preservation requires a single training replica.")
        distill = connected(self.plan, "base_distillation")
        distill_weight = float(distill.params.get("weight", 1.0)) if distill else 0.0
        data_weight = float(distill.params.get("data_weight", 0.0)) if distill else 1.0
        if distill and config.distributed_strategy == "pytorch_data_parallel":
            raise ValueError("Distill from Base requires a single training replica.")
        middle = self.backend.merged_middle
        match_weight = float(middle["key"].get("match_weight", 1.0)) if middle.get("key") else 0.0
        if middle and config.distributed_strategy == "pytorch_data_parallel":
            raise ValueError("Merged Middle requires a single training replica.")
        guard_uses_validation = evaluator and any(
            edge.source == evaluator.id and self.plan.nodes_by_id[edge.target].type == "training_guard"
            for edge in self.plan.edges)
        produced: dict[str, Any] = {}
        items = await collect_items(self.plan, self._context, config.resolution, self.backend.size_multiple,
                                    config.video_frames if self.backend.supports_video else 0, self.backend.fit_frames, self.live,
                                    lambda done, total, stage: report.report(
                                        "loading", MEASURING[stage], 100.0 * done / max(total, 1), f"{done}/{total}"), held_out=held_out,
                                    outputs=produced)
        self.items, self.node_outputs = items, NodeOutputs(produced)
        if config.stop_mode == "epochs":
            parallel = config.num_gpus if config.distributed_strategy == "pytorch_data_parallel" else 1
            per_step = config.batch_size * config.grad_accum * parallel
            per_epoch = steps_for_epochs(len(items), 1, per_step)
            config.steps = steps_for_epochs(len(items), config.epochs, per_step)
            config.save_every = config.save_every_epochs * per_epoch
            await self.log(f"[Epochs] {config.epochs} epochs x {per_epoch} steps ({per_step} items per step) = {config.steps} steps"
                           + (f"; a checkpoint every {config.save_every_epochs} epoch(s)" if config.save_every else ""))
            if resume and resume.step >= config.steps:
                raise RuntimeError(f"Resume: {resume.weights.name} is already at step {resume.step}, past {config.epochs} epochs.")
        if config.snr_gamma:
            await self.log(f"[Loss] Min-SNR weighting, gamma {config.snr_gamma:g}")
        await self.log(f"[{self.backend.name}] {len(items)} training images | {config.steps} steps | output {config.output_dir}")
        # show a real training image as the target (decoding a 4K clip takes a while: in a thread)
        def target_preview() -> str:
            if items[0].path.suffix.lower() in IMAGE_EXTS:
                first, _ = items[0].render()
            else:
                first = load_clip(items[0].path, items[0].bucket, 1, None, items[0].start, items[0].video_transform())[0]
            return image_data_url(first)

        self.session.target_image = await in_thread(target_preview)
        await self.broadcast({"type": "target_preview", "tab_id": self.session.tab_id, "run_id": self.session.run_id,
                              "image": self.session.target_image})
        self.stages = StageReporter(asyncio.get_running_loop(), self.plan, self.session, self.broadcast)
        listen(lambda repo, done, total: report.report(  # the bar moves while a model downloads
            "downloading", f"Downloading {repo}", 100.0 * done / total, f"{done / 1e9:.1f} / {total / 1e9:.1f} GB"))
        prompts = self._prompts() if config.sampler else []
        self.cache, cache_only = build_cache(self.plan, self.backend, self._file)
        decodes = bool(prompts) or config.preview_x0 or build_aux_stack(self.plan) is not None or build_rl_stage(self.plan) is not None
        if self.cache is None:
            await self.log("[Cache] Disk cache is off. Add Latent & Embed Cache to reuse encodings across runs.")
        lazy = config.encode_timing == "first_use"
        if lazy and (cache_only or config.distributed_strategy == "pytorch_data_parallel"):
            lazy = False
            await self.log("[Encoding] 'first use' does not combine with "
                           + ("Cache-Only Mode" if cache_only else "data parallel") + ": encoding everything first", "warn")
        samples, conditioning, negative = await in_thread(self._encode, items + held_out, prompts, report, decodes and not cache_only, lazy)
        self.lazy_samples = samples if lazy else None
        validation_samples = []
        if held_out and not self.session.stop_event.is_set():
            validation_samples = await in_thread(lambda: [samples[i] for i in range(len(items), len(items) + len(held_out))])
            if not lazy:
                del samples[len(items):]
                del self.infos[len(items):]
                del self.mask_weights[len(items):]
        if lazy:
            where = f", saved to {self.cache.folder}" if self.cache is not None else " (kept in memory for this run only)"
            await self.log(f"[Encoding] first use: each of the {len(items)} items is encoded the first time a step draws "
                           f"it{where}; the encoders stay on the GPU until all are encoded")
        elif self.cache is not None:
            moved = f" ({self.cache.migrated} renamed from the older path-based keys)" if self.cache.migrated else ""
            await self.log(f"[Cache] {self.cache.hits} reused from disk{moved}, {self.cache.misses} encoded -> {self.cache.folder}")
        if self.masked is not None and not self.session.stop_event.is_set() and not lazy:
            with_mask = sum(1 for w in self.mask_weights if w is not None)
            if not with_mask:
                raise RuntimeError("Masked Loss: no item has a mask. Set 'Loss Mask' on the Dataset Loader (a mask folder "
                                   "or the alpha channel), or remove the Masked Loss node.")
            await self.log(f"[Loss] masked: {with_mask}/{len(self.mask_weights)} items have a mask | {self.masked.summary()}"
                           + ("" if with_mask == len(self.mask_weights) else "; the others train on the whole picture"),
                           "info" if with_mask == len(self.mask_weights) else "warn")
        if self.infos and self.infos[0].reference_shapes:
            await self.log(f"[{self.backend.name}] {len(self.infos[0].reference_shapes)} visual condition(s) per target, encoded by the VAE"
                           + (" and shown to the text encoder" if self.backend.prompt_sees_references else ""))
        if self.session.stop_event.is_set():
            return
        if cache_only:
            report.clear()
            await self.log("[Cache] cache only mode: finished without loading the transformer")
            return
        report.report("loading", "Loading transformer", 60.0, force=True, log_line=True)
        self.stages.enter("load_model")
        load_started = time.perf_counter()
        await in_thread(self.backend.load_transformer, config.gradient_checkpointing)
        self.load_ms = (time.perf_counter() - load_started) * 1000.0
        if config.gradient_checkpointing:
            from latentflow.training.memory.checkpointing import configure_gradient_checkpointing, training_load

            ckpt_blocks, total_blocks, resolved_mode = configure_gradient_checkpointing(
                self.backend.transformer,
                config.gradient_checkpointing,
                config.grad_checkpoint_mode,
                self.device,
                len(self.backend.block_devices) or 1,
                training_load(config.resolution, config.video_frames if self.backend.supports_video else 1, config.batch_size),
            )
            if config.grad_checkpoint_mode != "full":
                await self.log(f"[Memory] gradient checkpointing: {ckpt_blocks}/{total_blocks} blocks ({resolved_mode})")
        if self.backend.block_devices:
            await self.log(f"[Multi-GPU] block parallel across {len(self.backend.block_devices)} GPUs")
        if wanted and wanted.lower() != "none":
            layers = await in_thread(self.backend.load_assistant, wanted,
                                             float(config.lora.get("distillation_adapter_weight", 1.0) or 1.0))
            await self.log(f"[{self.backend.name}] training adapter on {layers} layers (off in samples, not exported): {wanted}")
        elif self.backend.default_assistant and spec.runs_base_layer and not only_key:
            await self.log(f"[{self.backend.name}] training WITHOUT the de-distillation adapter: long runs on this checkpoint "
                           "tend to break the pictures", "warn")
        if any(n.type == "noise_scheduler" and n.params.get("start_from_guide") for n in self.plan.nodes_by_id.values()):
            if not self.backend.supports_guide_start:
                raise RuntimeError(f"Start From Guide is not available for {self.backend.name} yet (MiniMax-H3 Video only).")
            if config.distributed_strategy == "pytorch_data_parallel" and config.num_gpus > 1 or self.backend.sigma_grid:
                raise RuntimeError("Start From Guide needs a single GPU and a model that is not step-distilled.")
            await self.log("[Noise] steps start from the guide plus noise and lead to the clean clip; the guide adds no tokens")
        self.stages.enter("attach_lora")
        rank = int(config.lora.get("rank", 16))
        block_filter = str(config.lora.get("target_blocks", "") or "").strip()
        lora_args = (
            rank,
            float(config.lora.get("alpha", rank)),
            str(config.lora.get("target_modules", "")),
            spec,
        )
        trainable = self.backend.add_lora(*lora_args, block_filter=block_filter) if block_filter else self.backend.add_lora(*lora_args)
        flex = getattr(self.backend.transformer, "flex_patch", None)
        if flex is not None:
            plan_note = flex.config()
            await self.log(f"[Patch Plan] fine {plan_note['fine']}, coarse {plan_note['coarse']}"
                           + (f" from noise {plan_note['coarse_from']:g}" if plan_note["coarse"] != "none" else "")
                           + f" | trains the projections of {', '.join(flex.names)} with the adapter")
        elif self.backend.patch_plan:
            await self.log("[Patch Plan] fine 1x2x2 without a coarse size is the native model: nothing changes", "warn")
        if middle:
            first, last = int(middle.get("first_blocks", 4)), int(middle.get("last_blocks", 16))
            await self.log(f"[Merged Middle] native tokens in the first {first} and last {last} blocks, 1x4x4 between them | "
                           + ("trains the Spatial Key" if middle.get("key") else "no Spatial Key")
                           + (" and the LoRA" if middle.get("train_lora") else ", the model and the LoRA stay frozen"))
        if block_filter:
            await self.log(f"[LoRA] block filter active: {block_filter}")
        if config.kernel:
            from latentflow.training.attention import apply_kernel_config

            kernel_notes = apply_kernel_config(self.backend.transformer, config.kernel, self.device)
            if kernel_notes:
                await self.log(f"[Kernel] {' | '.join(kernel_notes)}")
        state_box: list[TrainingState] = [TrainingState(step=0, max_steps=config.steps)]
        dataset_router = DatasetRouter.from_plan(self.plan, items)
        noise_router = NoiseScheduleRouter.from_plan(self.plan)
        primary_loss_gate = PrimaryLossGate.from_plan(self.plan)
        guard = TrainingGuard.from_plan(self.plan)
        aux = build_aux_stack(self.plan, state_box=state_box)
        rl = build_rl_stage(self.plan)
        if dataset_router:
            await self.log(f"[Dataset Switch] mode={dataset_router.mode} | A={len(dataset_router.pool_a)} B={len(dataset_router.pool_b)}")
        if noise_router:
            await self.log(f"[Noise Switch] active: A={noise_router.schedule_a.get('distribution', 'uniform')} -> B={noise_router.schedule_b.get('distribution', 'uniform')}")
        if primary_loss_gate:
            await self.log(f"[Loss Gate] primary loss gate active (condition={primary_loss_gate.controller.params.get('condition')})")
        if guard:
            await self.log(f"[Training Guard] active (min_steps={guard.min_steps}, best={guard.save_best}, early_stop={guard.early_stop_enabled}, spike_skip={guard.skip_spike})")
        if aux:
            report.report("loading", "Loading auxiliary loss networks", 80.0, force=True, log_line=True)
            trainable = [*trainable, *await in_thread(aux.load, self.device, self.backend.dtype)]
            await self.log(f"[Loss] main + {', '.join(loss.label for loss in aux.losses) or 'no auxiliary term'}"
                           f" | {aux.mixer.settings.strategy}")
        optimizer, label = build_optimizer(trainable, {**config.optimizer, "learning_rate": config.learning_rate})
        self.optimizer = optimizer
        if config.distributed_strategy == "pytorch_data_parallel" and config.num_gpus > 1 and (aux or rl or self.masked or getattr(optimizer, "fused_backward", False)):
            raise RuntimeError("Native data parallel currently requires supervised training without auxiliary losses, "
                               "Masked Loss or RL, and an optimizer without fused backward updates (for example AdamW).")
        source = resume.weights if resume else (self._file(warm) if warm else None)
        resized_layers = 0
        if source:
            try:
                if resume:
                    layers, resized_layers = await in_thread(self.backend.load_lora, source, True)
                else:
                    layers, _ = await in_thread(self.backend.load_lora, source)
            except RuntimeError as exc:
                raise RuntimeError(f"{source.name} does not fit this LoRA setup (check adapter type, target modules and base model): {exc}") from exc
            await self.log(f"[{'Resume' if resume else 'Warm start'}] {layers} LoRA layers loaded from {source}")
        if resume:
            if resized_layers:
                await self.log(f"[Resume] adapted {resized_layers} layers to rank {rank} and the configured scale; "
                               f"optimizer starts fresh at step {resume.step + 1}", "warn")
            elif resume.optimizer_state:
                load_optimizer(optimizer, resume.optimizer_state)
                await self.log(f"[Resume] optimizer state restored; continuing at step {resume.step + 1}")
            else:
                await self.log(f"[Resume] no optimizer state saved for step {resume.step}: the optimizer starts fresh", "warn")
        if config.distributed_strategy == "pytorch_data_parallel":
            from latentflow.training.data_parallel import NativeDataParallel

            self.parallel = await in_thread(NativeDataParallel, self.backend, config.num_gpus, config,
                                            wanted, float(config.lora.get("distillation_adapter_weight", 1.0) or 1.0))
            await self.log(f"[Multi-GPU] {config.num_gpus} replicas | gradient sum + weight broadcast | "
                           f"effective batch {config.batch_size * config.grad_accum * config.num_gpus}")
        loss_fn = compile_loss_expression(config.loss_formula, backend="torch")
        report.report("ready", "Training", 100.0, force=True)
        await self.log(f"[{self.backend.name}] {sum(p.numel() for p in trainable):,} trainable parameters | {label} | lr {config.learning_rate:.2e}")
        if prompts:
            every = f"every {config.sample_every} steps" if config.sample_every else "only before and after training"
            await self.log(f"[Sample] {len(prompts)} prompt(s), {every}")
            await self._sample(0, prompts, conditioning, negative)

        if self.backend.sigma_grid:
            if config.noise and str(config.noise.get("distribution", "uniform") or "uniform") != "uniform":
                await self.log(f"[{self.backend.name}] distilled checkpoint: weighting {len(self.backend.sigma_grid)}-step grid "
                               f"using {config.noise.get('distribution')}")
            else:
                await self.log(f"[{self.backend.name}] distilled checkpoint: noise levels are drawn from its "
                               f"{len(self.backend.sigma_grid)} step grid, the timestep sampler is not used")
        if middle and middle.get("key") and not resume and not warm:
            await self._fit_spatial_key(middle["key"], samples, len(items), config)
        self.backend.transformer.train()
        blocks = BlockGradients(self.backend.transformer) if config.track_blocks else None
        trace_every = config.atlas_trace_every
        cost = AtlasCost()
        if blocks or trace_every:
            try:
                self.session.model_atlas = await in_thread(inspect_model, self.backend.transformer, blocks.names if blocks else [])
            except Exception as exc:
                trace_every = 0
                await self.log(f"Model Atlas unavailable ({type(exc).__name__})")
        self.session.atlas_interval = trace_every
        if blocks:
            await self.log(f"[{self.backend.name}] tracking gradients of {len(blocks.names)} blocks")
        if self.device.type == "cuda":
            devices_to_reset = self.backend.block_devices or (self.device,)
            for dev in devices_to_reset:
                torch.cuda.reset_peak_memory_stats(dev)  # the VRAM figure is the training peak, not the encoding one
        latest: dict[str, Any] = {}
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        order: list[int] = []
        eligible = list(range(len(items)))
        applied_exclusions: set[str] = set()
        ema_loss: float | None = None
        best_ema_loss: float | None = None
        last_loss_val: float | None = None
        last_grad_norm: float | None = None
        lr_guard_scale: float = 1.0
        step_notices: list[str] = []
        last_parallel_pool_id: int | None = None
        if resume and resume.optimizer_state:
            cf_saved = load_control_flow_state(resume.optimizer_state)
            if cf_saved:
                ema_loss = cf_saved.get("ema_loss", ema_loss)
                best_ema_loss = cf_saved.get("best_ema_loss", best_ema_loss)
                if dataset_router and "dataset_router" in cf_saved:
                    dataset_router.tracker.load_state_dict(cf_saved["dataset_router"])
                if noise_router and "noise_router" in cf_saved:
                    noise_router.tracker.load_state_dict(cf_saved["noise_router"])
                if primary_loss_gate and "primary_loss_gate" in cf_saved:
                    primary_loss_gate.controller.tracker.load_state_dict(cf_saved["primary_loss_gate"])
                if aux and aux.gate_controllers and isinstance(cf_saved.get("aux_gates"), dict):
                    for gid, ctrl in aux.gate_controllers.items():
                        if gid in cf_saved["aux_gates"]:
                            ctrl.tracker.load_state_dict(cf_saved["aux_gates"][gid])
                if guard and "guard" in cf_saved:
                    guard.load_state_dict(cf_saved["guard"])
                    lr_guard_scale = guard.lr_scale
        if guard and guard.skip_spike and getattr(optimizer, "fused_backward", False):
            await self.log("[Training Guard] skip_grad_spike is ignored for fused-backward optimizers (updates happen during backward)", "warn")

        def _snapshot_control_flow() -> dict[str, Any]:
            snap: dict[str, Any] = {"ema_loss": ema_loss, "best_ema_loss": best_ema_loss}
            if dataset_router:
                snap["dataset_router"] = dataset_router.tracker.state_dict()
            if noise_router:
                snap["noise_router"] = noise_router.tracker.state_dict()
            if primary_loss_gate:
                snap["primary_loss_gate"] = primary_loss_gate.controller.tracker.state_dict()
            if aux and aux.gate_controllers:
                snap["aux_gates"] = {gid: ctrl.tracker.state_dict() for gid, ctrl in aux.gate_controllers.items()}
            if guard:
                snap["guard"] = guard.state_dict()
            return snap

        def _collect_control_cards() -> dict[str, dict[str, Any]]:
            cards: dict[str, dict[str, Any]] = {}
            if dataset_router:
                cards[dataset_router.node_id] = dataset_router.card_info()
            if noise_router:
                cards[noise_router.node_id] = noise_router.card_info()
            if primary_loss_gate:
                cards[primary_loss_gate.node_id] = primary_loss_gate.card_info()
            if aux and aux.gate_controllers:
                for gid, ctrl in aux.gate_controllers.items():
                    cards[gid] = ctrl.card_info()
            if guard:
                cards[guard.node_id] = guard.card_info()
            return cards

        train_attention = str(config.kernel.get("attention_backend", "auto") or "auto")
        train_fallback = bool(config.kernel.get("fallback_to_sdpa", True))

        def train_step(step: int) -> tuple[float, float]:
            from latentflow.training.attention import sdpa_context

            with sdpa_context(train_attention, fallback_to_sdpa=train_fallback):
                return _run_train_step(step)

        def _run_train_step(step: int) -> tuple[float, float, bool]:
            nonlocal last_parallel_pool_id
            step_state = state_box[0]
            if self.parallel is not None:
                optimizer.zero_grad(set_to_none=True)
                pool = dataset_router.active_pool(step_state) if dataset_router else eligible
                if dataset_router:
                    self.stages.enter("route_data", step)
                    if last_parallel_pool_id is not None and id(pool) != last_parallel_pool_id:
                        order.clear()
                    last_parallel_pool_id = id(pool)
                progress = (step - 1) / max(1, config.steps - 1)
                active_noise = config.noise
                if noise_router:
                    active_noise, noise_notice = noise_router.resolve(step_state)
                    if noise_notice:
                        step_notices.append(noise_notice)
                noise_offset = max(0.0, float(active_noise.get("noise_offset", 0.0) or 0.0))
                selections = self.parallel.selections(pool, config, order, progress=progress, active_noise=active_noise)
                latest["sample"] = selections[0][-1][0]
                latest["used"] = [index for group in selections for index, _ in group]
                self.stages.enter("forward", step)
                total, x0 = self.parallel.backward(
                    selections, samples, config, loss_fn, step, trace=trace,
                    primary_loss_gate=primary_loss_gate, step_state=step_state, noise_offset=noise_offset,
                )
                latest["terms"] = {}
                latest["blocks"] = blocks.measure() if blocks else None
                if x0 is not None:
                    latest["x0"] = x0
                self.stages.enter("optimize", step)
                grad_norm = clip_gradients(trainable, float(config.optimizer.get("grad_clip", 1.0) if config.optimizer.get("grad_clip") is not None else 1.0))
                if guard and guard.should_skip_step(grad_norm):
                    self.stages.enter("guard", step)
                    optimizer.zero_grad(set_to_none=True)
                    step_notices.append(f"[Training Guard] step {step}: skipped optimizer update (grad_norm={grad_norm:.2f} > {guard.max_grad_spike:g})")
                    return total, grad_norm, True
                optimizer.step()
                self.parallel.broadcast()
                return total, grad_norm, False
            fused = getattr(optimizer, "fused_backward", False)
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            reward_terms: dict = {}
            prior_total = distill_total = match_total = 0.0
            if rl and rl.due(step):
                if fused:  # these gradients join the update made by the last backward of the step
                    optimizer.accumulating = True
                chosen = random.choice(eligible)
                latent, cond, references = samples[chosen]
                self.stages.enter("sample", step)
                outcome = rl.run(step, self.backend, latent.shape, cond, references, self.infos[chosen].caption,
                                 config.output_dir / "rl", lambda loss: loss.backward())
                reward_terms = rl.terms(outcome)
                self.backend.transformer.train()
            for micro in range(config.grad_accum):
                if dataset_router:
                    self.stages.enter("route_data", step)
                    batch, router_notice = dataset_router.draw_batch(config.batch_size, step_state)
                    if router_notice:
                        step_notices.append(router_notice)
                else:
                    batch = []
                    for _ in range(config.batch_size):
                        if not order:
                            order.extend(random.sample(eligible, len(eligible)))
                        batch.append(order.pop())
                latest["sample"] = batch[-1]
                latest.setdefault("used", []).extend(batch)
                for position, index in enumerate(batch):  # buckets differ in size, so images are processed one by one
                    self.stages.enter("load_data", step)
                    latent, cond, references = samples[index]
                    clean = latent.to(self.device)
                    # t = 1 is clean data; sigma is the noise level
                    self.stages.enter("timestep", step)
                    progress = (step - 1) / max(1, config.steps - 1)
                    active_noise = config.noise
                    if noise_router:
                        active_noise, noise_notice = noise_router.resolve(step_state)
                        if noise_notice:
                            step_notices.append(noise_notice)
                    level = (
                        sample_sigma_grid(self.backend.sigma_grid, active_noise, progress=progress)
                        if self.backend.sigma_grid
                        else 1.0 - float(sample_timesteps(active_noise, 1, progress=progress)[0])
                    )
                    sigma = torch.tensor([level], device=self.device, dtype=torch.float32)
                    noise_offset = max(0.0, float(active_noise.get("noise_offset", 0.0) or 0.0))
                    noise = apply_noise_offset(torch.randn_like(clean), noise_offset)
                    spread = sigma.view(-1, *([1] * (clean.ndim - 1)))  # images are 4D latents, video 5D
                    if active_noise.get("start_from_guide"):
                        start, references = self.backend.split_guide(references, tuple(clean.shape))
                        noisy, target = degraded_start(clean, start.to(clean), noise, level)
                    else:
                        noisy = (1.0 - spread) * clean + spread * noise
                        target = noise - clean
                    self.stages.enter("forward", step)
                    args = (noisy.to(self.backend.dtype), sigma, cond)
                    kwargs = {"references": references} if references else {}
                    base = None
                    if prior_weight or distill_weight or match_weight:
                        self.stages.enter("prior", step)
                        self.backend.capture_inner_states(bool(match_weight))
                        base = base_prediction(self.backend, args, kwargs)
                        self.stages.enter("forward", step)
                    if trace is not None and not micro and not position:
                        pred = trace.predict(self.backend, *args, **kwargs)
                    else:
                        pred = self.backend.predict(*args, **kwargs)
                    self.stages.enter("loss", step)
                    seen, scale = pred.float(), 1.0
                    weights = self.mask_weights[index] if self.masked is not None else None
                    if weights is not None and not self.masked.skip_step():
                        seen, scale = self.masked.view(seen, target.float(), weights)
                    if primary_loss_gate:
                        base_loss = primary_loss_gate(
                            step_state, pred=seen, target=target.float(), noise=noise.float(),
                            latent=clean.float(), weight=1.0, step=step,
                        )
                    else:
                        base_loss = loss_fn(pred=seen, target=target.float(), noise=noise.float(),
                                            latent=clean.float(), weight=1.0, step=step)
                    loss = base_loss * min_snr_weight(level, config.snr_gamma) * scale * data_weight
                    if base is not None:
                        preservation = torch.nn.functional.mse_loss(pred.float(), base)
                        share = preservation.detach().item() / (config.grad_accum * config.batch_size)
                        prior_total += share if prior_weight else 0.0
                        distill_total += share if distill_weight else 0.0
                        loss = loss + (prior_weight + distill_weight) * preservation
                    if match_weight:
                        matched = self.backend.inner_match_loss()
                        self.backend.capture_inner_states(False)
                        if matched is not None:
                            self.stages.enter("match", step)
                            match_total += matched.detach().item() / (config.grad_accum * config.batch_size)
                            loss = loss + match_weight * matched
                    further = self.backend.extra_loss()
                    if further is not None and data_weight > 0.0:
                        loss = loss + further * data_weight
                    if aux:
                        # clean estimate from the velocity prediction: x0 = x_sigma - sigma * v
                        view = StepView(step, config.steps, float(sigma[0]), noisy - spread * pred.float(), clean, self.backend.decode_pixels)
                        loss = aux(loss, view, pred)
                    loss = loss / (config.grad_accum * config.batch_size)
                    self.stages.enter("backward", step)
                    if fused:  # update only on the very last backward of the step
                        optimizer.accumulating = not (micro == config.grad_accum - 1 and position == len(batch) - 1)
                    loss.backward()
                    total += float(loss.item())
                    if config.preview_x0:
                        # clean estimate from the velocity prediction: x0 = x_sigma - sigma * v
                        latest["x0"] = (noisy - spread * pred.detach().float()).cpu()
            latest["terms"] = {**(aux.drain() if aux else {}), **reward_terms}
            if prior and prior_weight:
                latest["terms"][prior.id] = dict(label="Prior MSE", color="#22d3ee", raw=prior_total,
                                                 weight=prior_weight, weighted=prior_total * prior_weight)
            if distill and distill_weight:
                latest["terms"][distill.id] = dict(label="Distill MSE", color="#a78bfa", raw=distill_total,
                                                   weight=distill_weight, weighted=distill_total * distill_weight)
            if match_weight:
                latest["terms"][middle["key"]["id"]] = dict(label="Inner Match", color="#fcd34d", raw=match_total,
                                                            weight=match_weight, weighted=match_total * match_weight)
            latest["blocks"] = blocks.measure(optimizer if fused else None) if blocks else None
            if fused:  # already applied during backward, with the optimizer's own clipping
                grad_norm = optimizer.gradient_norm()
            else:
                grad_norm = clip_gradients(trainable, float(config.optimizer.get("grad_clip", 1.0) if config.optimizer.get("grad_clip") is not None else 1.0))
            if not fused and guard and guard.should_skip_step(grad_norm):
                self.stages.enter("guard", step)
                optimizer.zero_grad(set_to_none=True)
                step_notices.append(f"[Training Guard] step {step}: skipped optimizer update (grad_norm={grad_norm:.2f} > {guard.max_grad_spike:g})")
                return total, grad_norm, True
            self.stages.enter("optimize", step)
            optimizer.step()
            return total, grad_norm, False

        for notice in self.tracker.start():
            await self.log(notice)
        self.stages.drain()
        completed, final_loss = 0, math.nan
        for step in range((resume.step if resume else 0) + 1, config.steps + 1):
            if self.session.stop_event.is_set():
                break
            exclusions = set(db_sample_exclusions(self.session.tab_id))
            if exclusions != applied_exclusions:
                eligible = [index for index, info in enumerate(self.infos[:len(items)]) if info.path not in exclusions]
                if not eligible:
                    raise RuntimeError("All training targets are excluded. Restore at least one target before resuming.")
                if dataset_router:
                    dataset_router.sync_exclusions(self.infos[:len(items)], exclusions)
                order.clear()
                for path in sorted(exclusions - applied_exclusions):
                    await self.log(f"[Dataset] Ignoring target from step {step}: {path}", "warn")
                for path in sorted(applied_exclusions - exclusions):
                    await self.log(f"[Dataset] Restoring target from step {step}: {path}")
                applied_exclusions = exclusions
            started = time.perf_counter()
            step_notices.clear()
            replicas = config.num_gpus if self.parallel is not None else 1
            items_per_step = max(1, config.batch_size * config.grad_accum * replicas)
            state_box[0] = TrainingState(
                step=step,
                max_steps=config.steps,
                epoch=(step * items_per_step) / max(1, len(eligible)),
                loss=last_loss_val,
                ema_loss=ema_loss,
                best_ema_loss=best_ema_loss,
                grad_norm=last_grad_norm,
            )
            current = compute_scheduled_lr(config.learning_rate, step, config.steps, config.lr_schedule or {"schedule_type": "constant"}) * lr_guard_scale
            self.stages.enter("schedule", step)
            for group, base in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base * current / max(config.learning_rate, 1e-12)
            if getattr(optimizer, "fused_backward", False):
                current = optimizer.mean_learning_rate()  # adaptive: the LR Scheduler does not drive it
            previous_interval, trace_every = trace_every, self.session.atlas_interval
            sample_trace = trace_every and (completed == 0 or previous_interval != trace_every or step % trace_every == 0)
            if sample_trace and self.session.model_atlas is None:
                try:
                    self.session.model_atlas = await in_thread(inspect_model, self.backend.transformer, blocks.names if blocks else [])
                except Exception as exc:
                    self.session.atlas_interval = trace_every = 0
                    sample_trace = False
                    await self.log(f"Model Atlas unavailable ({type(exc).__name__})", "warn")
            trace = ForwardTrace(step, self.session.model_atlas) if sample_trace else None
            loss_value, grad_norm, skipped_update = await in_thread(train_step, step)
            if trace is not None:
                if trace.failed:
                    self.session.atlas_interval = trace_every = 0
                    await self.log("Model Atlas trace unavailable. Further sampling disabled.", "warn")
                else:
                    snapshot = trace.snapshot()
                    snapshot["cost"] = cost.observe(self.device, (time.perf_counter() - started) * 1000, True)
                    self.session.atlas_trace = snapshot
                trace = None
            elif trace_every:
                cost.observe(self.device, (time.perf_counter() - started) * 1000, False)
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Loss became {loss_value} at step {step}; lower the learning rate.")
            completed, final_loss = step, loss_value
            last_loss_val, last_grad_norm = loss_value, grad_norm
            for msg in step_notices:
                await self.log(msg)
            guard_action = None
            if not skipped_update:
                alpha = guard.ema_alpha if guard else 0.1
                ema_loss = loss_value if ema_loss is None else (alpha * loss_value + (1.0 - alpha) * ema_loss)
                if best_ema_loss is None or ema_loss < best_ema_loss:
                    best_ema_loss = ema_loss
                validation_loss = None
                if evaluator and (step % max(1, int(evaluator.params.get("interval", 100))) == 0 or step == config.steps):
                    self.stages.enter("validate", step)
                    validation_loss = await in_thread(evaluate, self.backend, validation_samples, self.device)
                    await self.log(f"[Validation] step {step}: MSE={validation_loss:.6g} ({len(validation_samples)} samples)")
                    latest["terms"] = {**(latest.get("terms") or {}), evaluator.id: {
                        "label": "Validation MSE", "card": "Validation MSE", "color": "#2dd4bf",
                        "raw": validation_loss, "weight": 0.0, "weighted": 0.0}}
                if guard and (not guard_uses_validation or validation_loss is not None):
                    guard_action = guard.observe(step, validation_loss if guard_uses_validation else loss_value, grad_norm)
                    lr_guard_scale = guard_action.lr_scale
                    for msg in guard_action.notices:
                        self.stages.enter("guard", step)
                        await self.log(msg)
            if rl and rl.latest:
                await self._report_rollout(step, rl)
            sample, outputs = self.infos[latest["sample"]], None
            if self.node_outputs is not None:
                # a slow step waits a moment for the pictures of its own sample; a fast one shows the last ones drawn
                spent = time.perf_counter() - started
                drawn = await in_thread(self.node_outputs.show, latest["sample"], self.items[latest["sample"]], min(1.0, spent * 0.05))
                if drawn:
                    sample, outputs = self.infos[drawn[0]], drawn[1]
            await self._report_step(step, loss_value, grad_norm, current, (time.perf_counter() - started) * 1000.0, len(items),
                                    latest.get("blocks"), sample, step_samples(self.infos, latest.pop("used", [])), latest.get("terms") or {},
                                    control_cards=_collect_control_cards(), outputs=outputs)
            if guard_action and guard_action.save_best:
                await self._checkpoint(step, final=False, tag="best")
            await self._checkpoint_after_step(step, control_flow_state=_snapshot_control_flow())
            if config.preview_x0 and config.preview_every and step % config.preview_every == 0:
                await self._preview_x0(step, latest["x0"], sample)
            if prompts and config.sample_every and step % config.sample_every == 0 and step < config.steps:
                await self._sample(step, prompts, conditioning, negative)
            if guard_action and guard_action.early_stop:
                break

        self.tracker.close()
        if rl:
            rl.close()
        if not completed:
            return
        path = await self._checkpoint(completed, final=True, control_flow_state=_snapshot_control_flow())
        if prompts:
            await self._sample(completed, prompts, conditioning, negative)
        (config.output_dir / "run_summary.json").write_text(json.dumps({
            "run_id": self.session.run_id, "model": self.backend.name, "steps": completed, "images": len(items),
            "rank": rank, "final_loss": final_loss, "lora": path.name, "targets": getattr(self.backend, "lora_targets", []),
        }, indent=2), encoding="utf-8")

    async def _preview_x0(self, step: int, latent: torch.Tensor, sample: SampleInfo) -> None:
        self.stages.enter("decode", step)
        image = await in_thread(self.backend.decode_latent, latent)
        event = {"step": step, "image": image_data_url(image), "preview_kind": "predicted_x0",
                 "prompt": sample.caption, "sample_name": sample.name, "sample_path": sample.path}
        self.session.samples = (self.session.samples + [event])[-16:]
        await self.broadcast({"type": "sample_preview", "tab_id": self.session.tab_id, "run_id": self.session.run_id, **event})

    async def _report_rollout(self, step: int, rl) -> None:
        outcome, rl.latest = rl.latest, None
        for note in outcome.notes:
            await self.log(f"[RL] step {step} {note}")
        if len(outcome.rewards) < 2:
            await self.log("[RL] fewer than two samples were scored, so there was no policy update this round", "warn")
        else:
            await self.log(f"[RL] step {step}: rewards {', '.join(f'{r:g}' for r in outcome.rewards)} | policy {outcome.policy:.4f} "
                           f"| KL {outcome.divergence:.5f}")
        if outcome.pictures:
            reward, image, prompt = max(outcome.pictures, key=lambda p: p[0])
            event = {"step": step, "image": image_data_url(image), "prompt": f"best rollout, {reward:g}/10: {prompt}"}
            self.session.samples = (self.session.samples + [event])[-16:]
            await self.broadcast({"type": "sample_preview", "tab_id": self.session.tab_id, "run_id": self.session.run_id, **event})

    async def _report_step(self, step: int, loss: float, grad_norm: float, lr: float, ms: float, images: int,
                           block_grads: list[float] | None, sample: SampleInfo, used: list[dict[str, Any]],
                           terms: dict[str, dict], control_cards: dict[str, dict[str, Any]] | None = None,
                           outputs: dict[str, dict[str, Any]] | None = None) -> None:
        if self.device.type == "cuda":
            if self.backend.block_devices:
                per_gpu_vram = [int(torch.cuda.max_memory_allocated(d) / 1024**2) for d in self.backend.block_devices]
                vram = max(per_gpu_vram)
            else:
                per_gpu_vram = []
                vram = int(torch.cuda.max_memory_allocated(self.device) / 1024**2)
        else:
            per_gpu_vram = []
            vram = 0
        psnr = float(-10.0 * math.log10(max(loss, 1e-8)))
        gpu = await in_thread(gpu_state)
        nodes = node_cards(self.plan, sample, images=images, loss=loss, grad_norm=grad_norm, lr=lr, vram_mb=vram,
                           step_ms=ms, load_ms=self.load_ms, stage_ms=self.stages.drain(), terms=terms,
                           control_cards=control_cards, outputs=outputs)
        event = {
            "type": "step_metrics", "tab_id": self.session.tab_id, "run_id": self.session.run_id,
            "step": step, "max_steps": self.config.steps, "loss": round(loss, 5), "grad_norm": round(grad_norm, 4),
            "lr": lr, "psnr": round(psnr, 2), "vram_mb": vram, "step_ms": round(ms, 1), "block_grads": block_grads,
            "sample_name": sample.name, "sample_path": sample.path, "step_samples": used, **gpu,
            "loss_breakdown": {"total": {"label": "Total Loss", "color": "#2dd4bf", "raw": loss, "weight": 1.0, "weighted": loss}, **terms},
            "per_node": nodes,
        }
        if getattr(self.session, "atlas_trace", None) is not None:
            event["atlas_step"] = self.session.atlas_trace["step"]
            if event["atlas_step"] == step:
                self.session.atlas_replay.append(self.session.atlas_trace, event)
        self.history.record(step, nodes)
        # thumbnails are heavy: only the newest event in history keeps its cards
        if self.session.metrics:
            self.session.metrics[-1] = {**self.session.metrics[-1], "per_node": {}}
        self.session.metrics = (self.session.metrics + [event])[-200:]
        db_insert_metric(self.session.run_id, step=step, loss=round(loss, 5), grad_norm=round(grad_norm, 4), lr=lr,
                         psnr=round(psnr, 2), vram_mb=vram, step_ms=round(ms, 1), block_grads=block_grads,
                         sample_name=sample.name, sample_path=sample.path, step_samples=used,
                         gpu_temp=gpu.get("gpu_temp"), gpu_power=gpu.get("gpu_power"),
                         loss_breakdown=event["loss_breakdown"])
        db_update_run_progress(self.session.run_id, current_step=step, max_steps=self.config.steps, loss=round(loss, 5),
                               psnr=round(psnr, 2), backend_engine=f"{self.backend.name} (real training)")
        self.tracker.log_scalars(step, {"loss": loss, "grad_norm": grad_norm, "lr": lr, **gpu})
        await self.broadcast(event)
        await self.alerts.evaluate("step", step=step, max_steps=self.config.steps, loss=loss, grad_norm=grad_norm, lr=lr)
        if step == 1 or step % 10 == 0 or step == self.config.steps:
            vram_note = f"VRAM={vram}MB (per_gpu={per_gpu_vram})" if per_gpu_vram else f"VRAM={vram}MB"
            encoded = ""
            if self.lazy_samples is not None and not self.lazy_samples.complete:
                encoded = f" | encoded {self.lazy_samples.encoded}/{len(self.lazy_samples)}"
            await self.log(f"[{self.backend.name}] step {step}/{self.config.steps} loss={loss:.5f} grad={grad_norm:.3f} {ms:.0f}ms {vram_note} | {sample.name}{encoded}")
        if self.lazy_samples is not None and self.lazy_samples.complete:
            self.lazy_samples = None
            await self.log("[Encoding] every item is encoded: the encoders left the GPU and steps run at full speed")
