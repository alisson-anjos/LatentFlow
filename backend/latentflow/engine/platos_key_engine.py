"""Native Plato's Key calibration engine for LatentFlow.

Supports zero-gradient closed-form hidden-state alignment between any two
LLM / VLM / Text Encoders:
  - Orthogonal Procrustes (thin SVD in float64 + optimal isotropic scale)
  - Closed-Form Ridge Regression & Ridge-Norm (variance matching)
  - Optional PK-LoRA / Visual Adapter gradient refinement

Exports `platos_key_v1` `.safetensors` files directly compatible with
ComfyUI-H3-Text-Encoders (`R`, `scale`, `donor_mean`, `target_mean`).
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import save_file

from latentflow.core.database import db_insert_metric, db_update_run_progress
from latentflow.core.types import CompiledPlan
from latentflow.engine.calibration_prompts import load_calibration_prompts as read_prompts
from latentflow.engine.calibration_progress import EncoderProgress
from latentflow.engine.download_progress import LivePhaseReporter
from latentflow.models.qwen_text import load_text_features

WORD_SPAN_RE = re.compile(r"\S+")

_BUILTIN_FALLBACK_PROMPTS = [
    "A cinematic wide shot of a misty mountain range at sunrise, warm golden light piercing through low clouds.",
    "Portrait of an elderly watchmaker examining a brass pocket watch under a magnifying lamp, shallow depth of field.",
    "Minimalist architectural interior with concrete walls, oak flooring, and dramatic afternoon shadows.",
    "Cyberpunk street market in heavy rain at night, neon reflections on wet asphalt, steam rising from food stalls.",
    "Macro photograph of morning dew droplets on a vibrant green fern leaf, soft bokeh background.",
    "Oil painting of a tempestuous ocean with a tall wooden sailing ship battling towering waves.",
    "Studio product photography of a matte black espresso machine on a marble countertop, crisp rim lighting.",
    "Aerial drone view of winding turquoise river cutting through autumn red and gold forest.",
    "An astronaut floating inside a sunlit cupola window looking down at Earth's glowing blue horizon.",
    "Cozy library filled with floor-to-ceiling wooden bookshelves, leather armchairs, and a crackling fireplace.",
    "Detailed technical blueprint illustration of a mechanical turbine engine on dark indigo paper.",
    "Close-up of a snow leopard resting on a rocky Himalayan ledge during gentle snowfall.",
    "Vibrant street art mural covering a brick alleyway in vibrant teal, magenta, and ochre tones.",
    "Slow-motion splash of clear water hitting a glass bowl, crisp studio strobe lighting.",
    "Traditional Japanese tea house beside a tranquil koi pond surrounded by blooming cherry blossoms.",
    "Futuristic electric sports car parked inside a sleek white wind tunnel with airflow streamlines.",
]


@dataclass
class PlatosKeyResult:
    R: torch.Tensor
    scale: torch.Tensor
    donor_mean: torch.Tensor
    target_mean: torch.Tensor
    metadata: Dict[str, str]


def fit_procrustes_key(
    x_donor: torch.Tensor,
    x_target: torch.Tensor,
    metadata: Optional[Dict[str, Any]] = None,
    save_dtype: torch.dtype = torch.float16,
) -> PlatosKeyResult:
    """Closed-form Orthogonal Procrustes + optimal global isotropic scale (float64 SVD)."""
    xd = x_donor.detach().to(device="cpu", dtype=torch.float64)
    xt = x_target.detach().to(device="cpu", dtype=torch.float64)
    donor_mean = xd.mean(dim=0)
    target_mean = xt.mean(dim=0)
    xd_c = xd - donor_mean
    xt_c = xt - target_mean

    cross_cov = xd_c.T @ xt_c
    u, s, vh = torch.linalg.svd(cross_cov, full_matrices=False)
    R = u @ vh

    denom = xd_c.pow(2).sum() if xd_c.shape[1] <= xt_c.shape[1] else (xd_c @ R).pow(2).sum()
    scale_val = 1.0 if denom <= 1e-12 else float((s.sum() / denom).item())

    str_meta = {
        "format": "platos_key_v1",
        "solver": "procrustes",
        "d_donor": str(xd.shape[1]),
        "d_target": str(xt.shape[1]),
        "num_samples": str(xd.shape[0]),
        "scale": f"{scale_val:.8f}",
    }
    if metadata:
        for k, v in metadata.items():
            str_meta[str(k)] = v if isinstance(v, str) else json.dumps(v)

    return PlatosKeyResult(
        R=R.to(dtype=save_dtype).contiguous(),
        scale=torch.tensor([scale_val], dtype=save_dtype),
        donor_mean=donor_mean.to(dtype=save_dtype).contiguous(),
        target_mean=target_mean.to(dtype=save_dtype).contiguous(),
        metadata=str_meta,
    )


def fit_ridge_key(
    x_donor: torch.Tensor,
    x_target: torch.Tensor,
    ridge_lambda: float = 10.0,
    norm_variance: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
    save_dtype: torch.dtype = torch.float16,
    max_target_norm: float = 0.0,
) -> PlatosKeyResult:
    """Closed-form Ridge Regression (with optional variance matching and sink-outlier filtering)."""
    xd = x_donor.detach().cpu()
    xt = x_target.detach().cpu()
    filtered_outliers = 0
    if max_target_norm and max_target_norm > 0.0:
        keep = xt.float().norm(dim=-1) < float(max_target_norm)
        if keep.any() and not keep.all():
            filtered_outliers = int((~keep).sum().item())
            xd = xd[keep]
            xt = xt[keep]
    donor_mean = xd.mean(dim=0, dtype=torch.float64)
    target_mean = xt.mean(dim=0, dtype=torch.float64)
    gram = torch.zeros(xd.shape[1], xd.shape[1], dtype=torch.float64)
    cross = torch.zeros(xd.shape[1], xt.shape[1], dtype=torch.float64)
    target_energy = 0.0
    for dc, tc in zip(xd.split(8192), xt.split(8192)):
        dc = dc.to(torch.float64) - donor_mean
        tc = tc.to(torch.float64) - target_mean
        gram.addmm_(dc.T, dc)
        cross.addmm_(dc.T, tc)
        if norm_variance:
            target_energy += float(tc.square().sum())
    gram.diagonal().add_(float(ridge_lambda))
    W = torch.linalg.solve(gram, cross)

    scale_val = 1.0
    if norm_variance:
        # Sum of squared predictions is trace(Wᵀ Xᵀ X W), using the unregularized Gram matrix.
        gram.diagonal().sub_(float(ridge_lambda))
        predicted_energy = float(((gram @ W) * W).sum())
        if predicted_energy > 1e-24 * xt.numel():
            scale_val = (target_energy / predicted_energy) ** 0.5

    str_meta = {
        "format": "platos_key_v1",
        "solver": "ridge_norm" if norm_variance else "ridge",
        "ridge_lambda": f"{float(ridge_lambda):.4f}",
        "d_donor": str(xd.shape[1]),
        "d_target": str(xt.shape[1]),
        "num_samples": str(xd.shape[0]),
        "scale": f"{scale_val:.8f}",
    }
    if max_target_norm and max_target_norm > 0.0:
        str_meta["max_target_norm"] = f"{float(max_target_norm):.1f}"
        str_meta["filtered_sink_outliers"] = str(filtered_outliers)
    if metadata:
        for k, v in metadata.items():
            str_meta[str(k)] = v if isinstance(v, str) else json.dumps(v)

    return PlatosKeyResult(
        R=W.to(dtype=save_dtype).contiguous(),
        scale=torch.tensor([scale_val], dtype=save_dtype),
        donor_mean=donor_mean.to(dtype=save_dtype).contiguous(),
        target_mean=target_mean.to(dtype=save_dtype).contiguous(),
        metadata=str_meta,
    )


def evaluate_key(key: PlatosKeyResult, x_donor: torch.Tensor, x_target: torch.Tensor) -> Dict[str, float]:
    xd = x_donor.detach().to(device="cpu", dtype=torch.float64)
    xt = x_target.detach().to(device="cpu", dtype=torch.float64)
    R = key.R.to(dtype=torch.float64)
    scale = float(key.scale.item())
    pred = (xd - key.donor_mean.to(dtype=torch.float64)) @ R * scale + key.target_mean.to(dtype=torch.float64)

    mse = float(torch.mean((pred - xt) ** 2).item())
    var_t = float(torch.mean((xt - xt.mean(dim=0)) ** 2).item())
    r2 = 1.0 - (mse / max(var_t, 1e-12))
    cos = float(torch.nn.functional.cosine_similarity(pred, xt, dim=-1).mean().item())
    return {"cosine_sim": cos, "r2": r2, "mse": mse, "scale": scale}


def _scatter_plane(reference: torch.Tensor, *others: torch.Tensor, dims: int = 3) -> list[torch.Tensor]:
    """Rows as points in [-1, 1]^dims on the top principal directions of ``reference``.

    Encoder states have a few channels hundreds of times larger than the rest. Projected as they are, those
    decide the first direction alone and the points fall on a line, so each channel is first measured in its own
    standard deviation, and each plot axis gets its own scale (taken below the most extreme points)."""
    mean = reference.mean(dim=0, keepdim=True)
    spread = reference.std(dim=0, keepdim=True)
    spread = spread.clamp(min=float(spread.median()) * 0.1 + 1e-6)
    scaled = [(x - mean) / spread for x in (reference, *others)]
    _, _, directions = torch.linalg.svd(scaled[0], full_matrices=False)
    k = min(dims, int(directions.shape[0]))
    flat = [x @ directions[:k].T for x in scaled]
    # the scale comes from the reference alone, so the targets stay put while the other points move
    extent = torch.quantile(flat[0].abs(), 0.95, dim=0).clamp(min=1e-6)
    out = [(x / extent * 0.82).clamp(-0.97, 0.97) for x in flat]
    if k < dims:
        out = [torch.nn.functional.pad(x, (0, dims - k)) for x in out]
    return out


def _compute_2d_alignment_scatter(
    xd_raw: torch.Tensor,
    xd_proj: torch.Tensor,
    xt: torch.Tensor,
    labels: Sequence[str],
    max_points: int = 160,
) -> List[Dict[str, Any]]:
    """Project Target, Donor-Before, and Donor-After onto a shared 3D PCA space for live UI visualization."""
    n = min(max_points, int(xt.shape[0]), int(xd_proj.shape[0]), int(xd_raw.shape[0]))
    if n < 2:
        return []
    xt_s = xt[:n].detach().float().cpu()
    xp_s = xd_proj[:n].detach().float().cpu()
    xb_s = xd_raw[:n].detach().float().cpu()

    # Target and aligned donor share one 3D PCA frame; the donor before alignment has its own
    t3, p3 = _scatter_plane(xt_s, xp_s, dims=3)
    (b3,) = _scatter_plane(xb_s, dims=3)

    cos_vals = torch.nn.functional.cosine_similarity(xp_s, xt_s, dim=-1).tolist()
    xp_n = torch.nn.functional.normalize(xp_s, dim=-1)
    xt_n = torch.nn.functional.normalize(xt_s, dim=-1)
    top1_hits = ((xp_n @ xt_n.T).argmax(dim=-1) == torch.arange(n)).tolist()

    points: List[Dict[str, Any]] = []
    for i in range(n):
        raw_lbl = labels[i % len(labels)] if labels else f"tok_{i}"
        if " ||| " in raw_lbl:
            left, right = [s.strip() for s in raw_lbl.split(" ||| ", 1)]
            short_lbl = f"{left[:10]}→{right[:10]}"
        else:
            # Pick a clean short 1-2 word token label
            words = [w.strip(".,!?;:\"'()|") for w in raw_lbl.split() if len(w.strip(".,!?;:\"'()|")) > 2]
            short_lbl = words[min(1, len(words) - 1)][:14] if words else raw_lbl[:14] or f"tok_{i}"
        points.append(
            {
                "label": short_lbl,
                "tx": round(float(t3[i, 0].item()), 4),
                "ty": round(float(t3[i, 1].item()), 4),
                "tz": round(float(t3[i, 2].item()), 4),
                "bx": round(float(b3[i, 0].item()), 4),
                "by": round(float(b3[i, 1].item()), 4),
                "bz": round(float(b3[i, 2].item()), 4),
                "dx": round(float(p3[i, 0].item()), 4),
                "dy": round(float(p3[i, 1].item()), 4),
                "dz": round(float(p3[i, 2].item()), 4),
                "cos": round(float(cos_vals[i]), 4),
                "top1": bool(top1_hits[i]),
            }
        )
    return points


def save_platos_key(key: PlatosKeyResult, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "R": key.R,
            "scale": key.scale,
            "donor_mean": key.donor_mean,
            "target_mean": key.target_mean,
        },
        str(output_path),
        metadata=key.metadata,
    )
    return output_path



def _local_or_repo(source: str) -> str:
    """A path relative to the project folder (./workspace/...) made absolute; repository ids stay as they are."""
    path = Path(source).expanduser()
    if source and not path.is_absolute() and not path.exists():
        candidate = Path(__file__).resolve().parents[3] / path
        if candidate.exists():
            return str(candidate)
    return source


TARGET_SOURCES = ("Target encoder", "Pre-computed target states (Hugging Face)")


def load_calibration_prompts(ds_params: Dict[str, Any], max_prompts: int = 256) -> Tuple[List[str], str]:
    """Prompts of the configured dataset (see ``engine.calibration_prompts``)."""
    return read_prompts(ds_params, max_prompts, _BUILTIN_FALLBACK_PROMPTS)


def _parse_layers(layer_spec: str) -> List[int]:
    out: List[int] = []
    for tok in str(layer_spec or "-1").split(","):
        tok = tok.strip()
        if tok:
            try:
                out.append(int(tok))
            except ValueError:
                pass
    return out or [-1]


def resolve_feature_backend(source: str) -> str:
    """``native`` for the text encoders implemented here (Qwen3, Qwen3-VL), ``transformers`` for any other model."""
    from latentflow.models.qwen_text.encoder import SUPPORTED

    folder = Path(source).expanduser()
    if folder.is_file() and folder.suffix == ".safetensors":  # one quantized file or SAM 3.1 checkpoint
        from latentflow.models.sam3_text import is_sam3_checkpoint

        if is_sam3_checkpoint(folder):
            return "sam3"
        from latentflow.engine.model_tools.single_file import _header

        base = (_header(folder)[0].get("__metadata__") or {}).get("base_model")
        if base:
            return resolve_feature_backend(base) if base != source else "transformers"
    try:
        if folder.is_dir():
            config = json.loads((folder / "config.json").read_text())
        else:
            from huggingface_hub import hf_hub_download

            config = json.loads(Path(hf_hub_download(source, "config.json")).read_text())
    except Exception:  # noqa: BLE001 - unreadable config: the native loader reports the real problem
        return "native"
    return "native" if config.get("model_type") in SUPPORTED else "transformers"


def _extract_hidden_states(
    repo_or_path: str,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    align_mode: str,
    device: str,
    max_length: int = 256,
    precision: str = "bf16",
    progress: Optional[EncoderProgress] = None,
    batch_size: int = 32,
    feature_backend: str = "native",
    offsets_out: Optional[List[Any]] = None,
) -> Tuple[List[torch.Tensor], int]:
    """Per prompt pooled, per token or per word hidden states of a Qwen text encoder (native PyTorch)."""
    if feature_backend == "auto":
        feature_backend = resolve_feature_backend(repo_or_path)
    if feature_backend == "sam3":
        from latentflow.models.sam3_text import Sam3TextFeatures
        encoder = Sam3TextFeatures(repo_or_path, precision, torch.device(device))
    elif feature_backend == "transformers":
        from latentflow.vlm.features import TransformersFeatures
        encoder = TransformersFeatures(repo_or_path, precision, torch.device(device), layer_indices)
    elif feature_backend == "native":
        encoder = load_text_features(repo_or_path, precision, torch.device(device), progress.loading if progress else None)
    else:
        raise RuntimeError(f"Unknown feature backend: {feature_backend}")
    feats: List[torch.Tensor] = []
    hidden_dim = 0
    if progress is not None and not progress.features(0, len(prompts)):
        raise RuntimeError("Calibration stopped by the user.")
    if feature_backend == "transformers" and progress is not None:
        batch_size = min(batch_size, 4)
    for start in range(0, len(prompts), batch_size):
        group = list(prompts[start : start + batch_size])
        encoded = [encoder.tokenize(prompt, max_length) for prompt in group]
        states = encoder.batch_states([ids for ids, _ in encoded], layer_indices)
        for row, prompt in enumerate(group):
            offsets = encoded[row][1]
            if offsets_out is not None:
                offsets_out.append([(int(a), int(b)) for a, b in offsets])
            selected = [layer[row].float().cpu() for layer in states]
            h = torch.cat(selected, dim=-1) if len(selected) > 1 else selected[0]
            hidden_dim = int(h.shape[-1])
            if align_mode in ("word", "char_overlap"):
                words: List[torch.Tensor] = []
                for match in WORD_SPAN_RE.finditer(prompt):
                    ws, we = match.span()
                    found = [i for i, (ts, te) in enumerate(offsets) if te > ts and ts < we and te > ws]
                    if found:
                        words.append(h[found].mean(dim=0))
                if words:
                    feats.append(torch.stack(words, dim=0))
                    continue
            # sentence mean pooling works across any two tokenizers
            feats.append(h if align_mode == "token" else h.mean(dim=0, keepdim=True))
        if progress is not None and not progress.features(start + len(group), len(prompts)):
            raise RuntimeError("Calibration stopped by the user.")

    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return feats, hidden_dim


async def run_platos_key_calibration(
    session: Any,
    plan: CompiledPlan,
    broadcast: Callable[[dict[str, Any]], Awaitable[None]],
    emit_log: Callable[[Any, str, str], Awaitable[None]],
) -> bool:
    """Execute a Plato's Key calibration workflow (and optional PK-LoRA / visual adapter refinement)."""
    pk_node = next((n for n in plan.nodes_by_id.values() if n.type == "platos_key"), None)
    if pk_node is None:
        return False

    pk_params = pk_node.params
    variant = str(pk_params.get("export_variant", "linear"))
    text_adapter = variant in ("pk_lora", "pk_lora_vision")
    vision_adapter = variant in ("vision_adapter", "pk_lora_vision")
    if variant == "h3_swap_roles":
        from latentflow.engine.h3_role_workflow import run_roles
        return await run_roles(session, plan, pk_node, broadcast, emit_log)
    if variant == "h3_self_binding":
        from latentflow.engine.platos_binding_workflow import run_binding_workflow
        return await run_binding_workflow(session, plan, pk_node, broadcast, emit_log)
    if variant not in ("linear", "pk_lora", "pk_lora_vision", "vision_adapter", "pk_lora_token", "spanflow_v2", "spatial_grounding_sam3"):
        raise RuntimeError(f"Unsupported Plato's Key variant: {variant}")
    if text_adapter and (pk_params.get("feature_backend", "auto") not in ("native", "auto")
                                  or pk_params.get("alignment_mode", "auto") != "sentence"):
        raise RuntimeError("PK-LoRA training currently requires native encoders and sentence alignment.")
    solver = str(pk_params.get("solver", "ridge_norm"))
    align_mode = str(pk_params.get("alignment_mode", "auto"))
    ridge_lambda = float(pk_params.get("ridge_lambda", 10.0))
    max_prompts = int(pk_params.get("max_prompts", 256))
    save_dtype_str = str(pk_params.get("save_dtype", "float16")).lower()
    save_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(
        save_dtype_str, torch.float16
    )
    train_visual = bool(pk_params.get("train_visual_adapter", False))

    # Locate Donor & Target encoders via incoming edges
    donor_node = None
    target_node = None
    ds_node = next((n for n in plan.nodes_by_id.values() if n.type == "dataset_loader"), None)
    lora_node = next((n for n in plan.nodes_by_id.values() if n.type == "lora_adapter"), None)
    for e in plan.edges:
        if e.target == pk_node.id:
            src = plan.nodes_by_id.get(e.source)
            if e.target_handle == "donor_encoder" and src is not None:
                donor_node = src
            elif e.target_handle == "target_encoder" and src is not None:
                target_node = src

    donor_repo = _local_or_repo(str((donor_node.params if donor_node else {}).get("model_repo_or_path", "")).strip())
    target_repo = _local_or_repo(str((target_node.params if target_node else {}).get("model_repo_or_path", "")).strip())
    if variant == "spatial_grounding_sam3":
        from latentflow.engine.platos_spatial_grounding_workflow import run_spatial_grounding_workflow

        reporter = LivePhaseReporter(asyncio.get_running_loop(), session, broadcast, emit_log)
        return await run_spatial_grounding_workflow(session, plan, pk_node, donor_repo, target_repo, broadcast, emit_log, reporter)
    if variant == "pk_lora_token":
        from latentflow.engine.platos_text_workflow import run_token_text_workflow

        reporter = LivePhaseReporter(asyncio.get_running_loop(), session, broadcast, emit_log)
        return await run_token_text_workflow(session, plan, pk_node, donor_repo, lora_node, broadcast, emit_log, reporter)
    if variant == "spanflow_v2":
        from latentflow.engine.platos_spanflow_workflow import run_spanflow_workflow

        return await run_spanflow_workflow(plan, session, broadcast, emit_log, pk_node, donor_node, _local_or_repo)
    donor_label = donor_repo or str((donor_node.params if donor_node else {}).get("encoder_arch", "Donor LLM/VLM"))
    target_label = target_repo or str((target_node.params if target_node else {}).get("encoder_arch", "Target LLM/VLM"))
    donor_layers = _parse_layers(str((donor_node.params if donor_node else {}).get("layer_indices", "-1")))
    target_layers = _parse_layers(str((target_node.params if target_node else {}).get("layer_indices", "-1")))

    vision_folder = str(pk_params.get("vision_dataset_path") or "").strip()
    if vision_adapter:
        from latentflow.training.platos_vision_calibration import vision_images

        if not donor_repo or not target_repo:
            raise RuntimeError("Vision adapter calibration needs both Donor and Target vision encoders, even with pre-computed text states.")
        if not vision_folder:
            ds_params = ds_node.params if ds_node else {}
            source = str(ds_params.get("source_uri") or "").strip()
            if ds_params.get("source_type") == "huggingface" and source:
                from latentflow.engine.dataset_sources import fetch_hf_dataset

                root = Path(__file__).resolve().parents[3] / "workspace" / "datasets" / "hf"
                try:
                    folder = await asyncio.to_thread(fetch_hf_dataset, source, ds_params, root, lambda _: None)
                except RuntimeError as exc:
                    raise RuntimeError(f"PK-LoRA Vision could not read images from the calibration dataset. "
                                       f"Use a split with images or choose a vision folder. {exc}") from exc
                vision_folder = str(folder)
            else:
                vision_folder = source
        images = await asyncio.to_thread(vision_images, vision_folder)
        await emit_log(session, "info", f"[PK-LoRA Vision] Using {len(images)} images from {vision_folder}")

    base_vision_key = str(pk_params.get("vision_base_key_path") or "").strip()
    if variant == "vision_adapter" and base_vision_key:
        from latentflow.engine.checkpoint_sync import CheckpointSyncEngine
        from latentflow.training.platos_vision_calibration import append_vision_adapter

        base_path = Path(_local_or_repo(base_vision_key)).expanduser().resolve()
        if not base_path.is_file():
            raise RuntimeError(f"Linear Plato's Key file does not exist: {base_path}")
        out_path = Path(str(pk_params.get("output_path") or "./workspace/platos_keys/vision_adapter.safetensors")).expanduser()
        if not out_path.is_absolute():
            out_path = Path(__file__).resolve().parents[3] / out_path
        out_path = out_path.with_suffix(".safetensors").resolve()
        visual_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        rank = int((lora_node.params if lora_node else {}).get("rank", 16))
        alpha = float((lora_node.params if lora_node else {}).get("alpha", rank))
        steps = max(1, int(pk_params.get("pk_lora_steps", 50) or 50))
        lr = float(pk_params.get("pk_lora_lr", 0.0002) or 0.0002)
        loop = asyncio.get_running_loop()
        backend_choice = str(pk_params.get("feature_backend", "auto"))
        donor_backend = await asyncio.to_thread(resolve_feature_backend, donor_repo) if backend_choice == "auto" else backend_choice
        target_backend = await asyncio.to_thread(resolve_feature_backend, target_repo) if backend_choice == "auto" else backend_choice

        async def report_vision_step(step, loss):
            event = {"type": "step_metrics", "tab_id": session.tab_id, "run_id": session.run_id,
                     "step": step, "max_steps": steps, "loss": loss, "lr": lr, "grad_norm": 0.0, "step_ms": 0.0}
            session.metrics.append(event)
            db_insert_metric(session.run_id, step=step, loss=loss, grad_norm=0., lr=lr, step_ms=0.)
            db_update_run_progress(session.run_id, current_step=step, max_steps=steps, loss=loss)
            await broadcast(event)
            await emit_log(session, "info", f"[PK-LoRA Vision] Step {step}/{steps} | MSE={loss:.5f}")

        await emit_log(session, "info", f"[PK-LoRA Vision] Reusing linear text key: {base_path.name}")
        stats = await asyncio.to_thread(
            append_vision_adapter, base_path, out_path, donor_repo, target_repo, vision_folder, visual_device,
            steps=steps, rank=rank, alpha=alpha, learning_rate=lr, donor_backend=donor_backend,
            target_backend=target_backend, should_stop=session.stop_event.is_set,
            on_step=lambda step, loss: asyncio.run_coroutine_threadsafe(report_vision_step(step, loss), loop).result())
        await emit_log(session, "info", "[PK-LoRA Vision] Held-out image: "
                       f"MSE {float(stats['vision_validation_mse_linear']):.5f} linear, "
                       f"{float(stats['vision_validation_mse_adapter']):.5f} with adapter | "
                       f"cos={float(stats['vision_validation_cosine_adapter']):.4f} | saved -> {out_path}")
        await CheckpointSyncEngine(plan, session, emit_log).sync_checkpoint(out_path, is_final=True)
        return True

    precached = str(pk_params.get("target_source", TARGET_SOURCES[0])) == TARGET_SOURCES[1]
    if precached:  # the prompts come with the target states
        prompts, prompt_src = [], "pre-computed target states"
    else:
        prompts, prompt_src = await asyncio.to_thread(
            load_calibration_prompts, ds_node.params if ds_node else {}, max_prompts
        )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def max_tokens(node: Any) -> int:
        return int((node.params if node else {}).get("max_tokens", 256) or 256)

    def precision(node: Any) -> str:
        return str((node.params if node else {}).get("quantization", "bf16") or "bf16")

    await emit_log(
        session,
        "info",
        f"[Plato's Key] Starting {solver} calibration: {donor_label} -> {target_label} | {len(prompts)} prompts ({prompt_src}) | align={align_mode} | device={device}",
    )

    phase_rep = LivePhaseReporter(asyncio.get_running_loop(), session, broadcast, emit_log)
    phase_rep.report("calibrating", f"Preparing {len(prompts)} prompts ({prompt_src})", 10.0, force=True)

    t0 = time.perf_counter()
    used_real_hf = False
    synthetic_ok = bool(pk_params.get("allow_synthetic_calibration", False))
    backend_choice = str(pk_params.get("feature_backend", "auto"))
    if precached:
        from latentflow.engine import platos_key_precached as cached

        if not donor_repo:
            raise RuntimeError("Plato's Key needs a model repo or path on the Donor Text Encoder node.")
        if text_adapter:
            raise RuntimeError("Pre-computed token states support a linear text key, optionally with a vision adapter.")
        selection = str(pk_params.get("precached_languages", "all"))
        codes = cached.language_codes(selection)
        repo = str(pk_params.get("precached_dataset") or cached.DATASET).strip()
        folder = str(pk_params.get("precached_folder") or cached.FOLDER).strip().strip("/")
        tokenizer_repo = str(pk_params.get("precached_tokenizer") or cached.TARGET_TOKENIZER).strip()
        phase_rep.report("downloading", f"Pre-computed target states: {repo} ({', '.join(codes)})", 5.0, force=True, log_line=True)
        prompts, targets = await asyncio.to_thread(cached.load_selected_targets, selection, max_prompts, repo, folder)
        t_offsets = await asyncio.to_thread(cached.target_offsets, prompts, tokenizer_repo)
        prompt_src, target_label, target_layers, target_backend = f"{repo} ({len(codes)} sets)", (
            "minimax_h3_32b" if repo == cached.DATASET else f"{repo}/{folder}"), [], "precomputed"
        donor_backend = await asyncio.to_thread(resolve_feature_backend, donor_repo) if backend_choice == "auto" else backend_choice
        await emit_log(session, "info", f"[Plato's Key] {len(prompts)} prompts with pre-computed target states; donor backend {donor_backend}")
        d_offsets: List[Any] = []
        phase_rep.report("downloading", f"Loading / extracting Donor: {donor_repo}", 25.0, f"layers={donor_layers}", force=True, log_line=True)
        d_feats, _ = await asyncio.to_thread(
            _extract_hidden_states, donor_repo, prompts, donor_layers, "token", device, max_tokens(donor_node), precision(donor_node), EncoderProgress(asyncio.get_running_loop(), session, broadcast, phase_rep, donor_node.id if donor_node else None, "Donor", 12.0, 80.0, ds_node.id if ds_node else None, prompts), feature_backend=donor_backend, offsets_out=d_offsets
        )
        xs, ys = await asyncio.to_thread(cached.pair_rows, d_feats, d_offsets, targets, t_offsets)
        fit_prompt_count = max(1, len(xs) - max(1, int(len(xs) * 0.15)))
        fit_rows = sum(len(rows) for rows in xs[:fit_prompt_count])
        x_donor, x_target = torch.cat(xs, dim=0), torch.cat(ys, dim=0)
        del d_feats, targets, xs, ys
        used_real_hf = True
    elif not (donor_repo and target_repo) and not synthetic_ok:
        raise RuntimeError(
            "Plato's Key needs a model repo or path on both the Donor and Target Text Encoder nodes. "
            "For a dry run on random data, enable 'Synthetic Dry-Run' on the Plato's Key node."
        )

    if not precached:
        donor_backend = await asyncio.to_thread(resolve_feature_backend, donor_repo) if backend_choice == "auto" and donor_repo else backend_choice
        target_backend = await asyncio.to_thread(resolve_feature_backend, target_repo) if backend_choice == "auto" and target_repo else backend_choice
    if donor_repo and target_repo and not precached:
        await emit_log(session, "info", f"[Plato's Key] Encoder backends: donor={donor_backend}, target={target_backend}")
        try:
            eff_align = "sentence" if align_mode == "auto" else align_mode
            phase_rep.report("downloading", f"Loading / extracting Donor: {donor_repo}", 25.0, f"layers={donor_layers}", force=True, log_line=True)
            d_feats, d_dim = await asyncio.to_thread(
                _extract_hidden_states, donor_repo, prompts, donor_layers, eff_align, device, max_tokens(donor_node), precision(donor_node), EncoderProgress(asyncio.get_running_loop(), session, broadcast, phase_rep, donor_node.id if donor_node else None, "Donor", 12.0, 45.0, ds_node.id if ds_node else None, prompts), feature_backend=donor_backend
            )
            phase_rep.report("downloading", f"Loading / extracting Target: {target_repo}", 60.0, f"layers={target_layers}", force=True, log_line=True)
            t_feats, t_dim = await asyncio.to_thread(
                _extract_hidden_states, target_repo, prompts, target_layers, eff_align, device, max_tokens(target_node), precision(target_node), EncoderProgress(asyncio.get_running_loop(), session, broadcast, phase_rep, target_node.id if target_node else None, "Target", 48.0, 84.0, ds_node.id if ds_node else None, prompts), feature_backend=target_backend
            )
            # Align per-prompt sequence lengths cleanly
            x_d_list, x_t_list = [], []
            for df, tf in zip(d_feats, t_feats):
                if df.shape[0] == tf.shape[0]:
                    x_d_list.append(df)
                    x_t_list.append(tf)
                else:
                    x_d_list.append(df.mean(dim=0, keepdim=True))
                    x_t_list.append(tf.mean(dim=0, keepdim=True))
            x_donor = torch.cat(x_d_list, dim=0)
            x_target = torch.cat(x_t_list, dim=0)
            used_real_hf = True
        except Exception as exc:
            if not synthetic_ok:
                raise RuntimeError(f"Plato's Key: could not extract hidden states ({exc}). Nothing was exported.") from exc
            await emit_log(session, "warn", f"[Plato's Key] HF extraction failed ({exc}); using SYNTHETIC data as requested.")

    if not used_real_hf:
        # Deterministic structured synthetic hidden space (allows offline/CPU testing & dry runs)
        gen = torch.Generator().manual_seed(42)
        n_samples = max(64, len(prompts) * 4)
        d_dim, t_dim = 256, 512
        x_donor = torch.randn(n_samples, d_dim, generator=gen)
        true_R, _ = torch.linalg.qr(torch.randn(t_dim, d_dim, generator=gen))
        x_target = (x_donor @ true_R.T) * 1.45 + 0.08 * torch.randn(n_samples, t_dim, generator=gen) + 0.25

    # Train/val split (85% fit / 15% eval)
    n_total = x_donor.shape[0]
    if precached:
        n_fit = fit_rows
        n_val = n_total - n_fit
        if min(n_fit, n_val) < 2:
            raise RuntimeError("Pre-computed calibration needs at least two usable fit and validation token rows from separate prompts.")
    else:
        n_val = max(2, int(n_total * 0.15))
        n_fit = max(2, n_total - n_val)
    xd_fit, xt_fit = x_donor[:n_fit], x_target[:n_fit]
    xd_val, xt_val = x_donor[n_fit:], x_target[n_fit:]

    meta = {
        "donor_model": donor_label,
        "target_model": target_label,
        "alignment_mode": align_mode,
        "prompt_source": prompt_src,
        "donor_layers": json.dumps(donor_layers),
        "target_layers": json.dumps(target_layers),
        "real_hf_extraction": str(used_real_hf).lower(),
        "feature_backend": f"{donor_backend}->{target_backend}",
        "feature_modality": "text",
    }
    if precached:  # token keys: ComfyUI-H3-Text-Encoders resamples donor tokens onto H3's by character overlap
        meta["alignment"] = "char_overlap_qwen"
        meta["alignment_mode"] = "char_overlap"

    phase_rep.report("solving", f"Solving {solver} ({x_donor.shape[1]}d -> {x_target.shape[1]}d)", 85.0, f"{n_fit} fit / {n_val} val", force=True)
    max_target_norm = float(pk_params.get("max_target_norm", 0.0))
    if solver in ("ridge", "ridge_norm"):
        key_res = await asyncio.to_thread(
            fit_ridge_key, xd_fit, xt_fit, ridge_lambda, solver == "ridge_norm", meta, save_dtype, max_target_norm
        )
    else:
        key_res = await asyncio.to_thread(fit_procrustes_key, xd_fit, xt_fit, meta, save_dtype)
    phase_rep.clear()

    eval_stats = await asyncio.to_thread(evaluate_key, key_res, xd_val, xt_val)
    if precached:
        key_res.metadata.update(
            validation_split="held_out_prompts",
            fit_prompts=str(fit_prompt_count),
            validation_prompts=str(len(prompts) - fit_prompt_count),
            **{f"validation_{metric}": str(eval_stats[metric]) for metric in ("cosine_sim", "r2", "mse")},
        )

    # Compute 2D PCA alignment scatter (Donor Before -> Donor Aligned -> Target) for live UI visualization
    xd_vis = xd_val.float()
    # the plotted points are the held out ones: name them after their own prompts
    vis_labels = list(prompts[n_fit:]) if len(prompts) == n_total else list(prompts)
    xt_vis = xt_val.float()
    pred_vis = (xd_vis - key_res.donor_mean.float()) @ key_res.R.float() * float(key_res.scale.item()) + key_res.target_mean.float()
    align_points = await asyncio.to_thread(_compute_2d_alignment_scatter, xd_vis, pred_vis, xt_vis, vis_labels)

    # Save calibrated .safetensors
    raw_out = str(pk_params.get("output_path", "./workspace/platos_keys/platos_key.safetensors")).strip()
    out_path = Path(raw_out).expanduser()
    if not out_path.is_absolute():
        out_path = (Path(__file__).resolve().parents[3] / out_path).resolve()
    if out_path.suffix != ".safetensors":
        out_path = out_path.with_suffix(".safetensors")
    await asyncio.to_thread(save_platos_key, key_res, out_path)
    from latentflow.engine.checkpoint_sync import CheckpointSyncEngine

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    use_refinement = train_visual or solver == "procrustes_pk_lora" or lora_node is not None
    pk_steps = max(1, int(pk_params.get("pk_lora_steps", 50) or 50))
    pk_lr = float(pk_params.get("pk_lora_lr", 0.0002) or 0.0002)
    total_steps = (1 + pk_steps) if use_refinement else 1
    if text_adapter or vision_adapter:
        total_steps = 1 + pk_steps * (int(text_adapter) + int(vision_adapter))

    # Emit calibration step metric (step 1)
    per_node = {
        pk_node.id: {
            "node_id": pk_node.id,
            "node_type": "platos_key",
            "title": "Plato's Key Calibrator",
            "status": "active",
            "step_ms": round(elapsed_ms, 1),
            "primary_label": "Val Cosine Sim",
            "primary_value": f"{eval_stats['cosine_sim']:.4f}",
            "details": {
                "solver": solver,
                "d_donor -> d_target": f"{x_donor.shape[1]} -> {x_target.shape[1]}",
                "val_r2": f"{eval_stats['r2']:.4f}",
                "val_mse": f"{eval_stats['mse']:.5f}",
                "scale": f"{eval_stats['scale']:.4f}",
                "samples": str(n_total),
                "saved_to": str(out_path.name),
            },
        }
    }
    step_ev = {
        "type": "step_metrics",
        "tab_id": session.tab_id,
        "run_id": session.run_id,
        "step": 1,
        "max_steps": total_steps,
        "loss": round(eval_stats["mse"], 5),
        "grad_norm": 0.0,
        "lr": 0.0,
        "psnr": round(max(0.0, eval_stats["cosine_sim"] * 40.0), 2),
        "vram_mb": int(torch.cuda.memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0,
        "step_ms": round(elapsed_ms, 1),
        "alignment_points": align_points,
        "loss_breakdown": {
            "primary": {
                "label": f"Plato's Key ({solver})",
                "color": "#f59e0b",
                "raw": round(eval_stats["mse"], 5),
                "weight": 1.0,
                "weighted": round(eval_stats["mse"], 5),
            }
        },
        "per_node": per_node,
    }
    session.metrics.append(step_ev)
    db_insert_metric(
        session.run_id,
        step=1,
        loss=round(eval_stats["mse"], 5),
        grad_norm=0.0,
        lr=0.0,
        psnr=round(max(0.0, eval_stats["cosine_sim"] * 40.0), 2),
        step_ms=round(elapsed_ms, 1),
        loss_breakdown=step_ev["loss_breakdown"],
        alignment_points=align_points,
    )
    db_update_run_progress(
        session.run_id,
        current_step=1,
        max_steps=total_steps,
        loss=round(eval_stats["mse"], 5),
        psnr=round(max(0.0, eval_stats["cosine_sim"] * 40.0), 2),
        backend_engine=f"platos_key ({solver})",
    )
    await broadcast(step_ev)
    await emit_log(
        session,
        "info",
        f"[Plato's Key] Calibrated ({solver}) in {elapsed_ms:.0f}ms | cos={eval_stats['cosine_sim']:.4f} | R²={eval_stats['r2']:.4f} | MSE={eval_stats['mse']:.5f} | saved -> {out_path}",
    )

    # Optional PK-LoRA / Visual Adapter gradient refinement
    if total_steps > 1 and variant == "linear":
        rank = int((lora_node.params if lora_node else {}).get("rank", 16))
        d_in, d_out = x_donor.shape[1], x_target.shape[1]
        base_R = key_res.R.float()
        dm = key_res.donor_mean.float()
        tm = key_res.target_mean.float()
        sc = float(key_res.scale.item())
        lora_a = torch.nn.Parameter(torch.randn(d_in, min(rank, d_in)) * 0.01)
        lora_b = torch.nn.Parameter(torch.zeros(min(rank, d_in), d_out))
        opt = torch.optim.AdamW([lora_a, lora_b], lr=pk_lr)
        completed_refinement = 0
        for st in range(2, total_steps + 1):
            if session.stop_event.is_set():
                break
            ts = time.perf_counter()
            opt.zero_grad()
            pred = (xd_fit.float() - dm) @ (base_R * sc + lora_a @ lora_b) + tm
            loss_t = torch.nn.functional.mse_loss(pred, xt_fit.float())
            loss_t.backward()
            gn = float(torch.nn.utils.clip_grad_norm_([lora_a, lora_b], 1.0).item())
            opt.step()
            completed_refinement += 1
            st_ms = (time.perf_counter() - ts) * 1000.0
            with torch.no_grad():
                pred_val_step = (xd_vis - dm) @ (base_R * sc + lora_a @ lora_b) + tm
                step_align = _compute_2d_alignment_scatter(xd_vis, pred_val_step, xt_vis, vis_labels)
            ev = dict(step_ev)
            ev["step"] = st
            ev["loss"] = round(float(loss_t.item()), 5)
            ev["grad_norm"] = round(gn, 4)
            ev["lr"] = pk_lr
            ev["step_ms"] = round(st_ms, 1)
            ev["alignment_points"] = step_align
            session.metrics.append(ev)
            db_insert_metric(session.run_id, step=st, loss=ev["loss"], grad_norm=ev["grad_norm"], lr=pk_lr, step_ms=ev["step_ms"],
                             alignment_points=step_align)
            db_update_run_progress(session.run_id, current_step=st, max_steps=total_steps, loss=ev["loss"])
            await broadcast(ev)
            await emit_log(session, "info", f"[PK-LoRA Refinement] step {st}/{total_steps} | loss={ev['loss']:.5f} | grad={gn:.4f}")

        with torch.no_grad():
            key_res.R = (base_R * sc + lora_a @ lora_b).to(key_res.R.dtype).contiguous()
            key_res.scale = torch.ones_like(key_res.scale)
            key_res.metadata["scale"] = "1.0"
            key_res.metadata["projection_refinement_steps"] = str(completed_refinement)
            key_res.metadata["projection_refinement"] = "merged_low_rank_projection"
        save_platos_key(key_res, out_path)
        await emit_log(session, "info", "[Plato's Key] Refined projection saved to the exported key.")

    if text_adapter or vision_adapter:
        from latentflow.models.common.platos_bundle import save_bundle
        rank = int((lora_node.params if lora_node else {}).get("rank", 16))
        alpha = float((lora_node.params if lora_node else {}).get("alpha", rank))
        loop = asyncio.get_running_loop()

        async def report_adapter(step, loss, offset=1, stage="Text"):
            event = {**step_ev, "step": step + offset, "max_steps": total_steps, "loss": loss, "lr": pk_lr,
                     "alignment_points": []}
            session.metrics.append(event)
            db_insert_metric(session.run_id, step=step + offset, loss=loss, grad_norm=0., lr=pk_lr, step_ms=0.)
            db_update_run_progress(session.run_id, current_step=step + offset, max_steps=total_steps, loss=loss)
            await broadcast(event)
            await emit_log(session, "info", f"[PK-LoRA {stage}] step {step}/{pk_steps} loss={loss:.5f}")

    if text_adapter:
        from latentflow.training.platos_text_adapter import text_error, train_text_adapter

        if not used_real_hf or len(prompts) != n_total:
            raise RuntimeError("PK-LoRA needs real, sentence-aligned encoder features for every prompt.")
        if donor_backend == "transformers":
            from latentflow.vlm.features import TransformersFeatures
            encoder = await asyncio.to_thread(TransformersFeatures, donor_repo, precision(donor_node), torch.device(device), donor_layers)
        else:
            encoder = await asyncio.to_thread(load_text_features, donor_repo, precision(donor_node), torch.device(device))
        try:
            held_out = (prompts[n_fit:], xt_val, donor_layers, key_res, max_tokens(donor_node))
            before = await asyncio.to_thread(text_error, encoder, *held_out) if prompts[n_fit:] else None
            pairs = await asyncio.to_thread(
                train_text_adapter, encoder, prompts[:n_fit], xt_fit, donor_layers, key_res,
                steps=pk_steps, rank=rank, alpha=alpha, learning_rate=pk_lr, max_tokens=max_tokens(donor_node),
                should_stop=session.stop_event.is_set,
                on_step=lambda step, loss: asyncio.run_coroutine_threadsafe(report_adapter(step, loss), loop).result())
            if before is not None:
                after = await asyncio.to_thread(text_error, encoder, *held_out)
                key_res.metadata.update(held_out_error_ridge=f"{before:.6f}", held_out_error_adapter=f"{after:.6f}")
                await emit_log(session, "info" if after <= before else "warning",
                               f"[PK-LoRA Text] Held-out prompts: error {before:.5f} with the ridge key, {after:.5f} with the adapter"
                               + ("." if after <= before else " (worse: use more prompts or steps, or export the linear key)."))
        finally:
            del encoder
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        pairs = {}

    if text_adapter or vision_adapter:
        key_res.metadata["variant"] = variant
        bundle_options = {}
        if vision_adapter:
            from latentflow.training.platos_vision_calibration import calibrate_vision

            vision_target_backend = (
                await asyncio.to_thread(resolve_feature_backend, target_repo)
                if target_backend == "precomputed" else target_backend
            )
            vision_offset = 1 + (pk_steps if text_adapter else 0)
            vision_key, vision_pairs = await asyncio.to_thread(
                calibrate_vision, donor_repo, target_repo, vision_folder, torch.device(device),
                steps=pk_steps, rank=rank, alpha=alpha, learning_rate=pk_lr,
                donor_backend=donor_backend, target_backend=vision_target_backend,
                should_stop=session.stop_event.is_set,
                on_step=lambda step, loss: asyncio.run_coroutine_threadsafe(
                    report_adapter(step, loss, vision_offset, "Vision"), loop).result())
            bundle_options = dict(vision_key=vision_key, vision_pairs=vision_pairs, vision_rank=rank, vision_alpha=alpha)
            await emit_log(session, "info", f"[PK-LoRA Vision] Trained {len(vision_pairs)} vision adapter modules.")
            vision_stats = vision_key.metadata
            await emit_log(session, "info", f"[PK-LoRA Vision] {stats['vision_validation_images']} held-out images | "
                           f"MSE {float(vision_stats['vision_validation_mse_linear']):.5f} linear, "
                           f"{float(vision_stats['vision_validation_mse_adapter']):.5f} with adapter | "
                           f"cos={float(vision_stats['vision_validation_cosine_adapter']):.4f}")
        await asyncio.to_thread(save_bundle, key_res, out_path, text_pairs=pairs, text_rank=rank, text_alpha=alpha,
                                **bundle_options)
        await emit_log(session, "info", f"[Plato's Key] Adapter bundle exported to {out_path}.")
    await CheckpointSyncEngine(plan, session, emit_log).sync_checkpoint(out_path, is_final=True)
    return True
