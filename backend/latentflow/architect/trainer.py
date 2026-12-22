"""From-scratch pure-PyTorch trainer for any CompiledArchitecture (DiT, Video DiT, MMDiT, LLM, MoE, UNet, VAE)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import torch
import numpy as np
from PIL import Image

from latentflow.training.corpus import Windows

try:
    import torchvision.transforms.functional as TF
except ImportError:
    class _TFFallback:
        @staticmethod
        def to_pil_image(t: torch.Tensor) -> Image.Image:
            arr = (t.detach().float().cpu().clamp(0, 1) * 255.0).round().to(torch.uint8)
            if arr.ndim == 3:
                arr = arr.permute(1, 2, 0)
            return Image.fromarray(arr.numpy())

        @staticmethod
        def to_tensor(im: Image.Image) -> torch.Tensor:
            arr = np.array(im, dtype=np.float32) / 255.0
            if arr.ndim == 2:
                arr = arr[:, :, None]
            return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    TF = _TFFallback()

from .codegen import export_standalone_model
from .modules import CompiledArchitecture


def render_sample_preview(sample: dict[str, torch.Tensor], out_path: str | Path) -> Path:
    """Render any sampled tensor (image, video frame strip, audio spectrogram, or Omni AV) to a clean preview PNG."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if "video" in sample:
        v = sample["video"][0].detach().float().cpu()  # [C, T, H, W]
        # Take up to 4 evenly spaced frames, project first 3 channels to RGB
        T = v.shape[1]
        idxs = [min(T - 1, int(i * T / min(4, T))) for i in range(min(4, T))]
        frames = []
        for idx in idxs:
            fr = v[:3, idx] if v.shape[0] >= 3 else v[:1, idx].repeat(3, 1, 1)
            fr = (fr - fr.min()) / (fr.max() - fr.min()).clamp(min=1e-5)
            frames.append(fr)
        strip = torch.cat(frames, dim=2)  # [3, H, W*N]
        if "audio" in sample:
            # Append audio spectrogram bar along the bottom for Omni AV!
            a = sample["audio"][0].detach().float().cpu()  # [C_a, L]
            a = (a - a.min()) / (a.max() - a.min()).clamp(min=1e-5)
            a_img = torch.nn.functional.interpolate(a[None, None, :, :], size=(max(16, strip.shape[1] // 3), strip.shape[2]), mode="bilinear", align_corners=False)[0, 0]
            a_rgb = torch.stack([a_img * 0.2, a_img * 0.85, a_img], dim=0)
            strip = torch.cat([strip, a_rgb], dim=1)
        im = TF.to_pil_image(strip.clamp(0, 1))
        im = im.resize((max(256, im.width * 4), max(128, im.height * 4)), Image.NEAREST)
        im.save(out)
        return out
    if "audio" in sample:
        a = sample["audio"][0].detach().float().cpu()  # [C_a, L]
        a = (a - a.min()) / (a.max() - a.min()).clamp(min=1e-5)
        a_rgb = torch.stack([a * 0.2, a * 0.85, a], dim=0)
        im = TF.to_pil_image(a_rgb.clamp(0, 1)).resize((512, 192), Image.NEAREST)
        im.save(out)
        return out
    if "image" in sample:
        img = sample["image"][0].detach().float().cpu()  # [C, H, W]
        rgb = img[:3] if img.shape[0] >= 3 else img[:1].repeat(3, 1, 1)
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min()).clamp(min=1e-5)
        im = TF.to_pil_image(rgb.clamp(0, 1)).resize((256, 256), Image.NEAREST)
        im.save(out)
        return out
    # LLM token bar preview
    toks = sample.get("tokens", torch.zeros(1, 16))[0].detach().float().cpu()
    norm_t = (toks % 256.0) / 255.0
    grid = norm_t[None, None, :].repeat(3, 64, 1)
    im = TF.to_pil_image(grid.clamp(0, 1)).resize((384, 96), Image.NEAREST)
    im.save(out)
    return out


def _synthetic_batch(model: CompiledArchitecture, batch_size: int, device: torch.device, dtype: torch.dtype):
    """Generate a deterministic structured synthetic batch matching the model's exact input spec."""
    bp = model.blueprint
    stem = bp.stem
    if bp.modality == "llm":
        seq_len = min(128, max(16, stem.max_seq_len // 16))
        x = torch.randint(0, max(16, stem.vocab_size), (batch_size, seq_len), device=device, dtype=torch.long)
        return x, None, None, None
    if bp.modality == "audio_dit":
        x = torch.randn(batch_size, stem.in_channels, stem.sample_audio_len, device=device, dtype=dtype)
        cond = torch.randn(batch_size, 8, stem.cond_dim, device=device, dtype=dtype) if stem.cond_dim > 0 else None
        return x, cond, None, None
    if bp.modality in ("video_dit", "omni_av_dit"):
        x = torch.randn(
            batch_size, stem.in_channels, max(1, stem.sample_frames), stem.sample_height, stem.sample_width,
            device=device, dtype=dtype,
        )
        cond = torch.randn(batch_size, 8, stem.cond_dim, device=device, dtype=dtype) if stem.cond_dim > 0 else None
        guide = torch.randn(batch_size, stem.guide_channels, max(1, stem.sample_frames), stem.sample_height, stem.sample_width, device=device, dtype=dtype) if stem.guide_channels > 0 else None
        audio = torch.randn(batch_size, stem.audio_channels, stem.sample_audio_len, device=device, dtype=dtype) if bp.modality == "omni_av_dit" else None
        return x, cond, guide, audio
    # image_dit / unet / vae
    x = torch.randn(batch_size, stem.in_channels, stem.sample_height, stem.sample_width, device=device, dtype=dtype)
    cond = torch.randn(batch_size, 8, stem.cond_dim, device=device, dtype=dtype) if stem.cond_dim > 0 else None
    guide = torch.randn(batch_size, stem.guide_channels, stem.sample_height, stem.sample_width, device=device, dtype=dtype) if stem.guide_channels > 0 else None
    return x, cond, guide, None


def _dataset_batch(
    model: CompiledArchitecture,
    items: list[Any],
    step: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
):
    """Build a real batch from LatentFlow Dataset items (images/text) adapted to the blueprint's input shape."""
    bp = model.blueprint
    stem = bp.stem
    chosen = [items[(step * batch_size + i) % len(items)] for i in range(batch_size)]

    if bp.modality == "llm":
        seq_len = min(128, max(16, stem.max_seq_len // 16))
        rows = []
        for it in chosen:
            txt = (getattr(it, "caption", None) or getattr(it, "text", None) or str(getattr(it, "path", "hello")))
            raw = list(txt.encode("utf-8"))[:seq_len]
            if len(raw) < seq_len:
                raw = raw + [0] * (seq_len - len(raw))
            rows.append([b % max(16, stem.vocab_size) for b in raw])
        return torch.tensor(rows, device=device, dtype=torch.long), None, None, None

    if bp.modality == "audio_dit":
        x = torch.randn(batch_size, stem.in_channels, stem.sample_audio_len, device=device, dtype=dtype)
        cond = torch.randn(batch_size, 8, stem.cond_dim, device=device, dtype=dtype) if stem.cond_dim > 0 else None
        return x, cond, None, None

    # Continuous visual tensor from image files (+ optional guide image for Head Swap / Edit!)
    imgs, guides = [], []
    H, W = stem.sample_height, stem.sample_width
    for it in chosen:
        p = getattr(it, "path", None)
        if p is not None and Path(p).is_file():
            with Image.open(p) as im:
                t = TF.to_tensor(im.convert("RGB").resize((W, H))) * 2.0 - 1.0  # [3, H, W]
        else:
            t = torch.randn(3, H, W)
        c_t = t[:stem.in_channels] if stem.in_channels <= 3 else t.repeat((stem.in_channels + 2) // 3, 1, 1)[:stem.in_channels]
        imgs.append(c_t)
        if stem.guide_channels > 0:
            gp = getattr(it, "guide_path", None)
            if gp is not None and Path(gp).is_file():
                with Image.open(gp) as gim:
                    gt = TF.to_tensor(gim.convert("RGB").resize((W, H))) * 2.0 - 1.0
            else:
                gt = t
            gc_t = gt[:stem.guide_channels] if stem.guide_channels <= 3 else gt.repeat((stem.guide_channels + 2) // 3, 1, 1)[:stem.guide_channels]
            guides.append(gc_t)
    x = torch.stack(imgs, dim=0).to(device=device, dtype=dtype)
    guide = torch.stack(guides, dim=0).to(device=device, dtype=dtype) if guides else None
    if bp.modality in ("video_dit", "omni_av_dit"):
        x = x.unsqueeze(2).repeat(1, 1, max(1, stem.sample_frames), 1, 1)
        if guide is not None:
            guide = guide.unsqueeze(2).repeat(1, 1, max(1, stem.sample_frames), 1, 1)
    cond = torch.randn(batch_size, 8, stem.cond_dim, device=device, dtype=dtype) if stem.cond_dim > 0 else None
    audio = torch.randn(batch_size, stem.audio_channels, stem.sample_audio_len, device=device, dtype=dtype) if bp.modality == "omni_av_dit" else None
    return x, cond, guide, audio


def _extract_tensor(obj: Any, keys: tuple[str, ...]) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj
    tensors = getattr(obj, "tensors", None)
    if isinstance(tensors, dict):
        for k in keys:
            if k in tensors and isinstance(tensors[k], torch.Tensor):
                return tensors[k]
    data = getattr(obj, "data", None)
    if isinstance(data, torch.Tensor):
        return data
    return None


def _encoded_latent_batch(
    model: CompiledArchitecture,
    latents: list[Any],
    conditioning: list[Any] | None,
    guides: list[Any] | None,
    step: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
):
    """Build a training batch from real LatentFlow VAE Encoder (Encoded.tensors['latent'/'guide_latent']) & Text Encoder outputs."""
    bp = model.blueprint
    stem = bp.stem
    xs, cs, gs = [], [], []
    for i in range(batch_size):
        idx = (step * batch_size + i) % len(latents)
        sample_obj = latents[idx]
        lt = _extract_tensor(sample_obj, ("latent", "target", "x"))
        if lt is None:
            lt = torch.as_tensor(sample_obj)
        if lt.ndim == 4 and lt.shape[0] == 1:
            lt = lt[0]
        elif lt.ndim == 5 and lt.shape[0] == 1:
            lt = lt[0]
        if lt.ndim == 3:
            if lt.shape[1] != stem.sample_height or lt.shape[2] != stem.sample_width:
                lt = torch.nn.functional.interpolate(lt[None].float(), size=(stem.sample_height, stem.sample_width), mode="bilinear", align_corners=False)[0]
            if lt.shape[0] != stem.in_channels:
                reps = (stem.in_channels + lt.shape[0] - 1) // lt.shape[0]
                lt = lt.repeat(reps, 1, 1)[:stem.in_channels]
        xs.append(lt)

        if conditioning and stem.cond_dim > 0:
            c_obj = conditioning[idx % len(conditioning)]
            ct = _extract_tensor(c_obj, ("embeds", "conditioning", "prompt_embeds"))
            if ct is None:
                ct = torch.as_tensor(c_obj)
            if ct.ndim == 3 and ct.shape[0] == 1:
                ct = ct[0]
            if ct.ndim == 1:
                ct = ct[None, :]
            if ct.shape[-1] != stem.cond_dim:
                if ct.shape[-1] > stem.cond_dim:
                    ct = ct[..., :stem.cond_dim]
                else:
                    ct = torch.nn.functional.pad(ct, (0, stem.cond_dim - ct.shape[-1]))
            cs.append(ct[:32])
        elif stem.cond_dim > 0:
            # Support in-context 2nd reference image (e.g. reference_body for Body Swap!)
            rt = _extract_tensor(sample_obj, ("ref_latent",))
            if rt is not None:
                if rt.ndim == 4 and rt.shape[0] == 1:
                    rt = rt[0]
                if rt.ndim == 3:
                    if rt.shape[1] != stem.sample_height or rt.shape[2] != stem.sample_width:
                        rt = torch.nn.functional.interpolate(rt[None].float(), size=(stem.sample_height, stem.sample_width), mode="bilinear", align_corners=False)[0]
                    p = max(1, stem.patch_size)
                    C_r, H_r, W_r = rt.shape
                    gh, gw = H_r // p, W_r // p
                    tok = rt[:, :gh * p, :gw * p].view(C_r, gh, p, gw, p).permute(1, 3, 0, 2, 4).contiguous().view(gh * gw, C_r * p * p)
                    if tok.shape[-1] > stem.cond_dim:
                        tok = tok[..., :stem.cond_dim]
                    elif tok.shape[-1] < stem.cond_dim:
                        tok = torch.nn.functional.pad(tok, (0, stem.cond_dim - tok.shape[-1]))
                    cs.append(tok)

        if stem.guide_channels > 0:
            # Prefer paired guide_latent bundled directly inside VAE Encoder's Encoded object!
            gt = _extract_tensor(sample_obj, ("guide_latent",))
            if gt is None and guides:
                g_obj = guides[idx % len(guides)]
                gt = _extract_tensor(g_obj, ("guide_latent", "latent"))
            if gt is not None:
                if gt.ndim == 4 and gt.shape[0] == 1:
                    gt = gt[0]
                if gt.ndim == 3:
                    if gt.shape[1] != stem.sample_height or gt.shape[2] != stem.sample_width:
                        gt = torch.nn.functional.interpolate(gt[None].float(), size=(stem.sample_height, stem.sample_width), mode="bilinear", align_corners=False)[0]
                    if gt.shape[0] != stem.guide_channels:
                        reps = (stem.guide_channels + gt.shape[0] - 1) // gt.shape[0]
                        gt = gt.repeat(reps, 1, 1)[:stem.guide_channels]
                gs.append(gt)

    x = torch.stack(xs, dim=0).to(device=device, dtype=dtype)
    if bp.modality in ("video_dit", "omni_av_dit") and x.ndim == 4:
        x = x.unsqueeze(2).repeat(1, 1, max(1, stem.sample_frames), 1, 1)
    cond = None
    if cs:
        max_s = max(c.shape[0] for c in cs)
        padded = [torch.nn.functional.pad(c, (0, 0, 0, max_s - c.shape[0])) for c in cs]
        cond = torch.stack(padded, dim=0).to(device=device, dtype=dtype)
    elif stem.cond_dim > 0:
        cond = torch.randn(batch_size, 8, stem.cond_dim, device=device, dtype=dtype)
    guide = torch.stack(gs, dim=0).to(device=device, dtype=dtype) if len(gs) == batch_size else None
    audio = torch.randn(batch_size, stem.audio_channels, stem.sample_audio_len, device=device, dtype=dtype) if bp.modality == "omni_av_dit" else None
    return x, cond, guide, audio


def encode_validation_refs(
    model: CompiledArchitecture,
    ref_paths: list[str | Path],
    device: torch.device,
    vae_path: Path | None = None,
    size_mode: str = "match_ref_1",
    custom_width: int = 1024,
    custom_height: int = 1024,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Encode 1 or more user-selected reference images into (guide, cond) tensors for validation sampling.

    - Preserves aspect ratio of Ref #1 (`match_ref_1`), Ref #2 (`match_ref_2`), or uses `custom` / `model_default`!
    - ref[0] → spatially-aligned `guide` tensor [1, guide_channels, H, W] (when guide_channels > 0)
    - ref[1:] → in-context patchified `cond` tokens [1, S, cond_dim] (when cond_dim > 0)
    """
    from PIL import Image

    valid = [Path(p) for p in ref_paths if p and Path(p).is_file()]
    if not valid:
        return None, None

    stem = model.blueprint.stem
    p_sz = max(1, int(stem.patch_size))
    use_vae = vae_path is not None and vae_path.is_file() and stem.in_channels == 16
    vae_scale = 8 if use_vae else 1
    snap_px = vae_scale * p_sz
    budget_px = max(256 * 256, (int(stem.sample_width) * vae_scale) * (int(stem.sample_height) * vae_scale))

    def _snap(val: float) -> int:
        return max(snap_px * 2, int(round(val / snap_px)) * snap_px)

    if size_mode == "custom":
        img_w, img_h = _snap(custom_width), _snap(custom_height)
    elif size_mode in ("match_ref_1", "match_ref_2"):
        ref_idx = 1 if (size_mode == "match_ref_2" and len(valid) > 1) else 0
        with Image.open(valid[ref_idx]) as probe:
            rw, rh = probe.size
        aspect = max(0.25, min(4.0, rw / max(1, rh)))
        target_h = math.sqrt(budget_px / aspect)
        target_w = target_h * aspect
        img_w, img_h = _snap(target_w), _snap(target_h)
    else:
        img_h, img_w = int(stem.sample_height) * vae_scale, int(stem.sample_width) * vae_scale

    lat_h, lat_w = max(p_sz, img_h // vae_scale), max(p_sz, img_w // vae_scale)

    vae = None
    if use_vae:
        from safetensors.torch import load_file
        from latentflow.models.z_image.autoencoder import Flux1AutoEncoder

        vae = Flux1AutoEncoder()
        vae.load_state_dict(load_file(str(vae_path)), strict=False)
        vae = vae.to(device=device, dtype=torch.bfloat16).eval()

    encoded: list[torch.Tensor] = []
    with torch.no_grad():
        for rp in valid:
            with Image.open(rp) as im:
                rgb = im.convert("RGB").resize((img_w, img_h), Image.BICUBIC)
            t = (TF.to_tensor(rgb).unsqueeze(0) * 2.0 - 1.0).to(device=device)
            if vae is not None:
                z = vae.encode(t.to(dtype=torch.bfloat16)).float()
            else:
                z = t.float()
            encoded.append(z)

    if vae is not None:
        del vae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    guide_t: torch.Tensor | None = None
    cond_tokens: list[torch.Tensor] = []

    if stem.guide_channels > 0 and encoded:
        g = encoded[0]
        if g.shape[2] != lat_h or g.shape[3] != lat_w:
            g = torch.nn.functional.interpolate(g, size=(lat_h, lat_w), mode="bilinear", align_corners=False)
        if g.shape[1] > stem.guide_channels:
            g = g[:, : stem.guide_channels]
        elif g.shape[1] < stem.guide_channels:
            reps = (stem.guide_channels + g.shape[1] - 1) // g.shape[1]
            g = g.repeat(1, reps, 1, 1)[:, : stem.guide_channels]
        guide_t = g

    cond_sources = encoded[1:] if stem.guide_channels > 0 else encoded
    if stem.cond_dim > 0 and cond_sources:
        p = max(1, int(stem.patch_size))
        for rt in cond_sources:
            if rt.shape[2] != lat_h or rt.shape[3] != lat_w:
                rt = torch.nn.functional.interpolate(rt, size=(lat_h, lat_w), mode="bilinear", align_corners=False)
            c, hh, ww = rt.shape[1], (rt.shape[2] // p) * p, (rt.shape[3] // p) * p
            if hh > 0 and ww > 0:
                tok = rt[0, :, :hh, :ww].unfold(1, p, p).unfold(2, p, p)
                tok = tok.permute(1, 2, 0, 3, 4).reshape(-1, c * p * p)
                if tok.shape[1] > stem.cond_dim:
                    tok = tok[:, : stem.cond_dim]
                elif tok.shape[1] < stem.cond_dim:
                    tok = torch.nn.functional.pad(tok, (0, stem.cond_dim - tok.shape[1]))
                cond_tokens.append(tok.unsqueeze(0))

    cond_t = torch.cat(cond_tokens, dim=1) if cond_tokens else None
    return guide_t, cond_t


def _decode_latent_with_flux1_vae(latent: torch.Tensor, vae_path: Path, out_path: Path) -> Path:
    """Decode a 16ch FLUX.1 latent tensor [1, 16, H, W] to crisp RGB PNG using LatentFlow's pure-PyTorch Flux1AutoEncoder."""
    from safetensors.torch import load_file
    from latentflow.models.z_image.autoencoder import Flux1AutoEncoder

    dev = latent.device
    vae = Flux1AutoEncoder()
    vae.load_state_dict(load_file(str(vae_path)), strict=False)
    vae = vae.to(device=dev, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        rgb = vae.decode(latent.to(device=dev, dtype=torch.bfloat16))[0].float().cpu().clamp(-1.0, 1.0) * 0.5 + 0.5
    out_path.parent.mkdir(parents=True, exist_ok=True)
    TF.to_pil_image(rgb).save(out_path)
    del vae
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out_path


def train_from_scratch(
    model: CompiledArchitecture,
    output_dir: str | Path,
    *,
    dataset_items: list[Any] | Windows | None = None,
    latents: list[Any] | None = None,
    conditioning: list[Any] | None = None,
    guides: list[Any] | None = None,
    steps: int = 50,
    batch_size: int = 2,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    optimizer_type: str = "AdamW",
    distributed_strategy: str = "single",
    num_gpus: int = 1,
    precision: str = "bf16",
    grad_checkpointing: bool = False,
    ema_decay: float = 0.995,
    cond_dropout: float = 0.10,
    cfg_scale: float = 3.5,
    sample_every: int = 0,
    sample_steps: int = 20,
    save_every: int = 0,
    keep_last_checkpoints: int = 3,
    save_optimizer_state: bool = False,
    resume_from: str | Path | None = None,
    decode_vae_path: str | Path | None = None,
    validation_samples: list[dict[str, Any]] | None = None,
    device_str: str = "auto",
    track_block_grads: bool = True,
    on_step: Callable[[int, int, float, float], None] | None = None,
    on_metrics: Callable[[dict[str, Any]], None] | None = None,
    on_sample: Callable[[int, Path], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
    on_checkpoint: Callable[[int, Path, bool], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    should_save_now: Callable[[], bool] | None = None,
    clear_save_now: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Train ANY CompiledArchitecture from scratch with Multi-Optimizer (AdamW/Muon/CAME/Lion/Automagic) & Multi-GPU."""
    import copy
    import random as _rnd
    from latentflow.engine.optimizers import build_optimizer

    if isinstance(dataset_items, Windows):
        dataset_items.check(model)
        model.tokenizer = dataset_items.tokenizer
        if latents:
            raise ValueError("Choose token windows or latent inputs")
    if device_str == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    use_amp = device.type == "cuda" and precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if precision == "bf16" else (torch.float16 if precision == "fp16" else torch.float32)
    input_dtype = amp_dtype if use_amp else torch.float32

    avail_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    active_gpus = min(max(1, int(num_gpus)), avail_gpus) if avail_gpus > 0 else 0
    resolved_dist = "single"

    model = model.to(device=device, dtype=torch.float32)
    model.grad_checkpointing = bool(grad_checkpointing)

    if distributed_strategy == "block_parallel" and active_gpus > 1:
        gpu_list = [torch.device(f"cuda:{i}") for i in range(active_gpus)]
        model.distribute_block_parallel(gpu_list)
        resolved_dist = f"block_parallel ({active_gpus} GPUs)"
    elif distributed_strategy == "data_parallel" and active_gpus > 1:
        resolved_dist = f"data_parallel ({active_gpus} GPUs)"

    model.train()

    ema_model: CompiledArchitecture | None = None
    if float(ema_decay) > 0.0 and distributed_strategy != "block_parallel":
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("All layers in this architecture are marked frozen=True! Unfreeze at least one stem, stack, or head to train.")

    if optimizer_type == "AdamW":
        optimizer, opt_label = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay), "AdamW"
    else:
        optimizer, opt_label = build_optimizer(
            trainable_params,
            {"optimizer_type": optimizer_type, "learning_rate": lr, "weight_decay": weight_decay},
        )
    warmup = min(max(1, steps // 20), 200)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return (s + 1) / max(1, warmup)
        prog = (s - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_step = 0
    if resume_from and Path(resume_from).is_file():
        ckpt_state = torch.load(str(resume_from), map_location="cpu", weights_only=False)
        if "model_state_dict" in ckpt_state:
            model.load_state_dict(ckpt_state["model_state_dict"], strict=False)
        if ema_model is not None and "ema_state_dict" in ckpt_state and ckpt_state["ema_state_dict"] is not None:
            ema_model.load_state_dict(ckpt_state["ema_state_dict"], strict=False)
        if "optimizer_state_dict" in ckpt_state:
            try:
                optimizer.load_state_dict(ckpt_state["optimizer_state_dict"])
            except Exception:
                pass
        if "scheduler_state_dict" in ckpt_state:
            try:
                scheduler.load_state_dict(ckpt_state["scheduler_state_dict"])
            except Exception:
                pass
        start_step = int(ckpt_state.get("step", 0))

    losses: list[float] = []
    sample_paths: list[str] = []
    t0 = time.perf_counter()
    completed = start_step
    out_root = Path(output_dir)
    vae_p = Path(decode_vae_path) if decode_vae_path and Path(decode_vae_path).is_file() else None
    rng_drop = _rnd.Random(42)

    # Pre-encode user-configured validation samples (e.g. 2 refs: guide + reference_body) if provided,
    # otherwise fall back to dataset item #0 so periodic samples are always apples-to-apples across epochs!
    prepared_val_samples: list[tuple[str, torch.Tensor | None, torch.Tensor | None, list[str]]] = []
    if validation_samples:
        for idx, vs in enumerate(validation_samples):
            refs = vs.get("refs") if isinstance(vs, dict) else None
            prompt_txt = str(vs.get("prompt") or f"Sample #{idx + 1}") if isinstance(vs, dict) else f"Sample #{idx + 1}"
            if refs:
                vg, vc = encode_validation_refs(
                    model,
                    refs,
                    device,
                    vae_p,
                    size_mode=str(vs.get("size_mode") or "match_ref_1"),
                    custom_width=int(vs.get("custom_width") or 1024),
                    custom_height=int(vs.get("custom_height") or 1024),
                )
                if vg is not None or vc is not None:
                    prepared_val_samples.append((prompt_txt, vc, vg, [str(r) for r in refs]))
    if not prepared_val_samples:
        fixed_cond, fixed_guide = None, None
        fallback_refs: list[str] = []
        if latents:
            _, fixed_cond, fixed_guide, _ = _encoded_latent_batch(model, latents, conditioning, guides, 0, 1, device, torch.float32)
            item0 = getattr(latents[0], "item", None)
            if item0 is not None and getattr(item0, "references", None):
                fallback_refs = [str(rp) for rp in item0.references]
        prepared_val_samples.append((model.blueprint.name, fixed_cond, fixed_guide, fallback_refs))

    for step in range(start_step + 1, steps + 1):
        if should_stop and should_stop():
            break
        step_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if latents:
            x, cond, guide, audio = _encoded_latent_batch(model, latents, conditioning, guides, step - 1, batch_size, device, input_dtype)
        elif isinstance(dataset_items, Windows):
            x = dataset_items.batch(step - 1, batch_size, device)
            cond = guide = audio = None
        elif dataset_items:
            x, cond, guide, audio = _dataset_batch(model, dataset_items, step - 1, batch_size, device, input_dtype)
        else:
            x, cond, guide, audio = _synthetic_batch(model, batch_size, device, input_dtype)

        # Classifier-Free Guidance conditioning dropout during training
        if float(cond_dropout) > 0.0 and rng_drop.random() < float(cond_dropout):
            if cond is not None:
                cond = torch.zeros_like(cond)
            if guide is not None:
                guide = torch.zeros_like(guide)

        # Difference-aware loss weighting for 2-ref Edit / Swap (guide + cond) so the model cannot cheat by copying Ref #1!
        diff_w = 6.0 if (guide is not None and cond is not None) else 0.0
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss = model.compute_loss(x, cond=cond, guide=guide, audio=audio, guide_diff_weight=diff_w)

        loss.backward()

        # Per-block L2 gradient norms for Telemetry Dock "Blocks" heatmap
        block_grads: list[float] | None = None
        if track_block_grads and hasattr(model, "stacks"):
            bg: list[float] = []
            for stack in model.stacks:
                for blk in stack:
                    sq = 0.0
                    for p in blk.parameters():
                        if p.grad is not None:
                            sq += float(p.grad.detach().float().pow(2).sum().item())
                    bg.append(round(math.sqrt(sq), 6))
            if bg:
                block_grads = bg

        grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        grad_norm = float(grad_norm_t.detach().cpu().item()) if isinstance(grad_norm_t, torch.Tensor) else float(grad_norm_t)
        if not math.isfinite(grad_norm):
            grad_norm = 0.0

        optimizer.step()
        scheduler.step()

        if ema_model is not None:
            cur_decay = min(float(ema_decay), (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.mul_(cur_decay).add_(p, alpha=1.0 - cur_decay)

        step_ms = (time.perf_counter() - step_t0) * 1000.0
        loss_val = float(loss.detach().cpu().item())
        cur_lr = float(scheduler.get_last_lr()[0])
        psnr = float(-10.0 * math.log10(max(loss_val, 1e-8)))
        if device.type == "cuda":
            bdevs = getattr(model, "_block_devices", None)
            if bdevs:
                vram_mb = max(int(torch.cuda.max_memory_allocated(d) / 1024**2) for d in bdevs)
            else:
                vram_mb = int(torch.cuda.max_memory_allocated(device) / 1024**2)
        else:
            vram_mb = 0

        losses.append(loss_val)
        completed = step
        if on_step:
            on_step(step, steps, loss_val, cur_lr)
        if on_metrics:
            cur_sample_name = None
            cur_sample_path = None
            src_pool = latents or dataset_items
            if src_pool:
                rec = src_pool[((step - 1) * batch_size) % len(src_pool)]
                it = getattr(rec, "item", rec)
                it_p = getattr(it, "path", None)
                if it_p is not None:
                    cur_sample_path = str(it_p)
                    cur_sample_name = Path(it_p).name
            on_metrics({
                "step": step,
                "max_steps": steps,
                "loss": round(loss_val, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": cur_lr,
                "psnr": round(psnr, 2),
                "vram_mb": vram_mb,
                "step_ms": round(step_ms, 1),
                "block_grads": block_grads,
                "sample_name": cur_sample_name,
                "sample_path": cur_sample_path,
                "optimizer": opt_label,
                "distributed": resolved_dist,
            })

        if sample_every > 0 and (step % sample_every == 0 or step == steps):
            eval_m = ema_model if ema_model is not None else model
            for s_idx, (s_label, s_cond, s_guide, s_refs) in enumerate(prepared_val_samples):
                if on_stage:
                    on_stage("sampling")
                samp = eval_m.sample_euler(
                    batch_size=1,
                    steps=sample_steps,
                    cond=s_cond,
                    guide=s_guide,
                    seed=42 + s_idx,
                    cfg_scale=cfg_scale if float(cond_dropout) > 0.0 else 1.0,
                )
                suffix = f"_{s_idx}" if len(prepared_val_samples) > 1 else ""
                sp_target = out_root / "samples" / f"step_{step:06d}{suffix}.png"
                if on_stage:
                    on_stage("decoding")
                if vae_p is not None and "image" in samp and samp["image"].shape[1] == 16:
                    sp = _decode_latent_with_flux1_vae(samp["image"], vae_p, sp_target)
                else:
                    sp = render_sample_preview(samp, sp_target)
                sample_paths.append(str(sp))
                if on_sample:
                    try:
                        on_sample(step, sp, s_refs, s_label)  # type: ignore[call-arg]
                    except TypeError:
                        on_sample(step, sp)
            if on_stage:
                on_stage("training")
            model.train()

        manual_save = bool(should_save_now and should_save_now())
        scheduled_save = bool(save_every > 0 and step < steps and step % save_every == 0)
        if manual_save or scheduled_save:
            import shutil as _shutil

            if manual_save and clear_save_now:
                clear_save_now()
            if on_stage:
                on_stage("checkpoint")
            eval_m = ema_model if ema_model is not None else model
            ckpt_dir = out_root / f"checkpoint_step_{step:06d}"
            export_standalone_model(
                eval_m,
                ckpt_dir,
                dtype=precision if precision in ("bf16", "fp16", "fp32") else "bf16",
                extra_metadata={"lf_trained_steps": str(step), "lf_loss": f"{loss_val:.5f}"},
            )
            if save_optimizer_state:
                state_tmp = out_root / "latest_training_state.pt.tmp"
                state_dst = out_root / "latest_training_state.pt"
                torch.save(
                    {
                        "step": step,
                        "optimizer_type": opt_label,
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "ema_state_dict": (
                            {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
                            if ema_model is not None
                            else None
                        ),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                    },
                    state_tmp,
                )
                state_tmp.replace(state_dst)
            if int(keep_last_checkpoints) > 0:
                existing_ckpts = sorted(
                    [d for d in out_root.glob("checkpoint_step_*") if d.is_dir()],
                    key=lambda d: d.name,
                )
                for old_dir in existing_ckpts[: -int(keep_last_checkpoints)]:
                    _shutil.rmtree(old_dir, ignore_errors=True)
            if on_checkpoint:
                on_checkpoint(step, ckpt_dir / "model.safetensors", manual_save)
            if on_stage:
                on_stage("training")

    elapsed = round(time.perf_counter() - t0, 2)
    final_m = ema_model if ema_model is not None else model
    # Copy EMA weights back into model so downstream nodes (arch_sample / arch_export) immediately use EMA!
    if ema_model is not None:
        with torch.no_grad():
            for p, ep in zip(model.parameters(), ema_model.parameters()):
                p.copy_(ep)
    model.eval()
    export_info = export_standalone_model(
        final_m,
        out_root,
        dtype=precision if precision in ("bf16", "fp16", "fp32") else "bf16",
        extra_metadata={
            "lf_trained_steps": str(completed),
            "lf_initial_loss": f"{losses[0]:.5f}" if losses else "0",
            "lf_final_loss": f"{losses[-1]:.5f}" if losses else "0",
        },
    )
    data_mode = "latents" if latents else ("dataset" if dataset_items else "synthetic")
    return {
        "steps_completed": completed,
        "initial_loss": round(losses[0], 5) if losses else 0.0,
        "final_loss": round(losses[-1], 5) if losses else 0.0,
        "elapsed_s": elapsed,
        "device": str(device),
        "optimizer": opt_label,
        "distributed": resolved_dist,
        "data_mode": data_mode,
        "samples": sample_paths,
        **export_info,
    }
