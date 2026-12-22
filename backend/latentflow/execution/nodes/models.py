"""Model nodes executed for real: VAE, text encoder, latent cache, backbone and sampler."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Callable

from latentflow.core.arch_specs import TEXT_ENCODER_SPECS, VAE_SPECS, resolve_dit_spec
from latentflow.core.compiler import is_sampler_backbone, uses_local_transformer_file
from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item, plan_buckets
from latentflow.execution.core import Encoded, ExecutionContext, NodeResult, executor, image_data_url, in_thread, stream
from latentflow.execution.gallery import gallery_entry
from latentflow.models.common.text_encoder_source import training_text_encoder_params, with_local_text_encoder
from latentflow.models.common.vae_source import with_local_vae
from latentflow.training.backends import FAMILIES, create_backend

MAX_ITEMS = 2000


PRESETS = {"vae_type": VAE_SPECS, "encoder_arch": TEXT_ENCODER_SPECS}


def _family(node: GraphNode, param: str) -> str:
    value = str(node.params.get(param, ""))
    spec = resolve_dit_spec(value) if param == "architecture" else PRESETS[param].get(value)
    family = spec["family"] if spec else value
    if family not in FAMILIES and spec:
        for arch in spec.get("compatible_with", ()):
            arch_spec = resolve_dit_spec(arch)
            if arch_spec and arch_spec["family"] in FAMILIES:
                family = arch_spec["family"]
                break
    if family not in FAMILIES:
        raise RuntimeError(f"{node.type}: '{value}' is not implemented yet. Real execution supports: {', '.join(FAMILIES)}.")
    return family


def _free(backend: Any) -> None:
    import torch

    backend.vae = backend.text_encoder = backend.transformer = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _bucketed(items: list[Item]) -> list[Item]:
    missing = [i for i in items if i.bucket is None]
    planned, _ = plan_buckets(missing, {"target_resolutions": "1024", "bucket_step": "16", "no_upscale": True})
    sizes = {i.path: i.bucket for i in planned}
    return [i if i.bucket else Item(**{**i.__dict__, "bucket": sizes[i.path]}) for i in items if i.bucket or i.path in sizes]


async def _encode_each(node: GraphNode, ctx: ExecutionContext, family: str, items: list[Item], load: Callable,
                       encode: Callable) -> list[Encoded]:
    # the model node, when the graph has one, decides which size of encoder belongs to it
    dit = next((n for n in ctx.plan.nodes_by_id.values() if n.type == "dit_model"), None)
    if dit is not None:  # a preset shared between families (the FLUX.2 autoencoder) is loaded the model's own way
        spec = resolve_dit_spec(str(dit.params.get("architecture", "")))
        param = "vae_type" if "vae_type" in node.params else "encoder_arch"
        preset = PRESETS[param].get(str(node.params.get(param, "")))
        if spec and preset and dit.params.get("architecture") in preset.get("compatible_with", []):
            family = spec["family"]
    params = dict(dit.params if dit else node.params)
    if node.type == "vae_encoder":
        params = with_local_vae(params, node.params.get("vae_repo_or_path"), ctx.workspace)
    if node.type == "text_encoder":
        params = with_local_text_encoder(params, node.params.get("model_repo_or_path"), ctx.workspace)
    backend = create_backend(family, params)
    out: list[Encoded] = []
    try:
        await in_thread(load, backend)
        for index, item in enumerate(items[:MAX_ITEMS], start=1):
            if ctx.should_stop():
                break
            out.append(Encoded(item, await in_thread(encode, backend, item)))
            await ctx.progress(node.id, index, len(items))
    finally:
        _free(backend)
    return out


@executor("vae_encoder")
async def vae_encoder(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    from safetensors.torch import load_file, save_file

    family = _family(node, "vae_type")
    items = stream(inputs.get("media"))
    if not items:
        raise RuntimeError("vae_encoder: connect a media stream.")
    guide_items = stream(inputs.get("guide"))
    guide_by_stem = {g.path.stem: g for g in guide_items} if guide_items else {}
    use_cache = bool(node.params.get("cache_latents", True))
    cache_dir = ctx.workspace / "cache" / "vae_latents"
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
    vae_key = f"{family}|{node.params.get('vae_type', '')}|{node.params.get('vae_repo_or_path', '')}|{ctx.reuse_scope or ''}"

    def _cache_path(item: Item) -> Path:
        g_item = guide_by_stem.get(item.path.stem)
        g_sigs = [str(Path(gp).resolve()) for gp in (item.guides or ())]
        if g_item is not None and str(g_item.path.resolve()) not in g_sigs:
            g_sigs.insert(0, str(g_item.path.resolve()))
        sig = f"{vae_key}|v2_multiref|{item.path.resolve()}|{item.path.stat().st_mtime_ns}|{item.bucket}|{'|'.join(g_sigs)}"
        return cache_dir / f"{item.path.stem}_{hashlib.sha1(sig.encode()).hexdigest()[:12]}.safetensors"

    bucketed_items = _bucketed(items)
    cached_map: dict[int, Encoded] = {}
    missing_indices: list[int] = []
    if use_cache:
        def read_cache() -> None:  # many cache files: off the event loop
            for idx, it in enumerate(bucketed_items[:MAX_ITEMS]):
                cp = _cache_path(it)
                if cp.is_file():
                    try:
                        cached_map[idx] = Encoded(it, dict(load_file(str(cp))))
                        continue
                    except Exception:
                        pass
                missing_indices.append(idx)

        await in_thread(read_cache)
    else:
        missing_indices = list(range(len(bucketed_items[:MAX_ITEMS])))

    if missing_indices:
        missing_items = [bucketed_items[i] for i in missing_indices]

        def _encode_item(b: Any, item: Item) -> dict[str, Any]:
            from PIL import Image

            out_t: dict[str, Any] = {"latent": b.encode_image(item.render()[0])}
            g_item = guide_by_stem.get(item.path.stem)
            if g_item is not None:
                out_t["guide_latent"] = b.encode_image(g_item.render()[0])
            elif item.guides:
                with Image.open(item.guides[0]) as gim:
                    im = gim.convert("RGB")
                    if item.bucket:
                        im = im.resize(item.bucket)
                    out_t["guide_latent"] = b.encode_image(im)
            # ALWAYS encode additional references (e.g. reference_body = item.guides[1]) even when `guide` port is wired!
            if item.guides and len(item.guides) > 1:
                with Image.open(item.guides[1]) as rim:
                    im2 = rim.convert("RGB")
                    if item.bucket:
                        im2 = im2.resize(item.bucket)
                    out_t["ref_latent"] = b.encode_image(im2)
            if use_cache:
                try:
                    save_file({k: v.detach().cpu().contiguous() for k, v in out_t.items()}, str(_cache_path(item)))
                except Exception:
                    pass
            return out_t

        fresh = await _encode_each(node, ctx, family, missing_items, lambda b: b.load_vae(), _encode_item)
        for idx, enc in zip(missing_indices, fresh):
            cached_map[idx] = enc

    encoded = [cached_map[i] for i in range(len(bucketed_items[:MAX_ITEMS])) if i in cached_map]
    if not encoded:
        return NodeResult(values={"latent": []}, label="Latent", value="0 items")
    latent = encoded[0].tensors["latent"]
    has_guide = "guide_latent" in encoded[0].tensors
    hits = len(bucketed_items[:MAX_ITEMS]) - len(missing_indices)
    cache_note = f" ({hits} cached)" if hits > 0 else ""
    shape = str(list(latent.shape)) + (" + guide" if has_guide else "") + cache_note
    return NodeResult(values={"latent": encoded}, label="Latent", value=shape,
                      details={"kind": "tensor", "shape": f"{len(encoded)} × {shape}",
                               "stats": f"mean={latent.float().mean():+.3f} std={latent.float().std():.3f}"})


@executor("text_encoder")
async def text_encoder(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    family = _family(node, "encoder_arch")
    items = stream(inputs.get("text"))
    if not items:
        raise RuntimeError("text_encoder: connect a prompt / text stream.")
    encoded = await _encode_each(node, ctx, family, items, lambda b: b.load_text_encoder(), lambda b, item: b.encode_prompt(item.caption))
    shape = str(list(encoded[0].tensors["embeds"].shape))
    return NodeResult(values={"conditioning": encoded}, label="Conditioning", value=shape,
                      details={"kind": "tensor", "shape": f"{len(encoded)} × {shape}", "stats": encoded[0].item.caption[:200]})


@executor("vae_decoder")
async def vae_decoder(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    family = _family(node, "vae_type")
    latents = inputs.get("latent") or inputs.get("prediction")
    if not latents:
        raise RuntimeError("vae_decoder: connect latents (for example from a VAE Encoder).")
    cache = ctx.workspace / "cache" / "vae-decoded"
    cache.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(dir=cache))
    backend = create_backend(family, with_local_vae(node.params, node.params.get("vae_repo_or_path"), ctx.workspace))
    decoded: list[Item] = []
    gallery = []

    def decode(sample: Encoded, path: Path) -> tuple[int, int]:
        image = backend.decode_latent(sample.tensors["latent"])
        image.save(path)
        return image.size

    try:
        await in_thread(backend.load_vae)
        for index, sample in enumerate(latents, 1):
            if ctx.should_stop():
                break
            path = folder / f"{index:04d}-{sample.item.path.stem}.png"
            width, height = await in_thread(decode, sample, path)
            item = Item(path=path, caption=sample.item.caption, guides=sample.item.guides)
            decoded.append(item)
            gallery.append({**gallery_entry(item), "name": sample.item.path.name, "size": f"{width}×{height}"})
            await ctx.progress(node.id, index, len(latents))
    finally:
        _free(backend)
    return NodeResult(values={"media": decoded}, label="Decoded", value=f"{len(decoded)} item(s)",
                      preview=gallery[0]["src"] if gallery else None,
                      details={"kind": "media", "gallery": gallery, "total": len(decoded)})


@executor("latent_cache")
async def latent_cache(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    from safetensors.torch import save_file

    latents, conditioning = inputs.get("latent") or [], inputs.get("conditioning") or []
    if not latents and not conditioning:
        raise RuntimeError("latent_cache: connect latents and/or conditioning.")
    folder = ctx.resolve_path(str(node.params.get("cache_dir", "./workspace/cache/latents")))
    if not folder.is_absolute():
        folder = ctx.workspace.parent / folder
    folder.mkdir(parents=True, exist_ok=True)
    merged: dict[Path, dict[str, Any]] = {}
    for sample in [*latents, *conditioning]:
        merged.setdefault(sample.item.path, {}).update(sample.tensors)
    def write_cache() -> None:  # one file per sample: off the event loop
        for path, tensors in merged.items():
            key = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:10]
            save_file({k: v.contiguous() for k, v in tensors.items()}, str(folder / f"{path.stem}_{key}.safetensors"))

    await in_thread(write_cache)
    return NodeResult(values={"latent": latents, "conditioning": conditioning}, label="Cached",
                      value=f"{len(merged)} file(s)", details={"folder": str(folder)})


@executor("dit_model")
async def dit_model(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    """Loads the real transformer; with latents and conditioning connected it also runs one prediction."""
    import torch

    values: dict[str, Any] = {"model": {"architecture": node.params.get("architecture"), "node_id": node.id}, "prediction": []}
    if is_sampler_backbone(node.id, ctx.plan.nodes_by_id, ctx.plan.edges):
        return NodeResult(values=values, label="Backbone", value=str(node.params.get("architecture", "")))

    backend = create_backend(_family(node, "architecture"), dict(node.params))
    latents, conditioning = inputs.get("latent") or [], inputs.get("conditioning") or []
    try:
        await in_thread(backend.load_transformer, False)
        total = sum(p.numel() for p in backend.transformer.parameters())
        if latents and conditioning:
            def forward() -> Any:
                with torch.no_grad():
                    clean = latents[0].tensors["latent"].to(backend.device)
                    sigma = torch.tensor([0.5], device=backend.device)
                    noise = torch.randn_like(clean)
                    return backend.predict(0.5 * clean + 0.5 * noise, sigma, conditioning[0].tensors).float().cpu(), (noise - clean).float().cpu()

            prediction, target = await in_thread(forward)
            values["prediction"] = [Encoded(latents[0].item, {"latent": prediction, "target": target})]
            mse = float(((prediction - target) ** 2).mean())
            summary = f"{total / 1e9:.2f}B params · MSE@0.5={mse:.3f}"
        else:
            summary = f"{total / 1e9:.2f}B params loaded"
    finally:
        _free(backend)
    return NodeResult(values=values, label="Backbone", value=summary, details={"kind": "tensor", "shape": summary})


@executor("sample_generator")
async def sample_generator(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    """Generate with the connected backbone, optionally using an exported LoRA."""
    from latentflow.models.common.assistant import Assistant
    from latentflow.training.attention import sdpa_context

    model = inputs.get("model") or {}
    dit = ctx.plan.nodes_by_id.get(model.get("node_id"))
    if dit is None or dit.type != "dit_model":
        raise RuntimeError("Validation Sampler: connect Model from a Generative Backbone.")
    params = node.params
    from latentflow.core.sampling import parse_sample_resolution, sample_frames_kwargs, sampling_requests

    requests = sampling_requests(params)
    if not requests:
        raise RuntimeError("Validation Sampler: add a sample prompt.")
    width, height = parse_sample_resolution(params)
    raw_lora = str(params.get("inference_lora_path") or "").strip()
    strength = float(params.get("inference_lora_strength", 1.0))
    lora = ctx.resolve_path(raw_lora) if raw_lora and strength else None
    if lora is not None and (lora.suffix.lower() != ".safetensors" or not lora.is_file()):
        raise RuntimeError(f"Validation Sampler: choose an existing LoRA .safetensors file ({raw_lora}).")

    guides = stream(inputs.get("guide"))
    grouped = next((item.guides for item in guides if item.guides), ())
    fallback = list(grouped) if grouped else [item.path for item in guides]
    refs = [[ctx.resolve_path(path) for path in paths] if paths else fallback for _, paths in requests]
    backend_params = dict(dit.params)
    model_path = str(backend_params.get("local_model_path") or "").strip()
    if model_path and backend_params.get("model_source") == "local_safetensors_or_folder":
        backend_params["local_model_path"] = str(ctx.resolve_path(model_path))
    vae = inputs.get("vae_weights")
    if vae is None and uses_local_transformer_file(dit):
        raise RuntimeError("Validation Sampler: connect Model File to VAE Weights for a local Backbone checkpoint.")
    if vae is not None:
        if not isinstance(vae, Path) or vae.suffix.lower() != ".safetensors" or not vae.is_file():
            raise RuntimeError("Validation Sampler: VAE Weights needs a Model File with a compatible .safetensors.")
        backend_params["sampling_vae_path"] = str(vae.absolute())
    backend_params = training_text_encoder_params(ctx.plan, backend_params, ctx.workspace)  # prompts: the graph's encoder file
    backend = create_backend(_family(dit, "architecture"), backend_params)

    cache = ctx.workspace / "samples" / node.id
    cache.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(dir=cache))
    made: list[Item] = []
    preview = None

    def prepare():
        backend.load_encoders()
        prepared = []
        reference_sets = {}
        for (prompt, _), paths in zip(requests, refs):
            if ctx.should_stop():
                break
            key = tuple(paths)
            if key not in reference_sets:
                reference_sets[key] = backend.prepare_sampling_references(key, (width, height))
            encode, latents = reference_sets[key]
            prepared.append((prompt, paths, encode(prompt), encode(str(params.get("negative_prompt", ""))), latents))
        backend.release_text_encoder()
        if not ctx.should_stop():
            backend.load_transformer(False)
        layers = Assistant(backend.transformer, lora, backend.device, strength, strict=True).layers if lora and not ctx.should_stop() else 0
        return prepared, layers

    def generate(cond, negative, latents):
        with sdpa_context(str(params.get("sample_attention_backend", "auto"))):
            return backend.sample(cond, negative, width, height, int(params.get("inference_steps", 28)),
                                  float(params.get("cfg_scale", 4.0)), int(params.get("seed", 42)),
                                  *([latents] if latents else []), **sample_frames_kwargs(backend, params))

    try:
        prepared, layers = await in_thread(prepare)
        if layers:
            await ctx.log("info", f"[Inference] Applied {lora.name} at strength {strength:g} ({layers} layers).")
        for index, (prompt, paths, cond, negative, latents) in enumerate(prepared, start=1):
            if ctx.should_stop():
                break
            image = await in_thread(generate, cond, negative, latents)
            path = folder / f"sample_{index}.png"
            image.save(path)
            out_path = path
            if getattr(backend, "last_video", None):
                out_path = folder / f"sample_{index}.mp4"
                await in_thread(backend.save_video, out_path)
            made.append(Item(path=out_path, caption=prompt, guides=tuple(paths)))
            preview = image_data_url(image)
            await ctx.progress(node.id, index, len(requests), preview)
    finally:
        _free(backend)
    return NodeResult(values={"media": made}, label="Samples", value=f"{len(made)} item(s)", preview=preview,
                      details={"folder": str(folder)})


@executor("checkpoint_grid")
async def checkpoint_grid(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    import math
    from PIL import Image, ImageDraw
    from latentflow.core.sampling import sampling_requests
    from latentflow.nodes.metrics import CheckpointGrid

    params = {p.name: node.params.get(p.name, p.default) for p in CheckpointGrid.spec.params}
    paths = [s.strip() for s in params["checkpoints"].split(";")]
    weights = [float(s) for s in params["strengths"].split(",")]
    seeds = [int(s) for s in params["seeds"].split(",")]
    requests = sampling_requests(params)
    total = len(paths) * len(weights) * len(seeds) * len(requests)
    if not 1 <= total <= 64 or not all(math.isfinite(w) for w in weights):
        raise ValueError("Provide prompts and finite strengths for 1 to 64 samples.")
    for path in paths:
        if not path.lower().endswith(".safetensors") or not ctx.resolve_path(path).is_file():
            raise ValueError(f"Missing LoRA checkpoint: {path}")
    root = ctx.workspace / "samples"
    root.mkdir(exist_ok=True, parents=True)
    folder = Path(mkdtemp(prefix="grid-", dir=root))
    output = []
    preview = None
    for seed in seeds:
        cells = []
        for weight in weights:
            for path in paths:
                if ctx.should_stop():
                    raise InterruptedError("Sampling stopped")
                settings = dict(params, inference_lora_path=path, inference_lora_strength=weight, seed=seed)
                result = await sample_generator(node.model_copy(update={"params": settings}), inputs, ctx)
                if len(result.values["media"]) != len(requests):
                    raise InterruptedError("Incomplete checkpoint grid")
                cells.append(result.values["media"])
        for index, (prompt, _) in enumerate(requests):
            size = min(512, 4096 // max(len(paths), len(weights)))
            sheet = Image.new("RGB", (size * len(paths), (size + 24) * len(weights)), "#101827")
            draw = ImageDraw.Draw(sheet)
            for cell, samples in enumerate(cells):
                row, col = divmod(cell, len(paths))
                x, y = col * size, row * (size + 24)
                with Image.open(samples[index].path) as image:
                    image.thumbnail((size, size))
                    sheet.paste(image, (x + (size-image.width)//2, y + (size-image.height)//2))
                label = f"{col+1} @ {weights[row]:g} / {seed}  {Path(paths[col]).stem}"
                draw.text((x+3, y+size+4), label[:size//7], fill="white")
            target = folder / f"grid_{len(output)}.png"
            sheet.save(target)
            output.append(Item(path=target, caption=f"{prompt} [{seed}]"))
            preview = image_data_url(sheet)
    return NodeResult(values={"media": output}, label="XYZ", value=str(total), preview=preview,
                      details={"folder": str(folder), "columns": paths, "rows": weights, "seeds": seeds})
