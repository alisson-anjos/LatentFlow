"""Model nodes executed for real: VAE, text encoder, latent cache, backbone and sampler."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Callable

from latentflow.core.arch_specs import TEXT_ENCODER_SPECS, VAE_SPECS, resolve_dit_spec
from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item, plan_buckets
from latentflow.execution.core import Encoded, ExecutionContext, NodeResult, executor, image_data_url, in_thread, stream
from latentflow.execution.gallery import gallery_entry
from latentflow.training.backends import FAMILIES, create_backend

MAX_ITEMS = 2000


PRESETS = {"vae_type": VAE_SPECS, "encoder_arch": TEXT_ENCODER_SPECS}


def _family(node: GraphNode, param: str) -> str:
    value = str(node.params.get(param, ""))
    spec = resolve_dit_spec(value) if param == "architecture" else PRESETS[param].get(value)
    family = spec["family"] if spec else value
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
    backend = create_backend(family, dict(dit.params if dit else node.params))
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
    family = _family(node, "vae_type")
    items = stream(inputs.get("media"))
    if not items:
        raise RuntimeError("vae_encoder: connect a media stream.")
    encoded = await _encode_each(node, ctx, family, _bucketed(items), lambda b: b.load_vae(),
                                 lambda b, item: {"latent": b.encode_image(item.render()[0])})
    if not encoded:
        return NodeResult(values={"latent": []}, label="Latent", value="0 items")
    latent = encoded[0].tensors["latent"]
    shape = str(list(latent.shape))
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
    backend = create_backend(family, node.params)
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
    for path, tensors in merged.items():
        key = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:10]
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(folder / f"{path.stem}_{key}.safetensors"))
    return NodeResult(values={"latent": latents, "conditioning": conditioning}, label="Cached",
                      value=f"{len(merged)} file(s)", details={"folder": str(folder)})


@executor("dit_model")
async def dit_model(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    """Loads the real transformer; with latents and conditioning connected it also runs one prediction."""
    import torch

    backend = create_backend(_family(node, "architecture"), dict(node.params))
    latents, conditioning = inputs.get("latent") or [], inputs.get("conditioning") or []
    values: dict[str, Any] = {"model": {"architecture": node.params.get("architecture")}, "prediction": []}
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
    """Generates the test prompts with the connected FLUX.2 backbone."""
    dit = next((n for n in ctx.plan.nodes_by_id.values() if n.type == "dit_model"), None)
    if dit is None:
        raise RuntimeError("sample_generator: connect a Generative Backbone.")
    family = _family(dit, "architecture")
    params = node.params
    prompts = [p.strip() for p in str(params.get("test_prompts", "")).splitlines() if p.strip()][:4]
    if not prompts:
        raise RuntimeError("sample_generator: write at least one test prompt.")
    size = str(params.get("sample_resolution", "1024x1024"))
    width, height = ((int(params.get("custom_width", 1024)), int(params.get("custom_height", 1024))) if size == "custom"
                     else tuple(int(v) for v in size.split("x")))
    backend = create_backend(family, dict(dit.params))
    folder = ctx.workspace / "samples" / node.id
    folder.mkdir(parents=True, exist_ok=True)
    made: list[Item] = []
    preview = None
    try:
        def prepare() -> tuple[list[Any], Any]:
            backend.load_encoders()
            conditioning = [backend.encode_prompt(p) for p in prompts]
            negative = backend.encode_prompt(str(params.get("negative_prompt", "")))
            backend.release_text_encoder()
            backend.load_transformer(False)
            return conditioning, negative

        conditioning, negative = await in_thread(prepare)
        for index, (prompt, cond) in enumerate(zip(prompts, conditioning), start=1):
            if ctx.should_stop():
                break
            image = await in_thread(backend.sample, cond, negative, width, height, int(params.get("inference_steps", 28)),
                                    float(params.get("cfg_scale", 4.0)), int(params.get("seed", 42)))
            path = folder / f"sample_{index}.png"
            image.save(path)
            made.append(Item(path=path, caption=prompt))
            preview = image_data_url(image)
            await ctx.progress(node.id, index, len(prompts), preview)
    finally:
        _free(backend)
    return NodeResult(values={"media": made}, label="Samples", value=f"{len(made)} image(s)", preview=preview,
                      details={"folder": str(folder)})
