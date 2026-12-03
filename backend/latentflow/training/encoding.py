"""Loading the encoders only when something actually has to be encoded."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from latentflow.core.types import CompiledPlan
from latentflow.training.encode_cache import EncodeCache, file_stamp


class Encoders:
    def __init__(self, backend: Any, stages: Any) -> None:
        self.backend, self.stages = backend, stages
        self.vae_loaded = self.text_loaded = False

    def vae(self) -> None:
        if not self.vae_loaded:
            self.stages.enter("encode_image")
            self.backend.load_vae()
            self.vae_loaded = True

    def text(self) -> None:
        if not self.text_loaded:
            self.stages.enter("encode_text")
            self.backend.load_text_encoder()
            self.text_loaded = True


def build_cache(plan: CompiledPlan, backend: Any, resolve) -> tuple[EncodeCache | None, bool]:
    """The cache a Latent & Embed Cache node asks for (None without the node), and its cache-only setting."""
    node = next((n for n in plan.nodes_by_id.values() if n.type == "latent_cache"), None)
    if node is None:
        return None, False
    from latentflow.models.common.local_files import map_file

    encoders = sorted((n.type, dict(n.params)) for n in plan.nodes_by_id.values() if n.type in ("text_encoder", "vae_encoder"))
    local = backend.params.get("local_model_path")
    setup = {"backend": backend.name, "model": dict(backend.params), "encoders": encoders,
             "local_model": file_stamp(resolve(str(local))) if local else None, "local_files": file_stamp(map_file())}
    folder = Path(resolve(str(node.params.get("cache_dir", "") or "./workspace/cache/latents")))
    cache = EncodeCache(folder, setup, bool(node.params.get("reuse_existing", True)), str(node.params.get("storage_dtype", "")))
    return cache, bool(node.params.get("cache_only", False))
