"""Fetching model files from the Hugging Face Hub: space is checked first and failures are explained."""

from __future__ import annotations

import fnmatch
import shutil
from pathlib import Path
from typing import Sequence

from latentflow.core.cancel import run_interruptible
from latentflow.core.hf_auth import hf_token
from latentflow.models.common.download_watch import watching
from latentflow.models.common.local_files import compose, mapping_for


def _cache_folder() -> Path:
    from huggingface_hub import constants

    folder = Path(constants.HF_HUB_CACHE)
    while not folder.exists():
        folder = folder.parent
    return folder


def _pending_bytes(repo: str, patterns: Sequence[str]) -> int:
    """Size of the matching files that are not cached yet; 0 when the Hub cannot be asked."""
    from huggingface_hub import HfApi, try_to_load_from_cache

    try:
        info = HfApi(token=hf_token()).model_info(repo, files_metadata=True, timeout=15)
    except Exception:
        return 0
    return sum(
        f.size or 0
        for f in info.siblings or []
        if any(fnmatch.fnmatch(f.rfilename, p) for p in patterns)
        and not isinstance(try_to_load_from_cache(repo, f.rfilename), str)
    )


def ensure_space(repo: str, patterns: Sequence[str]) -> int:
    """Refuses a download that would not fit; returns the bytes still to fetch (0 when unknown or cached)."""
    needed = _pending_bytes(repo, patterns)
    folder = _cache_folder()
    free = shutil.disk_usage(folder).free
    if needed > free:
        raise RuntimeError(
            f"Not enough disk space to download {repo}: needs {needed / 1024**3:.1f} GB, "
            f"{free / 1024**3:.1f} GB free in {folder}. Free space or point HF_HOME to a larger disk."
        )
    return needed


def _explain(repo: str, error: Exception) -> RuntimeError:
    text = str(error)
    if any(code in text for code in ("401", "403", "gated", "Gated")):
        return RuntimeError(
            f"{repo} is restricted. Accept its license on https://huggingface.co/{repo} and save a token "
            "with access under Integrations (Hugging Face token), or set HF_TOKEN on this machine."
        )
    return RuntimeError(f"Could not download from {repo}: {text[:300]}")


def fetch_file(repo: str, name: str) -> Path:
    from huggingface_hub import hf_hub_download

    local = mapping_for(repo).get(name)
    if local:
        return local

    needed = ensure_space(repo, [name])
    try:
        with watching(repo, _cache_folder(), needed):
            return Path(run_interruptible(lambda: hf_hub_download(repo, name, token=hf_token())))
    except Exception as exc:
        raise _explain(repo, exc) from exc


def fetch_folder(repo: str, patterns: Sequence[str]) -> Path:
    local = mapping_for(repo)
    folders: dict[str, Path] = {}
    for key, source in local.items():
        weights = f"{key}/x.safetensors" if key else "x.safetensors"
        if not key.endswith(".safetensors") and any(fnmatch.fnmatch(weights, p) for p in patterns):
            folders[key] = source
    if not folders:
        return _download_folder(repo, patterns, ())
    skipped = tuple(f"{key}/*.safetensors" if key else "*.safetensors" for key in folders)
    # the other files of the replaced folders are still needed: configuration and tokenizer
    wanted = [p for p in patterns if not (p.endswith(".safetensors") and p in skipped)]
    return compose(repo, _download_folder(repo, wanted, skipped) if wanted else None, folders)


def _download_folder(repo: str, patterns: Sequence[str], skipped: Sequence[str]) -> Path:
    from huggingface_hub import snapshot_download

    needed = 0 if skipped else ensure_space(repo, patterns)
    try:
        with watching(repo, _cache_folder(), needed):
            return Path(run_interruptible(lambda: snapshot_download(
                repo, allow_patterns=list(patterns), ignore_patterns=list(skipped) or None, token=hf_token())))
    except Exception as exc:
        raise _explain(repo, exc) from exc
