"""Which file on this machine stands in for which model file: the Settings view of ``workspace/local_files.json``
(read by ``models/common/local_files.py``) and matches for it found in the model locations.

`SLOTS` names the files the built-in families ask for. It only feeds the list and the suggestions: an entry that is
not in it is shown as it is, and loading a model never reads this table."""

from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from latentflow.core import model_locations as registry
from latentflow.models.common.local_files import map_file

MAX_SCANNED = 20000  # weight files looked at per location
MAX_DEPTH = 4  # folders below a searched folder
MAX_CANDIDATES = 12
_REPO = re.compile(r"^[\w.\-]+/[\w.\-]+$")
_DIT = ("diffusion_models", "unet", "Stable-diffusion", "checkpoints")
_TEXT = ("text_encoders", "clip")
_VAE = ("vae", "VAE")
_LORA = ("loras", "Lora")


@dataclass(frozen=True)
class Slot:
    family: str
    part: str
    repo: str
    key: str  # a file of the repository, or one of its folders ("transformer") whose weights the file replaces
    folders: tuple[str, ...]  # sub-folders of a location to search; the location's own files are always searched
    patterns: tuple[str, ...]  # file names that fit, most wanted first


_H3, _H3_IMAGE, _H3_ADAPTERS = "Comfy-Org/MiniMax-H3", "Comfy-Org/MiniMax-H3-Image", "ostris/minimax_h3_training_adapter"
_QWEN, _MOSS, _LTX = "Qwen/Qwen-Image-2.1", "OpenMOSS-Team/MOSS-Image-SFT", "Lightricks/LTX-2.5"
_ZIMAGE_TURBO, _ZIMAGE_BASE = "Tongyi-MAI/Z-Image-Turbo", "Tongyi-MAI/Z-Image"
_IDEOGRAM4 = "ideogram-ai/ideogram-4"

SLOTS: tuple[Slot, ...] = (
    Slot("FLUX.2 Klein", "Transformer 4B", "black-forest-labs/FLUX.2-klein-base-4B", "flux-2-klein-base-4b.safetensors",
         _DIT, ("flux-2-klein-base-4b.safetensors", "flux-2-klein-4b.safetensors", "*flux*2*klein*4b*.safetensors")),
    Slot("FLUX.2 Klein", "Transformer 9B", "black-forest-labs/FLUX.2-klein-base-9B", "flux-2-klein-base-9b.safetensors",
         _DIT, ("flux-2-klein-base-9b.safetensors", "flux-2-klein-9b.safetensors", "*flux*2*klein*9b*.safetensors")),
    Slot("FLUX.2 Klein", "Text encoder 4B (Qwen3 4B)", "black-forest-labs/FLUX.2-klein-base-4B", "text_encoder", _TEXT,
         ("qwen_3_4b.safetensors",)),
    Slot("FLUX.2 Klein", "Text encoder 9B (Qwen3 8B)", "black-forest-labs/FLUX.2-klein-base-9B", "text_encoder", _TEXT,
         ("qwen_3_8b.safetensors",)),
    Slot("FLUX.2 Klein", "VAE", "Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors", _VAE,
         ("flux2-vae.safetensors",)),
    Slot("Qwen-Image 2.1", "Transformer", _QWEN, "transformer", _DIT,
         ("qwen_image_2.1_int8_convrot.safetensors", "*qwen_image_2.1*.safetensors")),
    Slot("Qwen-Image 2.1", "Text encoder", _QWEN, "text_encoder", _TEXT,
         ("qwen3vl_8b_int8_convrot.safetensors", "*qwen3vl_8b*.safetensors")),
    Slot("Qwen-Image 2.1", "VAE", _QWEN, "vae", _VAE,
         ("qwen_image_2.1_vae_bf16.safetensors", "*qwen_image_2.1_vae*.safetensors")),
    Slot("MOSS-Image", "Transformer", _MOSS, "transformer", _DIT,
         ("moss_image_sft_int8_convrot.safetensors", "*moss_image*.safetensors")),
    Slot("MOSS-Image", "Text encoder", _MOSS, "text_encoder", _TEXT,
         ("qwen3.5_9b_int8_convrot.safetensors", "qwen3.5_9b_bf16.safetensors")),
    Slot("MOSS-Image", "VAE", _MOSS, "vae/diffusion_pytorch_model.safetensors", _VAE, ("flux2-vae_small.safetensors",)),
    Slot("Z-Image-Turbo", "Transformer", _ZIMAGE_TURBO, "transformer", _DIT,
         ("z_image_turbo_int8_convrot.safetensors", "z_image_turbo_bf16.safetensors", "*z_image_turbo*.safetensors")),
    Slot("Z-Image-Turbo", "Text encoder (Qwen3 4B)", _ZIMAGE_TURBO, "text_encoder", _TEXT,
         ("qwen_3_4b.safetensors", "*qwen*3*4b*.safetensors")),
    Slot("Z-Image-Turbo", "VAE", _ZIMAGE_TURBO, "vae/diffusion_pytorch_model.safetensors", _VAE,
         ("ae.safetensors", "flux1-vae.safetensors")),
    Slot("Z-Image", "Transformer", _ZIMAGE_BASE, "transformer", _DIT,
         ("z_image_bf16.safetensors", "*z_image*.safetensors")),
    Slot("Ideogram-4", "Transformer", _IDEOGRAM4, "transformer", _DIT,
         ("ideogram4_fp8.safetensors", "ideogram4_bf16.safetensors", "*ideogram*4*.safetensors")),
    Slot("Ideogram-4", "Text encoder (Qwen3-VL 8B)", "Qwen/Qwen3-VL-8B-Instruct", "", _TEXT,
         ("qwen3vl_8b_int8_convrot.safetensors", "*qwen3*vl*8b*.safetensors")),
    Slot("Ideogram-4.6", "Transformer", "ideogram-ai/Ideogram-4.6-dev-Comfy",
         "diffusion_models/ideogram_4.6_bf16.safetensors", _DIT,
         ("ideogram_4.6_int8_convrot.safetensors", "ideogram_4.6_bf16.safetensors", "*ideogram*4.6*.safetensors")),
    Slot("Ideogram-4.6", "Training adapter", "ostris/ideogram_4_training_adapter",
         "ideogram46_training_adapter_v1.safetensors", _LORA,
         ("ideogram46_training_adapter_v1.safetensors", "*ideogram*4*training_adapter*.safetensors")),
    Slot("MiniMax-H3 Image", "Transformer", _H3_IMAGE,
         "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", _DIT,
         ("minimax_h3_image_pruned_int8_convrot.safetensors", "*minimax_h3_image*.safetensors")),
    Slot("MiniMax-H3 Image", "Text encoder", _H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
         _TEXT, ("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "*qwen3vl_32b_minimax_h3*.safetensors")),
    Slot("MiniMax-H3 Image", "VAE", "MiniMaxAI/MiniMax-H3-Image", "vae/diffusion_pytorch_model.safetensors", _VAE,
         ("*minimax_h3*image*vae*.safetensors", "*h3_image_vae*.safetensors")),
    Slot("MiniMax-H3 Image", "Training adapter", _H3_ADAPTERS, "minimax_h3_image_training_adapter_v1.safetensors",
         _LORA, ("minimax_h3_image_training_adapter_v1.safetensors", "*minimax_h3_image_training_adapter*.safetensors")),
    Slot("MiniMax-H3 Video", "Transformer (reference)", _H3,
         "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", _DIT,
         ("minimax_h3_ref2va_pruned_int8_convrot.safetensors", "*minimax_h3_ref2va_pruned*.safetensors")),
    Slot("MiniMax-H3 Video", "Transformer (first / last frame)", _H3,
         "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", _DIT,
         ("minimax_h3_fl2va_pruned_int8_convrot.safetensors", "*minimax_h3_fl2va_pruned*.safetensors")),
    Slot("MiniMax-H3 Video", "Video VAE", _H3, "vae/minimax_h3_video_vae_fp16.safetensors", _VAE,
         ("minimax_h3_video_vae_fp16.safetensors", "*minimax_h3_video_vae*.safetensors")),
    Slot("MiniMax-H3 Video", "Audio VAE", _H3, "vae/minimax_h3_audio_vae_fp32.safetensors", _VAE + ("audio_encoders",),
         ("minimax_h3_audio_vae_fp32.safetensors", "*minimax_h3_audio_vae*.safetensors")),
    Slot("MiniMax-H3 Video", "Training adapter (reference)", _H3_ADAPTERS,
         "minimax_h3_ref2va_training_adapter_v3.safetensors", _LORA,
         ("minimax_h3_ref2va_training_adapter_v3.safetensors", "*minimax_h3_ref2va_training_adapter*.safetensors")),
    Slot("MiniMax-H3 Video", "Training adapter (first / last frame)", _H3_ADAPTERS,
         "minimax_h3_training_adapter_v3.safetensors", _LORA,
         ("minimax_h3_training_adapter_v3.safetensors", "*minimax_h3_training_adapter_v*.safetensors")),
    Slot("LTX-2.5", "Transformer", _LTX, "diffusion_models/ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors",
         _DIT, ("ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors",)),
    Slot("LTX-2.5", "Text encoder", _LTX, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
         _TEXT, ("gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",)),
    Slot("LTX-2.5", "Video VAE", _LTX, "vae/ltx-2.5-video-vae-conv-bf16.safetensors", _VAE,
         ("ltx-2.5-video-vae-conv-bf16.safetensors",)),
    Slot("LTX-2.5", "Audio VAE", _LTX, "vae/ltx-2.5-audio-vae-bf16.safetensors", _VAE + ("audio_encoders",),
         ("ltx-2.5-audio-vae-bf16.safetensors",)),
    Slot("MAGI-2", "Transformer (W4A8 ConvRot)", "Alissonerdx/MAGI-2-ComfyUI", "magi2_w4a8_int.safetensors",
         _DIT + ("magi2",), ("magi2_w4a8_int.safetensors", "*magi2*w4a8*.safetensors")),
    Slot("MAGI-2", "Text encoder (Qwen3.5-27B W4A8)", "Alissonerdx/MAGI-2-ComfyUI", "qwen3.5_27b_w4a8_int.safetensors",
         _TEXT + ("magi2",), ("qwen3.5_27b_w4a8_int.safetensors", "*qwen3.5*w4a8*.safetensors")),
    Slot("MAGI-2", "Audio latent stats", "Alissonerdx/MAGI-2-ComfyUI", "audio_latent_stats.safetensors",
         _VAE + ("magi2",), ("audio_latent_stats.safetensors",)),
)


# ---- the map file ----

def read_map() -> dict[str, dict[str, str]]:
    """The map as written; a file that cannot be read raises ValueError, so it is never overwritten by mistake."""
    source = map_file()
    if not source.is_file():
        return {}
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{source} cannot be read: {exc}") from exc
    if not isinstance(raw, dict) or not all(isinstance(entries, dict) for entries in raw.values()):
        raise ValueError(f"{source} is not a local files map.")
    return {str(repo): {str(key).strip("/"): str(value) for key, value in entries.items()} for repo, entries in raw.items()}


def _write_map(mapping: dict[str, dict[str, str]]) -> None:
    target = map_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({repo: entries for repo, entries in sorted(mapping.items()) if entries}, indent=2, ensure_ascii=False)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, target)


def _is_file(path: str) -> bool:
    try:
        return Path(path).expanduser().is_file()
    except (OSError, ValueError):
        return False


# ---- choosing a file ----

def _usable(raw: str) -> tuple[Path | None, str | None]:
    """(the absolute path to store, None) for a file inside an enabled model location or the workspace, else a reason."""
    text = (raw or "").strip()
    if not text:
        return None, "Choose a file."
    path = Path(text).expanduser()
    if not path.is_absolute():  # the file picker's ./workspace/... form
        text = text.replace("\\", "/")
        for prefix in ("./workspace/", "workspace/"):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        path = registry.WORKSPACE_DIR / text
    try:
        resolved = path.resolve()
        is_file = resolved.is_file()
    except (OSError, RuntimeError, ValueError):
        return None, "This path cannot be read."
    workspace = registry.WORKSPACE_DIR.resolve()
    if registry.root_of(resolved, registry.readable_roots()) is None and not resolved.is_relative_to(workspace):
        return None, "The file must be inside a model location or the workspace."
    if not is_file:
        return None, "This is not a file."
    return Path(os.path.abspath(path)), None


def set_entry(repo: str, key: str, path: str | None) -> str | None:
    """Point one file of a repository at a local file, or forget it (`path` None). Returns a reason when refused."""
    repo, key = (repo or "").strip(), (key or "").strip().strip("/")
    parts = PurePosixPath(key).parts
    if not _REPO.match(repo):
        return "The repository must look like owner/name."
    if len(key) > 300 or "\\" in key or ".." in parts or (parts and PurePosixPath(key).is_absolute()):
        return "This is not a file or folder of a repository."
    try:
        mapping = read_map()
    except ValueError as exc:
        return str(exc)
    if path is None:
        mapping.get(repo, {}).pop(key, None)
    else:
        chosen, reason = _usable(path)
        if chosen is None:
            return reason
        mapping.setdefault(repo, {})[key] = str(chosen)
    _write_map(mapping)
    return None


# ---- matches in the model locations ----

def _weights(root: Path, folders: set[str]) -> dict[str, list[Path]]:
    """The .safetensors files of a location by the searched folder they are under ("" is the location itself, whose
    own files only are listed). One walk, links not followed, bounded in depth and in count."""
    found: dict[str, list[Path]] = {}
    seen = 0
    for name in ["", *sorted(folders)]:
        start = root / name if name else root
        if not start.is_dir():
            continue
        for current, subfolders, files in os.walk(start):
            depth = len(Path(current).relative_to(start).parts)
            subfolders[:] = [] if not name or depth >= MAX_DEPTH else sorted(d for d in subfolders if not d.startswith("."))
            for file in sorted(files):
                if file.lower().endswith(".safetensors") and not file.startswith("."):
                    found.setdefault(name, []).append(Path(current) / file)
                    seen += 1
            if seen >= MAX_SCANNED:
                return found
    return found


def _candidates(slot: Slot, roots: list[tuple[Path, dict[str, Any]]], listings: dict[Path, dict[str, list[Path]]]) -> list[dict[str, Any]]:
    patterns = [p.lower() for p in slot.patterns]
    ranked: list[tuple[int, str, Path, str]] = []
    for root, location in roots:
        for folder in dict.fromkeys(("", *slot.folders)):
            for file in listings[root].get(folder, ()):
                rank = next((i for i, pattern in enumerate(patterns) if fnmatch.fnmatchcase(file.name.lower(), pattern)), None)
                if rank is not None:
                    ranked.append((rank, file.name.lower(), file, location["name"]))
    out: dict[str, dict[str, Any]] = {}
    for _, _, file, location_name in sorted(ranked, key=lambda item: item[:2]):
        try:
            if registry.root_of(file.resolve(strict=True), roots) is None:
                continue  # a link that leads out of every location
            size = file.stat().st_size
        except (OSError, RuntimeError):
            continue
        out.setdefault(str(file), {"path": str(file), "name": file.name, "location": location_name,
                                   "size_gb": round(size / (1024 ** 3), 2)})
        if len(out) >= MAX_CANDIDATES:
            break
    return list(out.values())


def _scan() -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Matches per known model file. The Hugging Face cache is left out: downloads already use it."""
    roots = [(root, loc) for root, loc in registry.readable_roots() if loc["kind"] != "huggingface_cache"]
    folders = {folder for slot in SLOTS for folder in slot.folders}
    listings = {root: _weights(root, folders) for root, _ in roots}
    return {(slot.repo, slot.key): _candidates(slot, roots, listings) for slot in SLOTS} if roots else {}


def overview(*, scan: bool = False) -> dict[str, Any]:
    """Every known model file with what it is mapped to, then the entries of the map that are not in `SLOTS`.
    `scan` also looks in the model locations for files that fit (a walk of their model folders)."""
    error = None
    try:
        mapping = read_map()
    except ValueError as exc:
        mapping, error = {}, str(exc)
    found = _scan() if scan else {}
    known = {(slot.repo, slot.key) for slot in SLOTS}

    def row(repo: str, key: str) -> dict[str, Any]:
        path = mapping.get(repo, {}).get(key, "")
        return {"repo": repo, "key": key, "path": path, "exists": bool(path) and _is_file(path)}

    from latentflow.core import model_file_fetch as fetch  # it imports SLOTS from here

    slots = [{"family": slot.family, "part": slot.part, **row(slot.repo, slot.key),
              "candidates": found.get((slot.repo, slot.key), []), "cached": fetch.cached(slot),
              "download": fetch.job_of(slot.repo, slot.key)} for slot in SLOTS]
    other = [row(repo, key) for repo, entries in sorted(mapping.items()) for key in sorted(entries) if (repo, key) not in known]
    return {"file": str(map_file()), "error": error, "scanned": scan, "locked": registry.is_locked(),
            "slots": slots, "other": other}


def auto_map() -> list[dict[str, str]]:
    """Map every known model file that has no usable entry yet to the best match in the model locations; entries
    that already point at a file are kept. Returns what was added."""
    mapping = read_map()
    added: list[dict[str, str]] = []
    for (repo, key), candidates in _scan().items():
        current = mapping.get(repo, {}).get(key, "")
        if candidates and not (current and _is_file(current)):
            mapping.setdefault(repo, {})[key] = candidates[0]["path"]
            added.append({"repo": repo, "key": key, "path": candidates[0]["path"]})
    if added:
        _write_map(mapping)
    return added
