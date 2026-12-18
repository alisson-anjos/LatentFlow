from __future__ import annotations

import asyncio
import re
import zipfile
from pathlib import Path
from typing import Any

import httpx

from latentflow.core.loss_parser import LossExpressionError, compile_loss_expression
from latentflow.engine.calibration_prompts import has_local_prompt_source
from latentflow.engine.dataset_sources import caption_metadata_path
from latentflow.engine.gpu import detect_hardware

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi"}


REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_local_path(uri: str) -> Path:
    p = Path(uri).expanduser()
    if not p.is_absolute() and not p.exists():
        candidate = REPO_ROOT / p
        if candidate.exists():
            return candidate
    return p


async def validate_node_config(node_type: str, params: dict[str, Any]) -> dict[str, Any]:
    """Checks one node's settings. It walks dataset folders, opens archives and may query the GPU, so it runs in a
    worker thread (with its own event loop for the one network check): validating a big dataset never freezes the
    Studio."""
    return await asyncio.to_thread(asyncio.run, _validate_node_config(node_type, params))


async def _validate_node_config(node_type: str, params: dict[str, Any]) -> dict[str, Any]:
    """Performs real-time validation of a single node's configuration (paths, URLs, formulas, GPUs)."""

    if node_type in ("load_image", "load_video"):
        key = "image_path" if node_type == "load_image" else "video_path"
        raw_p = str(params.get(key, "")).strip()
        if not raw_p:
            return {"valid": False, "status": "warning", "message": f"Select or upload a {'image' if node_type == 'load_image' else 'video'} file."}
        p = _resolve_local_path(raw_p)
        if not p.exists():
            return {"valid": False, "status": "error", "message": f"File not found: {p}"}
        if not p.is_file():
            return {"valid": False, "status": "error", "message": f"Expected a file, got folder: {p.name}"}
        size_mb = p.stat().st_size / (1024 * 1024)
        return {"valid": True, "status": "valid", "message": f"Ready: {p.name} ({size_mb:.2f} MB)"}

    if node_type == "load_text":
        src_mode = str(params.get("text_source", "inline_text"))
        if src_mode == "file_path":
            raw_p = str(params.get("file_path", "")).strip()
            if not raw_p:
                return {"valid": False, "status": "warning", "message": "Select a .txt / .json file or switch Source to inline_text."}
            p = _resolve_local_path(raw_p)
            if not p.is_file():
                return {"valid": False, "status": "error", "message": f"Text file not found: {p}"}
            lines = len([ln for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()])
            return {"valid": True, "status": "valid", "message": f"Loaded {p.name} ({lines} non-empty line(s))."}
        txt = str(params.get("text_content", "")).strip()
        if not txt:
            return {"valid": False, "status": "warning", "message": "Enter text/prompt content or switch to file_path."}
        lines = len([ln for ln in txt.splitlines() if ln.strip()])
        return {"valid": True, "status": "valid", "message": f"Inline text ready ({lines} line(s), {len(txt)} chars)."}

    if node_type == "dataset_loader":
        source_type = str(params.get("source_type", "local_folder"))
        uri = str(params.get("source_uri", "")).strip()
        caption_mode = str(params.get("caption_mode", "same_name_txt"))

        if not uri:
            return {"valid": False, "status": "error", "message": "Data source path / URI cannot be empty."}

        if str(params.get("data_format", "media_captions")) == "referring_annotations":
            images = _resolve_local_path(str(params.get("referring_images", "")).strip() or ".")
            if not images.exists():
                return {"valid": False, "status": "error", "message": f"Images not found: {images}"}
            if source_type == "huggingface":
                from latentflow.engine.dataset_sources import annotation_repos

                try:
                    repos = annotation_repos(uri)
                except RuntimeError as exc:
                    return {"valid": False, "status": "error", "message": str(exc)}
                return {"valid": True, "status": "valid", "message": f"{len(repos)} annotation repo(s); their parquet tables are downloaded when training starts."}
            ann = _resolve_local_path(uri)
            if not ann.is_dir():
                return {"valid": False, "status": "error", "message": f"Annotation folder not found: {ann}"}
            sets = [s.strip() for s in str(params.get("referring_sets", "")).split(",") if s.strip()]
            found = [s for s in sets if (ann / s).is_dir()]
            if not found:
                return {"valid": False, "status": "error", "message": f"None of the annotation sets {sets} is a sub-folder of {ann}."}
            return {"valid": True, "status": "valid", "message": f"Referring annotations ready: {', '.join(found)}."}

        if source_type == "local_folder":
            p = _resolve_local_path(uri)
            if params.get("modality") == "text":
                valid = has_local_prompt_source(p)
                return {"valid": valid, "status": "valid" if valid else "error",
                        "message": f"Prompt source ready: {p.name}." if valid else
                        "Choose a prompt file (.txt, .json, .jsonl, .parquet) or a folder containing .txt prompts."}
            if not p.exists():
                return {
                    "valid": False,
                    "status": "error",
                    "message": f"Folder not found on disk: {p}",
                }
            if not p.is_dir():
                return {"valid": False, "status": "error", "message": f"Path is not a directory: {p}"}

            imgs = 0
            vids = 0
            txts = 0
            for item in p.rglob("*"):
                if not item.is_file():
                    continue
                ext = item.suffix.lower()
                if ext in IMAGE_EXTS:
                    imgs += 1
                    if item.with_suffix(".txt").exists():
                        txts += 1
                elif ext in VIDEO_EXTS:
                    vids += 1
                    if item.with_suffix(".txt").exists():
                        txts += 1

            total = imgs + vids
            if total == 0:
                return {
                    "valid": False,
                    "status": "warning",
                    "message": f"Directory exists, but no images or videos were found inside {p}.",
                    "stats": {"images": 0, "videos": 0, "captions": 0},
                }

            caption_note = f"{txts}/{total} sidecar .txt"
            if caption_mode == "metadata_json":
                meta_file = caption_metadata_path(p, params)
                if not meta_file.exists():
                    return {
                        "valid": False,
                        "status": "warning",
                        "message": f"Found {imgs} imgs, {vids} vids, but metadata file missing: {meta_file.name}",
                        "stats": {"images": imgs, "videos": vids},
                    }
                caption_note = f"metadata: {meta_file.name} ✓"

            return {
                "valid": True,
                "status": "valid",
                "message": f"Valid dataset: {imgs} images, {vids} videos ({caption_note}).",
                "stats": {"images": imgs, "videos": vids, "captions": txts},
            }

        if source_type == "zip_archive":
            p = _resolve_local_path(uri)
            if not p.exists() or not p.is_file():
                return {"valid": False, "status": "error", "message": f"Zip file not found: {p}"}
            if not zipfile.is_zipfile(p):
                return {"valid": False, "status": "error", "message": f"Not a valid zip archive: {p}"}
            with zipfile.ZipFile(p, "r") as zf:
                names = zf.namelist()
                imgs = sum(1 for n in names if Path(n).suffix.lower() in IMAGE_EXTS)
                vids = sum(1 for n in names if Path(n).suffix.lower() in VIDEO_EXTS)
            return {
                "valid": (imgs + vids) > 0,
                "status": "valid" if (imgs + vids) > 0 else "warning",
                "message": f"Zip archive readable: {imgs} images, {vids} videos inside.",
                "stats": {"images": imgs, "videos": vids},
            }

        if source_type == "huggingface":
            repo = uri.replace("hf://", "").replace("https://huggingface.co/datasets/", "").strip("/")
            if not re.match(r"^[\w.-]+/[\w.-]+$", repo):
                return {
                    "valid": False,
                    "status": "error",
                    "message": "Invalid Hugging Face dataset ID. Expected format: org/dataset-name",
                }
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    r = await client.get(f"https://huggingface.co/api/datasets/{repo}")
                    if r.status_code == 200:
                        return {"valid": True, "status": "valid", "message": f"Hugging Face repository '{repo}' is accessible. Split contents and modality are checked when the data is loaded."}
                    if r.status_code in (401, 403):
                        return {"valid": True, "status": "warning", "message": f"Dataset '{repo}' is private/gated (HF token required)."}
                    return {"valid": False, "status": "error", "message": f"Hugging Face dataset '{repo}' not found (HTTP {r.status_code})."}
            except Exception:
                return {"valid": True, "status": "warning", "message": f"Repo format valid ('{repo}'), offline/unreachable."}

        if source_type == "google_drive":
            is_url = "drive.google.com" in uri or bool(re.match(r"^[a-zA-Z0-9_-]{15,}$", uri))
            if not is_url:
                return {"valid": False, "status": "error", "message": "Invalid Google Drive URL or Folder/File ID."}
            return {"valid": True, "status": "valid", "message": "Google Drive link/ID format valid."}

    if node_type == "custom_loss":
        formula = str(params.get("formula", "")).strip()
        try:
            compile_loss_expression(formula, backend="numpy")
            return {"valid": True, "status": "valid", "message": "Loss formula compiled safely!"}
        except LossExpressionError as exc:
            return {"valid": False, "status": "error", "message": str(exc)}

    if node_type == "gpu_device":
        hw = detect_hardware()
        gpu_sel = str(params.get("gpu_ids", "cuda:0"))
        if gpu_sel.startswith("cuda:"):
            indices = [int(x) for x in gpu_sel.replace("cuda:", "").split(",") if x.isdigit()]
            if hw["gpu_count"] == 0:
                return {"valid": False, "status": "error", "message": "No NVIDIA GPUs detected on this host."}
            missing = [i for i in indices if i >= hw["gpu_count"]]
            if missing:
                return {
                    "valid": False,
                    "status": "error",
                    "message": f"GPU index {missing} unavailable (host has {hw['gpu_count']} GPU(s)).",
                }
        return {"valid": True, "status": "valid", "message": f"Compute target '{gpu_sel}' ready ({hw['gpu_count']} GPU detected)."}

    if node_type == "dit_model":
        model_source = str(params.get("model_source", "huggingface_auto"))
        if model_source == "local_safetensors_or_folder":
            local_p = str(params.get("local_model_path", "")).strip()
            if not local_p:
                return {"valid": False, "status": "error", "message": "Local model folder or .safetensors path is required."}
            p = _resolve_local_path(local_p)
            if not p.exists():
                return {"valid": False, "status": "error", "message": f"Local model path not found: {p}"}
            if p.is_file() and p.suffix.lower() == ".safetensors":
                size_gb = p.stat().st_size / (1024**3)
                return {"valid": True, "status": "valid", "message": f"Found .safetensors checkpoint ({size_gb:.2f} GB): {p.name}"}
            if p.is_dir():
                st_files = sorted(p.rglob("*.safetensors"))
                st_count = len(st_files)
                if st_count == 0:
                    return {"valid": False, "status": "warning", "message": f"Folder exists but contains 0 .safetensors files: {p.name}"}
                # Classify found .safetensors by component role (DiT, Text Encoder, VAE, Adapter/LoRA, Cache)
                buckets: dict[str, list[str]] = {
                    "DiT": [],
                    "Text Encoder": [],
                    "VAE": [],
                    "Adapter/LoRA": [],
                    "Other": [],
                }
                for sf in st_files:
                    rel_low = str(sf.relative_to(p)).lower()
                    if any(k in rel_low for k in ("vae", "ae.safetensors", "autoencoder")):
                        buckets["VAE"].append(sf.name)
                    elif any(k in rel_low for k in ("text_encoder", "clip", "t5", "qwen", "llama", "gemma", "umt5")):
                        buckets["Text Encoder"].append(sf.name)
                    elif any(k in rel_low for k in ("lora", "adapter", "dora", "lycoris", "platos_key")):
                        buckets["Adapter/LoRA"].append(sf.name)
                    elif any(k in rel_low for k in ("transformer", "diffusion", "unet", "dit", "flux", "wan", "h3", "ltx", "moss")):
                        buckets["DiT"].append(sf.name)
                    else:
                        buckets["Other"].append(sf.name)
                summary_parts = [f"{role}: {len(items)}" for role, items in buckets.items() if items]
                sample_names = ", ".join(sf.name for sf in st_files[:3])
                if st_count > 3:
                    sample_names += f", +{st_count - 3} more"
                return {
                    "valid": True,
                    "status": "valid",
                    "message": f"Folder verified ({st_count} .safetensors — {', '.join(summary_parts)}). Examples: {sample_names}",
                }
            return {"valid": False, "status": "warning", "message": f"Path exists but is not a folder or .safetensors file: {p}"}

        architecture = str(params.get("architecture", "") or "the chosen model")
        return {"valid": True, "status": "valid",
                "message": f"The official {architecture} files download on first use (or come from your ComfyUI models when mapped)."}

    if node_type in ("vae_encoder", "vae_decoder"):
        from latentflow.ai_loop.integrations import load_raw_config

        path_val = str(params.get("vae_repo_or_path", "")).strip()
        if not path_val:
            models_dir = load_raw_config().get("huggingface", {}).get("models_dir", "./models")
            return {
                "valid": True,
                "status": "valid",
                "message": f"Will auto-download {params.get('vae_type', 'VAE')} into {models_dir}.",
            }
        p = Path(path_val).expanduser()
        if p.exists():
            return {"valid": True, "status": "valid", "message": f"Local VAE found: {p.name}"}
        if re.match(r"^[\w.-]+/[\w.-]+$", path_val):
            return {"valid": True, "status": "valid", "message": f"Valid HF VAE repo: {path_val}"}
        return {"valid": False, "status": "error", "message": f"VAE path not found: {p}"}

    if node_type == "lora_adapter":
        adapter_type = str(params.get("adapter_type", "LoRA"))
        if adapter_type == "Full Fine-Tune":
            ema = float(params.get("ema_decay", 0.999))
            if not (0.0 <= ema < 1.0):
                return {"valid": False, "status": "error", "message": "EMA decay must be in [0.0, 1.0)."}
            return {
                "valid": True,
                "status": "valid",
                "message": f"Full Fine-Tune configured (EMA={ema}; rank/alpha disabled).",
            }
        rank = int(params.get("rank", 0))
        alpha = int(params.get("alpha", 0))
        if rank < 1 or alpha < 1:
            return {"valid": False, "status": "error", "message": f"{adapter_type} requires rank >= 1 and alpha >= 1."}
        return {
            "valid": True,
            "status": "valid",
            "message": f"{adapter_type} valid (rank={rank}, alpha={alpha}, scale={alpha / rank:.2f}x).",
        }

    return {"valid": True, "status": "valid", "message": "Configuration looks valid."}
