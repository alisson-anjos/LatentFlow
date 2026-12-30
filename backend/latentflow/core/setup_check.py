"""What a workflow still needs from the person before it can run: their files and paths.

Every issue says which node, what is missing and what to do about it. ``code`` and ``args`` let the interface show
the same sentence in its own language; ``message`` is the English version for the API and logs."""

from __future__ import annotations

from pathlib import Path

from latentflow.core import extra_packages
from latentflow.core.node_validator import IMAGE_EXTS, VIDEO_EXTS, _resolve_local_path
from latentflow.core.sampling import sampling_requests
from latentflow.core.types import GraphNode, ValidationIssue
from latentflow.engine.calibration_prompts import has_local_prompt_source
from latentflow.engine.model_tools.sources import _REPO_ID

MESSAGES = {
    "warm_start_missing": "Compile & Inspect Model: checkpoint {path} was not found. Select an existing Warm Start file or train the base model first.",
    "dataset_unset": "Dataset Loader: no data source yet. Open the node and set 'Dataset Path' to a folder with your images or videos.",
    "dataset_folder_missing": "Dataset Loader: the folder {path} does not exist. Create it and put your images or videos there "
                              "(each caption in a .txt with the same name), or point 'Dataset Path' to your own folder.",
    "dataset_folder_empty": "Dataset Loader: {path} has no images or videos. Add files there (for example with the File Manager) "
                            "or choose another folder.",
    "dataset_archive_missing": "Dataset Loader: the zip file {path} was not found. Upload it or correct 'Dataset Path'.",
    "dataset_prompts_missing": "Dataset Loader: {path} must be a prompt file or a folder containing .txt prompts.",
    "model_unset": "{node}: no model file chosen. Open the node and set the path to a .safetensors file, "
                   "or switch the source back to the automatic download.",
    "model_missing": "{node}: the model file {path} does not exist. Correct the path (the File Manager shows your files) "
                     "or switch the source back to the automatic download.",
    "sampler_reference_missing": "Validation Sampler: reference {path} was not found. Select the file again in Validation Samples.",
    "prompts_unset": "{node}: no prompts yet. Type them in the node or choose a file.",
    "prompts_missing": "{node}: {path} does not exist or has no prompts in it. Correct the path.",
    "lora_missing": "{node}: the LoRA to continue from, {path}, was not found. Correct 'Continue From LoRA' or leave it empty.",
    "package_missing": "{node}: this model needs the extra package '{package}', which is not installed yet.",
    "media_unset": "{node}: choose or upload a file in this node.",
    "media_missing": "{node}: the file {path} does not exist. Upload it again or correct the path.",
}


def _issue(target: GraphNode, code: str, level: str = "error", **args: str) -> ValidationIssue:
    return ValidationIssue(level=level, node_id=target.id, code=code, args=args, message=MESSAGES[code].format(**args))


def _has_media(folder: Path) -> bool:
    wanted = IMAGE_EXTS | VIDEO_EXTS
    return any(f.suffix.lower() in wanted and f.is_file() for f in folder.rglob("*"))


def _dataset(node: GraphNode, calibration: bool = False) -> ValidationIssue | None:
    if node.params.get("allow_synthetic_demo"):
        return None
    kind = str(node.params.get("source_type", "local_folder"))
    raw = str(node.params.get("source_uri", "")).strip()
    if not raw:
        return _issue(node, "dataset_unset")
    if str(node.params.get("data_format", "media_captions")) == "referring_annotations":
        # annotation tables, not media: the folder (or the Hugging Face repos, fetched at start) plus the pictures
        if kind == "local_folder" and not _resolve_local_path(raw).is_dir():
            return _issue(node, "dataset_folder_missing", path=raw)
        images = str(node.params.get("referring_images", "")).strip()
        if not images or not _resolve_local_path(images).exists():
            return _issue(node, "dataset_archive_missing", path=images or "(images)")
        return None
    if kind == "local_folder":
        folder = _resolve_local_path(raw)
        if calibration:
            return None if has_local_prompt_source(folder) else _issue(node, "dataset_prompts_missing", path=raw)
        if not folder.is_dir():
            return _issue(node, "dataset_folder_missing", path=raw)
        if node.params.get("modality") == "text":
            if not any(f.is_file() and f.suffix.lower() in {".txt", ".jsonl", ".md"} and f.stat().st_size
                       for f in folder.rglob("*")):
                return _issue(node, "dataset_prompts_missing", path=raw)
            return None
        if not _has_media(folder):
            return _issue(node, "dataset_folder_empty", path=raw)
    if kind == "zip_archive" and not _resolve_local_path(raw).is_file():
        return _issue(node, "dataset_archive_missing", path=raw)
    return None


def _file(node: GraphNode, key: str, label: str, unset: str, missing: str, folders_allowed: bool = False,
          repos_allowed: bool = False) -> ValidationIssue | None:
    raw = str(node.params.get(key, "")).strip()
    if not raw:
        return _issue(node, unset, node=label)
    path = _resolve_local_path(raw)
    if path.is_file() or (folders_allowed and path.is_dir()):
        return None
    if repos_allowed and not path.exists() and _REPO_ID.match(raw):
        return None  # a Hugging Face repository id, downloaded when the node runs
    return _issue(node, missing, node=label, path=raw)


def _prompts(node: GraphNode) -> ValidationIssue | None:
    encoded = node.type == "text_embeddings"
    label = "Text Embeddings" if encoded else "Prompt Set"
    if not encoded and str(node.params.get("source", "text")) == "text":
        return None if str(node.params.get("prompts", "")).strip() else _issue(node, "prompts_unset", node=label)
    raw = str(node.params.get("path", "")).strip()
    if not raw:
        return _issue(node, "prompts_unset", node=label)
    path, wanted = _resolve_local_path(raw), {".safetensors"} if encoded else {".txt", ".jsonl"}
    found = path.is_file() or path.is_dir() and any(f.suffix.lower() in wanted for f in path.rglob("*"))
    return None if found else _issue(node, "prompts_missing", node=label, path=raw)


def _reads_entropack(params: dict) -> bool:
    if not str(params.get("architecture", "")).startswith("MAGI-2"):
        return False
    if params.get("model_source") != "local_safetensors_or_folder":
        return str(params.get("magi2_version") or "").startswith("entropack")
    from latentflow.models.common.entropack import is_entropack_path

    return is_entropack_path(_resolve_local_path(str(params.get("local_model_path") or "")))


def setup_issues(nodes: list[GraphNode]) -> list[ValidationIssue]:
    found: list[ValidationIssue | None] = []
    calibration = any(node.type == "platos_key" for node in nodes)
    for node in nodes:
        if node.type == "dit_model" and _reads_entropack(node.params) and extra_packages.missing("entropack"):
            found.append(_issue(node, "package_missing", node="Generative Backbone", package="entropack"))
        if node.type == "dataset_loader":
            found.append(_dataset(node, calibration))
        elif node.type == "platos_key" and node.params.get("export_variant") in {"h3_self_binding", "h3_swap_roles"}:
            key = "binding_tokenizer" if node.params.get("binding_tokenizer") else "precached_tokenizer"
            found.append(_file(node, key, "H3 tokenizer", "model_unset", "model_missing"))
            if node.params.get("export_variant") == "h3_self_binding" and node.params.get("binding_eval_key"):
                found.append(_file(node, "binding_eval_key", "H3 binding key", "model_unset", "model_missing"))
            for enc in nodes:
                if enc.type == "text_encoder":
                    found.append(_file(enc, "model_repo_or_path", "H3 Qwen3-VL", "model_unset", "model_missing"))
        elif node.type == "dit_model" and node.params.get("model_source") == "local_safetensors_or_folder":
            found.append(_file(node, "local_model_path", "Generative Backbone", "model_unset", "model_missing", folders_allowed=True))
        elif node.type == "arch_compile" and not node.bypassed:
            raw = str(node.params.get("warm_start_path") or "").strip()
            if raw and not _resolve_local_path(raw).is_file():
                found.append(_issue(node, "warm_start_missing", path=raw))
        elif node.type in {"prompt_set", "text_embeddings"} and not node.bypassed:
            found.append(_prompts(node))
        elif node.type == "lora_adapter" and any(other.type == "dmd2_distillation" for other in nodes):
            raw = str(node.params.get("init_from_lora_path") or "").strip()
            if raw and not raw.startswith("@") and not _resolve_local_path(raw).exists():
                found.append(_issue(node, "lora_missing", node="LoRA / Adapter", path=raw))
        elif node.type == "llm_model":
            raw = str(node.params.get("path", "")).strip()
            folder = _resolve_local_path(raw)
            if not raw:
                found.append(_issue(node, "model_unset", node="LLM"))
            elif folder.exists() or not _REPO_ID.fullmatch(raw):
                if not (folder / "config.json").is_file() or not any(folder.glob("*.safetensors")):
                    found.append(_issue(node, "model_missing", node="LLM", path=raw))
        elif node.type == "llm_dataset_loader":
            raw = str(node.params.get("path", "")).strip()
            if not raw.startswith("hf://"):
                path = _resolve_local_path(raw)
                if not raw or not any(f.is_file() and f.suffix.lower() in {".jsonl", ".parquet", ".txt", ".md"}
                                      and f.stat().st_size for f in (path.glob("*") if path.is_dir() else [path])):
                    found.append(_issue(node, "dataset_prompts_missing", path=raw))
        elif node.type == "neural_control":
            found.append(_file(node, "path", "ONNX", "model_unset", "model_missing"))
        elif node.type == "model_file":
            # a .safetensors file, a folder of shards or a Hugging Face repository id
            found.append(_file(node, "path", "Model File", "model_unset", "model_missing", folders_allowed=True,
                               repos_allowed=True))
        elif node.type in {"sample_generator", "checkpoint_grid"}:
            if node.type == "checkpoint_grid":
                for path in str(node.params.get("checkpoints", "")).split(";"):
                    if not path.strip() or not _resolve_local_path(path.strip()).is_file():
                        found.append(_issue(node, "sampler_reference_missing", path=path.strip()))
            for path in dict.fromkeys(path for _, refs in sampling_requests(node.params) for path in refs):
                if not _resolve_local_path(path).is_file():
                    found.append(_issue(node, "sampler_reference_missing", path=path))
        elif node.type == "load_image":
            found.append(_file(node, "image_path", "Load Image", "media_unset", "media_missing"))
        elif node.type == "load_video":
            found.append(_file(node, "video_path", "Load Video", "media_unset", "media_missing"))
    return [issue for issue in found if issue]
