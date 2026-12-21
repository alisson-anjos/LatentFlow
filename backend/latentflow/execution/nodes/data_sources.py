"""Nodes that create item streams: dataset folder and single image / video / text."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from latentflow.core.types import GraphNode
from latentflow.engine.data_pipeline import Item, items_from_files
from latentflow.engine.dataset_sources import parse_repo_id, prepare_dataset_params, read_captions, wanted_count
from latentflow.engine.guides import find_guides, guide_folders
from latentflow.engine.masks import find_mask, mask_folder, non_target_folders
from latentflow.engine.dataset_stream import IMAGE_EXTS, VIDEO_EXTS, resolve_dataset_selection
from latentflow.engine.media import still_image
from latentflow.execution.core import ExecutionContext, NodeResult, executor, image_data_url, input_previews, in_thread


def _stream_result(items: list[Item], label: str, value: str, **details: Any) -> NodeResult:
    preview = None
    if items and items[0].path.suffix.lower() in IMAGE_EXTS:
        with Image.open(items[0].path) as im:
            preview = image_data_url(im)
    return NodeResult(values={"media": items, "text": items, "guide": items}, label=label, value=value, preview=preview, details=details)


def _captioned(items: list[Item], params: dict[str, Any], folder: Path) -> list[Item]:
    """Apply the loader's caption mode on top of the sidecar .txt captions."""
    mode = str(params.get("caption_mode", "same_name_txt"))
    from_metadata = read_captions(folder, params)
    trigger = str(params.get("trigger_word", "")).strip()
    default = str(params.get("default_caption", "") or "").strip()
    out = []
    for item in items:
        caption = from_metadata.get(item.path.name) or item.caption
        if mode in ("filename", "file_name"):
            caption = item.path.stem.replace("_", " ")
        elif mode == "folder_trigger":
            caption = item.path.parent.name.replace("_", " ")
        elif mode == "fixed_text":
            caption = default
        if not caption and default:  # items without a caption of their own
            caption = default
        if trigger and trigger not in caption:
            caption = f"{trigger}, {caption}" if caption else trigger
        out.append(replace(item, caption=caption))
    return out


@executor("dataset_loader")
async def dataset_loader(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    outputs = {edge.source_handle for edge in ctx.plan.edges if edge.source == node.id}
    text_only = node.params.get("modality") == "text" or (outputs == {"text"} and node.params.get("modality") == "mixed")
    if node.params.get("source_type") == "huggingface" and text_only:
        from latentflow.engine.calibration_prompts import from_hub

        repo = parse_repo_id(str(node.params.get("source_uri") or ""))
        split = str(node.params.get("hf_split") or "train")
        prompts = await in_thread(from_hub, repo, split)
        if not prompts:
            raise RuntimeError(f"Dataset Loader: no recognized prompt column in {repo} (split '{split}').")
        stop = wanted_count(node.params)
        start = int(node.params.get("start_index", 0) or 0) if stop is not None and node.params.get("iteration_mode") != "first_n" else 0
        items = [Item(path=Path(f"prompt-{index + 1}.txt"), caption=text)
                 for index, text in enumerate(prompts[start:stop], start)]
        await ctx.log("info", f"[Dataset] {len(items)} prompts from {repo} ({split})")
        return NodeResult(values={"text": items, "media": [], "guide": []}, label="Prompts",
                          value=f"{len(items)}/{len(prompts)}")

    messages: list[str] = []
    params = await in_thread(prepare_dataset_params, node.params, ctx.workspace / "datasets", ctx.resolve_path, messages.append)
    for message in messages:
        await ctx.log("info", f"[Dataset] {message}")
    # listing the folder, reading captions and pairing references / masks touch every file: in a thread, so the
    # Studio keeps answering while a big dataset (or one on a slow drive) is read
    items, folders, masks, masked, selection = await in_thread(_read_local_dataset, node, params, ctx,
                                                               ctx.thread_progress(node.id))
    if text_only and params.get("modality") == "text":
        return NodeResult(values={"text": items, "media": [], "guide": []}, label="Prompts", value=str(len(items)))
    if folders:
        await ctx.log("info", f"[Dataset] {len(folders)} reference(s) per target: {', '.join(f.name for f in folders)}")
    if masks is not None:
        await ctx.log("info" if masked == len(items) else "warn",
                      f"[Dataset] masks for {masked}/{len(items)} items from {masks}"
                      + ("" if masked == len(items) else "; the others train on the whole picture"))
    await ctx.log("info", f"[Dataset] mode={selection.iteration_mode} | selected={len(items)}/{selection.total_in_folder} files")
    with_caption = sum(1 for i in items if i.caption)
    result = _stream_result(items, "Items", f"{len(items)}/{selection.total_in_folder}", current_file=items[0].path.name,
                            captions=f"{with_caption}/{len(items)}", folder=params["source_uri"])
    # the target media must never pose as guide / reference media
    result.values["guide"] = items if items[0].guides else []
    if items[0].guides:
        result.details["guides_per_item"] = len(items[0].guides)
        if node.params.get("preview_mode") != "off":
            result.preview_inputs = await in_thread(input_previews, items[0].guides)
            if items[0].path.suffix.lower() in VIDEO_EXTS:
                try:
                    result.preview = await in_thread(lambda: image_data_url(still_image(items[0].path)))
                except Exception:
                    pass
    if masks is not None:
        result.details["masks"] = f"{masked}/{len(items)}"
        first = next((item for item in items if item.mask), None)
        if first is not None and node.params.get("preview_mode") != "off":
            shown = await in_thread(input_previews, (first.mask,))
            result.preview_inputs = [*(result.preview_inputs or []), *({**entry, "label": "Mask"} for entry in shown)]
    elif masked:
        result.details["masks"] = "alpha channel"
    return result


def _read_local_dataset(node: GraphNode, params: dict[str, Any], ctx: ExecutionContext,
                        progress=lambda done, total: None):
    """(items, reference folders, mask folder, masked count, selection) of a local Dataset Loader; blocking.
    `progress(done, total)` counts the files read (captions), then paired (references, masks)."""
    dataset = ctx.resolve_path(str(params.get("source_uri") or "."))
    folders = guide_folders(node.params, ctx.resolve_path, dataset)
    masks = mask_folder(node.params, ctx.resolve_path, dataset)
    hidden = non_target_folders(node.params, ctx.resolve_path, dataset)
    selection = resolve_dataset_selection(node.id, {**params, "exclude_folders": [str(f) for f in hidden]})
    if not selection.files:
        raise RuntimeError(f"Dataset Loader: no matching files in '{node.params.get('source_uri', '')}'.")
    files = list(selection.files)
    if params.get("modality") == "text":
        prompts = []
        for path in files:
            content = path.read_text(encoding="utf-8-sig")
            rows = content.splitlines() if path.suffix.lower() == ".jsonl" else [content]
            prompts.extend(Item(path, row.strip()) for row in rows if row.strip())
        if not prompts:
            raise ValueError("Empty text dataset")
        return prompts, [], None, 0, selection
    total = len(files) * (1 + bool(folders) + (masks is not None))
    progress(0, total)
    read: list[Item] = []
    for start in range(0, len(files), 64):  # captions are read with the files: report as they come
        read += items_from_files(files[start:start + 64])
        progress(len(read), total)
    items = _captioned(read, params, Path(params["source_uri"]))
    done = len(items)
    if folders:
        paired = []
        for item in items:
            paired.append(replace(item, guides=find_guides(item.path, folders, bool(params.get("optional_references")))))
            done += 1
            progress(done, total)
        items = paired
    masked = 0
    if masks is not None:
        with_masks = []
        for item in items:
            with_masks.append(replace(item, mask=find_mask(item.path, masks)))
            done += 1
            progress(done, total)
        items = with_masks
        masked = sum(1 for item in items if item.mask)
    elif str(node.params.get("mask_source", "none")) == "alpha_channel":
        items = [replace(item, mask=item.path) if item.path.suffix.lower() in IMAGE_EXTS else item for item in items]
        masked = sum(1 for item in items if item.mask)
    selection.save_next_cursor(len(items))
    return items, folders, masks, masked, selection


def _single_file(node: GraphNode, ctx: ExecutionContext, param: str, extensions: set[str]) -> Item:
    raw = str(node.params.get(param, "")).strip()
    path = ctx.resolve_path(raw) if raw else None
    if path is None or not path.is_file() or path.suffix.lower() not in extensions:
        raise RuntimeError(f"{node.type}: choose a valid file in '{param}' (got '{raw}').")
    item = items_from_files([path])[0]
    caption = str(node.params.get("caption", "")).strip()
    return replace(item, caption=caption) if caption else item


@executor("load_image")
async def load_image(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    item = _single_file(node, ctx, "image_path", IMAGE_EXTS)
    size = re.fullmatch(r"(\d+)x(\d+)", str(node.params.get("resolution", "native")))
    if size:
        item = replace(item, bucket=(int(size[1]), int(size[2])))
    return _stream_result([item], "Image", item.path.name)


@executor("load_video")
async def load_video(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    item = _single_file(node, ctx, "video_path", VIDEO_EXTS)
    return _stream_result([item], "Video", item.path.name)


@executor("load_text")
async def load_text(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    if str(node.params.get("text_source", "inline_text")) == "file_path":
        raw = str(node.params.get("file_path", "")).strip()
        path = ctx.resolve_path(raw)
        if not raw or not path.is_file():
            raise RuntimeError(f"load_text: file not found '{raw}'.")
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
    else:
        path = ctx.workspace / "inline_text"
        text = str(node.params.get("text_content", "")).strip()
    if not text:
        raise RuntimeError("load_text: the text is empty.")
    return NodeResult(values={"text": [Item(path=path, caption=text)]}, label="Text", value=f"{len(text)} chars",
                      details={"kind": "text", "text": text[:2000]})


@executor("openworld_grounding_dataset")
async def openworld_grounding_dataset(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
    from latentflow.training.platos_spatial_v12 import (
        build_openworld_grounding_dataset,
        load_openworld_grounding_dataset,
    )

    mode = str(node.params.get("source_mode", "hf_parquet")).strip()
    langs = [x.strip().lower() for x in str(node.params.get("languages", "en,pt,es,zh,ja")).split(",") if x.strip()]
    max_samples = int(node.params.get("max_samples") or 0)

    if mode == "build_refcoco":
        out_dir = ctx.resolve_path(str(node.params.get("output_dir") or "./workspace/datasets/openworld_v12"))
        translate_n = int(node.params.get("translate_count") or 0)
        vlm_repo = ""
        for edge in ctx.plan.edges:
            if edge.target == node.id and edge.target_handle == "vlm":
                src = ctx.plan.nodes_by_id.get(edge.source)
                if src is not None:
                    vlm_repo = str(src.params.get("model_repo_or_path") or "").strip()
        await ctx.log("info", f"[OpenWorld Dataset] Building RefCOCO+/RefCOCOg/RefCOCO -> {out_dir} (translate={translate_n})")
        manifest = await in_thread(build_openworld_grounding_dataset, out_dir, vlm_repo, translate_n)
        source_ref = str(manifest)
    else:
        raw = str(node.params.get("dataset_repo_or_path") or "").strip()
        if not raw:
            raise RuntimeError("openworld_grounding_dataset: set 'dataset_repo_or_path'.")
        source_ref = str(ctx.resolve_path(raw)) if mode == "local_json" else raw

    records = await in_thread(load_openworld_grounding_dataset, source_ref, max_samples or 64, langs)
    await ctx.log("info", f"[OpenWorld Dataset] Verified source={source_ref} (sample_check={len(records)}, langs={','.join(langs)})")
    return NodeResult(
        values={
            "media": {
                "kind": "openworld_grounding_dataset",
                "source": source_ref,
                "languages": langs,
                "max_samples": max_samples,
            }
        },
        label="OpenWorld Dataset",
        value=Path(source_ref).name if mode != "hf_parquet" else source_ref.split("/")[-1],
        details={"mode": mode, "languages": ",".join(langs), "checked_records": len(records)},
    )
