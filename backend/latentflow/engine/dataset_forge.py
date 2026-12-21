from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageOps


def apply_dataset_augment(
    img: Image.Image,
    augment_params: dict[str, Any] | None = None,
    target_size: tuple[int, int] | None = None,
    rng: random.Random | None = None,
) -> tuple[Image.Image, list[str]]:
    """Apply real PIL image augmentations matching DatasetAugmentNode parameters."""
    rng = rng or random.Random()
    params = augment_params or {}
    applied: list[str] = []
    out = img.copy()

    # 1. Crop / Resize mode
    crop_mode = str(params.get("crop_mode", "smart_center_crop") or "smart_center_crop")
    if crop_mode == "random_crop":
        w, h = out.size
        scale = rng.uniform(0.78, 0.92)
        cw, ch = max(16, int(w * scale)), max(16, int(h * scale))
        left = rng.randint(0, max(0, w - cw))
        top = rng.randint(0, max(0, h - ch))
        out = out.crop((left, top, left + cw, top + ch))
        if target_size:
            out = out.resize(target_size, Image.Resampling.LANCZOS)
        applied.append(f"random_crop({cw}x{ch})")
    elif crop_mode == "letterbox_pad":
        if target_size:
            out = ImageOps.pad(out, target_size, method=Image.Resampling.LANCZOS, color=(0, 0, 0))
            applied.append(f"letterbox_pad({target_size[0]}x{target_size[1]})")
        else:
            side = max(out.size)
            out = ImageOps.pad(out, (side, side), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
            applied.append(f"letterbox_pad({side}x{side})")
    elif target_size:
        out = ImageOps.fit(out, target_size, method=Image.Resampling.LANCZOS)
        applied.append(f"center_crop({target_size[0]}x{target_size[1]})")

    # 2. Horizontal Flip
    hflip_prob = float(params.get("hflip_prob", 0.0) or 0.0)
    if hflip_prob > 0.0 and (hflip_prob >= 1.0 or rng.random() < hflip_prob):
        out = ImageOps.mirror(out)
        applied.append("hflip")

    # 3. Color Jitter (brightness, contrast, saturation)
    jitter = float(params.get("color_jitter", 0.0) or 0.0)
    if jitter > 0.0:
        # Ensure visible shift when jitter > 0 (avoid landing right on 1.0)
        def _jfactor(j: float) -> float:
            delta = rng.uniform(j * 0.45, j) * rng.choice((-1.0, 1.0))
            return max(0.2, 1.0 + delta)

        b_fac = _jfactor(jitter)
        c_fac = _jfactor(jitter)
        s_fac = _jfactor(jitter * 1.2)
        has_alpha = out.mode == "RGBA"
        alpha_ch = out.getchannel("A") if has_alpha else None
        rgb = out.convert("RGB")
        rgb = ImageEnhance.Brightness(rgb).enhance(b_fac)
        rgb = ImageEnhance.Contrast(rgb).enhance(c_fac)
        rgb = ImageEnhance.Color(rgb).enhance(s_fac)
        if has_alpha and alpha_ch is not None:
            rgb.putalpha(alpha_ch)
            out = rgb
        else:
            out = rgb
        applied.append(f"color_jitter(B={b_fac:.2f},C={c_fac:.2f},S={s_fac:.2f})")

    return out, applied


def _resolve_output_dir(raw_dir: str) -> Path:
    p = Path((raw_dir or "./workspace/datasets/forged_output").strip()).expanduser()
    if not p.is_absolute():
        repo_root = Path(__file__).resolve().parents[3]
        p = repo_root / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def _parse_resolution(res_str: str) -> tuple[int, int] | None:
    if not res_str or "x" not in res_str:
        return None
    clean = res_str.split(" ")[0].strip()
    parts = clean.lower().split("x")
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def dataset_target_size(dataset_params: dict[str, Any] | None) -> tuple[int, int] | None:
    """Training resolution configured on the Dataset Loader, if any."""
    if not dataset_params:
        return None
    res_mode = str(dataset_params.get("resolution", ""))
    if res_mode == "custom":
        return int(dataset_params.get("custom_width", 1024)), int(dataset_params.get("custom_height", 1024))
    return _parse_resolution(res_mode)


def export_forged_item(
    item: Any,
    save_params: dict[str, Any],
    dataset_params: dict[str, Any] | None = None,
    index: int = 0,
    caption_override: str | None = None,
) -> dict[str, Any]:
    """Writes a processed image/video + sidecar .txt + metadata.jsonl entry into output_dir.

    When save_format == 'raw_text_only', writes only the sidecar .txt (and optional metadata.jsonl)
    without duplicating large source images/videos.
    """
    import shutil

    src_path: Path = item.path
    out_dir = _resolve_output_dir(str(save_params.get("output_dir", "./workspace/datasets/forged_output")))
    save_format = str(save_params.get("save_format", "images_and_txt") or "images_and_txt").lower()
    img_format = str(save_params.get("image_ext") or save_params.get("image_format") or "png").lower()
    ext = ".jpg" if img_format in ("jpg", "jpeg") else (".webp" if img_format == "webp" else ".png")
    json_filename = str(save_params.get("json_filename") or "metadata.jsonl").strip() or "metadata.jsonl"
    overwrite = bool(save_params.get("overwrite_existing", False))
    write_txt = bool(save_params.get("write_sidecar_txt", True)) or save_format in ("images_and_txt", "video_mp4_and_txt", "raw_text_only", "auto_by_input")
    write_jsonl = bool(save_params.get("write_metadata_jsonl", True)) or save_format in ("metadata_jsonl", "metadata_json")

    # The caption is the item's own (possibly dropped by augmentation). Nothing is made up.
    caption = (item.caption if caption_override is None else caption_override).strip()
    trigger = str((dataset_params or {}).get("trigger_word", "")).strip()
    if caption and trigger and trigger not in caption:
        caption = f"{trigger}, {caption}"

    video_exts = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
    is_video = src_path.suffix.lower() in video_exts
    w, h = 0, 0

    if save_format == "raw_text_only":
        txt_path = out_dir / f"{src_path.stem}.txt"
        if overwrite or not txt_path.exists():
            txt_path.write_text(caption + "\n", encoding="utf-8")
        out_media_path = txt_path
    elif is_video:
        encode = (item.muted or item.audio_path or item.ops or item.start or item.frames or item.fps or item.bucket or item.augment
                  or (save_format == "video_mp4_and_txt" and src_path.suffix.lower() != ".mp4"))
        out_media_path = out_dir / (f"{index:05d}_{src_path.stem}.mp4" if encode else src_path.name)
        if overwrite or not out_media_path.exists():
            if encode:
                from latentflow.engine.video import export_video
                export_video(item, out_media_path)
            else:
                shutil.copy2(src_path, out_media_path)
        if write_txt and caption:
            txt_path = out_media_path.with_suffix(".txt")
            if overwrite or not txt_path.exists():
                txt_path.write_text(caption + "\n", encoding="utf-8")
    else:
        prefix = str(save_params.get("filename_prefix") or "").strip()
        stem = f"{prefix}{index:05d}_{src_path.stem}" if prefix else f"{index:05d}_{src_path.stem}"
        out_media_path = out_dir / f"{stem}{ext}"
        processed, _ = item.render()
        if ext != ".png":
            processed = processed.convert("RGB")
        if overwrite or not out_media_path.exists():
            processed.save(out_media_path)
        w, h = processed.size
        if write_txt and caption:
            txt_path = out_media_path.with_suffix(".txt")
            if overwrite or not txt_path.exists():
                txt_path.write_text(caption + "\n", encoding="utf-8")

    record = {
        "file_name": src_path.name if save_format == "raw_text_only" else out_media_path.name,
        "caption": caption,
        "width": w,
        "height": h,
        "source": str(src_path),
    }
    if write_jsonl:
        with (out_dir / json_filename).open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"saved_path": str(out_media_path), "width": w, "height": h, "caption": caption}
