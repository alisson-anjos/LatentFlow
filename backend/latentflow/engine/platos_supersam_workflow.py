"""Native LatentFlow Studio workflow for Super SAM v8.2 Universal + Absence Hard Negatives.

Trains Molmo-3 4B (L28) + Plato's Key + Molmo3InstanceBridge directly inside LatentFlow Studio
with live loss curves, validation metrics (pos_iou, heat_iou, neg_max_peak, neg_fp_rate),
stop-button support, and automatic best-checkpoint saving.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from safetensors import safe_open
from safetensors.torch import save_file

from latentflow.core.database import db_insert_metric, db_update_run_progress
from latentflow.engine.checkpoint_sync import CheckpointSyncEngine

# 7-language concept bank (EN, PT, ES, FR, DE, JA, ZH)
CONCEPTS_7LANG: dict[str, list[str]] = {
    "person": ["person", "pessoa", "persona", "personne", "Person", "人", "人物"],
    "bottle": ["bottle", "garrafa", "frasco", "botella", "bouteille", "Flasche", "ボトル", "瓶子"],
    "cup": ["cup", "copo", "xícara", "taza", "tasse", "Tasse", "カップ", "杯子"],
    "bag": ["bag", "bolsa", "bolso", "sac", "Tasche", "バッグ", "包"],
    "glasses": ["glasses", "óculos", "gafas", "lunettes", "Brille", "眼鏡", "眼镜"],
    "sunglasses": ["sunglasses", "óculos de sol", "gafas de sol", "サングラス", "太阳镜"],
    "hat": ["hat", "chapéu", "boné", "sombrero", "chapeau", "帽子"],
    "jacket": ["jacket", "jaqueta", "chaqueta", "veste", "Jacke", "ジャケット", "夹克"],
    "shoes": ["shoes", "sapatos", "tênis", "zapatos", "chaussures", "靴", "鞋子"],
    "watch": ["watch", "relógio", "pulseira", "reloj", "montre", "腕時計", "手表"],
    "wristband": ["wristband", "pulseira", "bracelet", "pulsera", "リストバンド", "手环"],
    "car": ["car", "carro", "coche", "voiture", "Auto", "車", "汽车"],
    "chair": ["chair", "cadeira", "silla", "chaise", "椅子"],
    "phone": ["phone", "celular", "telefone", "teléfono", "スマホ", "手机"],
    "flower": ["flower", "flor", "fleur", "Blume", "花"],
    "box": ["box", "caixa", "caja", "boîte", "箱", "盒子"],
    "can": ["can", "lata", "boîte", "缶", "易拉罐"],
    "jar": ["jar", "pote", "frasco", "garrafa", "瓶", "罐子"],
}

SMALL_ACCESSORY_CONCEPTS = ["watch", "glasses", "sunglasses", "hat", "phone", "bag", "shoes"]

HELD_OUT_VIDEOS = {
    "030.mp4",
    "15.mp4",
    "17.mp4",
    "shots_14.mp4",
    "4292562140896358.mp4",
    "1477812374040221.mp4",
    "985231164334943.mp4",
    "47.mp4",
}


def _ensure_sam3_deps() -> None:
    for p in (
        "/home/alissonerdx/LatentFlow/workspace/samples/molmo3_sam31_ab",
        "/home/alissonerdx/tools/ComfyUI/custom_nodes/comfyui-sam3/nodes",
        "/home/alissonerdx/tools/ComfyUI/custom_nodes/comfyui-sam3",
        "/home/alissonerdx/tools/LTX-2/.venv/lib/python3.13/site-packages",
    ):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.append(p)
    if "iopath" not in sys.modules:
        _pm = types.SimpleNamespace(
            open=open,
            exists=os.path.exists,
            isdir=os.path.isdir,
            isfile=os.path.isfile,
            mkdirs=lambda p: os.makedirs(p, exist_ok=True),
            ls=os.listdir,
        )
        _io, _common, _file_io = (
            types.ModuleType("iopath"),
            types.ModuleType("iopath.common"),
            types.ModuleType("iopath.common.file_io"),
        )
        _file_io.g_pathmgr = _pm
        _file_io.PathManager = lambda: _pm
        _io.common = _common
        _common.file_io = _file_io
        sys.modules["iopath"] = _io
        sys.modules["iopath.common"] = _common
        sys.modules["iopath.common.file_io"] = _file_io
    if "pycocotools" not in sys.modules:
        _pycoco = types.ModuleType("pycocotools")
        _pycoco_mask = types.ModuleType("pycocotools.mask")
        _pycoco.mask = _pycoco_mask
        sys.modules["pycocotools"] = _pycoco
        sys.modules["pycocotools.mask"] = _pycoco_mask


def _extract_video_frame(video_path: Path, out_jpg: Path, ts_sec: float = 1.5, max_side: int = 640) -> bool:
    if out_jpg.exists() and out_jpg.stat().st_size > 1000:
        return True
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-ss", str(ts_sec), "-i", str(video_path),
        "-frames:v", "1", "-update", "1",
        "-vf", f"scale='if(gt(iw,ih),min({max_side},iw),-2)':'if(gt(iw,ih),-2,min({max_side},ih))'",
        "-q:v", "3", str(out_jpg),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_jpg.exists() and out_jpg.stat().st_size > 1000


def _build_v82_dataset(
    sam3_model,
    sam3_proc,
    device: torch.device,
    cache_dir: Path,
    on_status,
) -> list[dict[str, Any]]:
    """Build comprehensive v8.2 universal Ref-ID dataset:
    - All 337 v8.1 universal pairs (people + objects + 2-obj collages)
    - Fresh hard-domain positive pairs (dark actor scenes, dance crowds, anime 2D, extra products)
    - ~35% Hard Negatives of Absence (Ref Person A vs Target Person B/C, Object A vs Object B, cross-domain)
    - 7-language prompts (EN/PT/ES/FR/DE/JA/ZH)
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "v82_universal_absence_pairs.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if len(data) >= 500:
            on_status("loading", f"Loaded {len(data)} cached v8.2 universal + absence pairs", 12, str(cache_file.name))
            return data

    rng = random.Random(2026082)
    positives: list[dict[str, Any]] = []

    # 1) Load all 337 cached v8.1 universal pairs
    v81_cache = Path("/home/alissonerdx/LatentFlow/workspace/datasets/molmo3_sam31_v81_universal/v81_universal_pairs.json")
    if v81_cache.exists():
        for p in json.loads(v81_cache.read_text(encoding="utf-8")):
            en_c = p.get("en_concept", "person")
            item = dict(p)
            item["is_absent"] = False
            item["variants"] = CONCEPTS_7LANG.get(en_c, CONCEPTS_7LANG["person"])
            item["domain"] = item.get("domain", "v81_universal")
            positives.append(item)

    on_status("loading", f"Loaded {len(positives)} v8.1 base pairs; mining hard domains...", 6, "datasets")

    # 2) Mine fresh hard-domain positive pairs (actor scenes, full body dance, anime 2D)
    extra_dir = cache_dir / "hard_domain_frames"
    extra_dir.mkdir(parents=True, exist_ok=True)

    domain_sources = [
        ("actor_dark", Path("/mnt/d/Datasets/Clips/search/videos/actor scene"), "person", 50),
        ("dance_crowd", Path("/mnt/d/Datasets/Clips/search/videos/full body dance"), "person", 50),
        ("solo_dance", Path("/mnt/d/Datasets/Clips/search/videos/solo dance video"), "person", 35),
        ("full_body", Path("/mnt/d/Datasets/Clips/search/videos/full body"), "person", 45),
        ("anime_2d", Path("/mnt/d/Datasets/anim400k_video_clips"), "person", 50),
        ("4k_selected", Path("/mnt/d/Datasets/4k/selecteds"), "person", 30),
    ]

    mined_extra = 0
    for dom_name, src_root, en_concept, max_vids in domain_sources:
        if not src_root.is_dir():
            continue
        if dom_name == "anime_2d":
            vids = [p for p in sorted(src_root.glob("*/*.mp4")) if p.name not in HELD_OUT_VIDEOS]
        else:
            vids = [p for p in sorted(src_root.glob("*.mp4")) if p.name not in HELD_OUT_VIDEOS]
        rng.shuffle(vids)
        for vi, vp in enumerate(vids[:max_vids]):
            f0 = extra_dir / f"{dom_name}_{vi:03d}_a.jpg"
            f1 = extra_dir / f"{dom_name}_{vi:03d}_b.jpg"
            if not _extract_video_frame(vp, f0, 0.8):
                continue
            has_f1 = _extract_video_frame(vp, f1, 2.2)
            tgt_path = f1 if has_f1 else f0
            try:
                im_ref = Image.open(f0).convert("RGB")
                im_tgt = Image.open(tgt_path).convert("RGB")
            except Exception:
                continue
            with torch.inference_mode():
                st_r = sam3_proc.set_image(im_ref)
                st_r = sam3_proc.set_text_prompt(en_concept, st_r)
                boxes_r = st_r.get("boxes")
                scores_r = st_r.get("scores")
                if boxes_r is None or len(boxes_r) == 0 or float(scores_r.max().item()) < 0.45:
                    continue
                br = boxes_r[int(scores_r.argmax().item())].float().cpu().tolist()
                rw, rh = im_ref.size
                x0, y0, x1, y1 = [int(max(0, v)) for v in br]
                x1, y1 = min(rw, x1), min(rh, y1)
                if (x1 - x0) < 28 or (y1 - y0) < 28:
                    continue

                st_t = sam3_proc.set_image(im_tgt)
                st_t = sam3_proc.set_text_prompt(en_concept, st_t)
                boxes_t = st_t.get("boxes")
                scores_t = st_t.get("scores")
                if boxes_t is None or len(boxes_t) == 0 or float(scores_t.max().item()) < 0.45:
                    continue
                bt = boxes_t[int(scores_t.argmax().item())].float().cpu().tolist()
                tw, th = im_tgt.size
                cx = ((bt[0] + bt[2]) * 0.5) / max(1, tw)
                cy = ((bt[1] + bt[3]) * 0.5) / max(1, th)
                bw = (bt[2] - bt[0]) / max(1, tw)
                bh = (bt[3] - bt[1]) / max(1, th)
                if bw < 0.05 or bh < 0.05:
                    continue

            positives.append(
                {
                    "ref_image": str(f0),
                    "crop_box": [x0, y0, x1, y1],
                    "target_image": str(tgt_path),
                    "gt_box_cxcywh": [cx, cy, bw, bh],
                    "en_concept": en_concept,
                    "variants": CONCEPTS_7LANG[en_concept],
                    "is_absent": False,
                    "domain": dom_name,
                }
            )
            mined_extra += 1

            # Also mine small accessories (watch, glasses, hat, phone, bag, shoes) from real-world human frames!
            if dom_name in ("actor_dark", "full_body", "4k_selected") and (vi % 2 == 0):
                acc_c = rng.choice(SMALL_ACCESSORY_CONCEPTS)
                with torch.inference_mode():
                    st_ar = sam3_proc.set_image(im_ref)
                    st_ar = sam3_proc.set_text_prompt(acc_c, st_ar)
                    b_ar, s_ar = st_ar.get("boxes"), st_ar.get("scores")
                    if b_ar is not None and len(b_ar) > 0 and float(s_ar.max().item()) >= 0.45:
                        bra = b_ar[int(s_ar.argmax().item())].float().cpu().tolist()
                        ax0, ay0, ax1, ay1 = [int(max(0, v)) for v in bra]
                        ax1, ay1 = min(rw, ax1), min(rh, ay1)
                        if (ax1 - ax0) >= 16 and (ay1 - ay0) >= 16:
                            st_at = sam3_proc.set_image(im_tgt)
                            st_at = sam3_proc.set_text_prompt(acc_c, st_at)
                            b_at, s_at = st_at.get("boxes"), st_at.get("scores")
                            if b_at is not None and len(b_at) > 0 and float(s_at.max().item()) >= 0.40:
                                bta = b_at[int(s_at.argmax().item())].float().cpu().tolist()
                                acx = ((bta[0] + bta[2]) * 0.5) / max(1, tw)
                                acy = ((bta[1] + bta[3]) * 0.5) / max(1, th)
                                abw = (bta[2] - bta[0]) / max(1, tw)
                                abh = (bta[3] - bta[1]) / max(1, th)
                                positives.append(
                                    {
                                        "ref_image": str(f0),
                                        "crop_box": [ax0, ay0, ax1, ay1],
                                        "target_image": str(tgt_path),
                                        "gt_box_cxcywh": [acx, acy, abw, abh],
                                        "en_concept": acc_c,
                                        "variants": CONCEPTS_7LANG[acc_c],
                                        "is_absent": False,
                                        "domain": f"small_acc_{acc_c}",
                                    }
                                )
                                mined_extra += 1

    on_status("loading", f"Mined +{mined_extra} hard-domain positives; building absence hard negatives...", 10, f"total_pos={len(positives)}")

    # 3) Construct Hard Negatives of Absence (~38% of positives -> ~30% of final dataset)
    person_pos = [p for p in positives if p.get("en_concept") == "person"]
    object_pos = [p for p in positives if p.get("en_concept") != "person"]
    negatives: list[dict[str, Any]] = []

    # 3a) Same-category Person A (ref) vs Person B/C/D (target from DIFFERENT video/image, dark/actor scenes heavily weighted!)
    n_person_neg = min(240, len(person_pos))
    for _ in range(n_person_neg):
        a = rng.choice(person_pos)
        b = rng.choice(person_pos)
        # Ensure strictly different source image/video stem so Person A is truly absent from Target B
        if Path(a["ref_image"]).stem[:10] == Path(b["target_image"]).stem[:10]:
            continue
        negatives.append(
            {
                "ref_image": a["ref_image"],
                "crop_box": a["crop_box"],
                "target_image": b["target_image"],
                "gt_box_cxcywh": [0.5, 0.5, 0.0, 0.0],
                "en_concept": "person",
                "variants": CONCEPTS_7LANG["person"],
                "is_absent": True,
                "domain": "hard_neg_person_absent",
            }
        )

    # 3b) Same-category or cross-object Object A (ref) vs Object B (target without A)
    n_obj_neg = min(140, len(object_pos))
    for _ in range(n_obj_neg):
        a = rng.choice(object_pos)
        b = rng.choice(object_pos)
        if Path(a["ref_image"]).stem[:10] == Path(b["target_image"]).stem[:10]:
            continue
        en_c = a.get("en_concept", "bottle")
        negatives.append(
            {
                "ref_image": a["ref_image"],
                "crop_box": a["crop_box"],
                "target_image": b["target_image"],
                "gt_box_cxcywh": [0.5, 0.5, 0.0, 0.0],
                "en_concept": en_c,
                "variants": CONCEPTS_7LANG.get(en_c, CONCEPTS_7LANG["bottle"]),
                "is_absent": True,
                "domain": "hard_neg_object_absent",
            }
        )

    # 3c) Cross-domain absence (Person Ref vs Object-only scene, Object Ref vs Person-only scene)
    for _ in range(40):
        if person_pos and object_pos:
            a = rng.choice(person_pos)
            b = rng.choice(object_pos)
            negatives.append(
                {
                    "ref_image": a["ref_image"],
                    "crop_box": a["crop_box"],
                    "target_image": b["target_image"],
                    "gt_box_cxcywh": [0.5, 0.5, 0.0, 0.0],
                    "en_concept": "person",
                    "variants": CONCEPTS_7LANG["person"],
                    "is_absent": True,
                    "domain": "hard_neg_cross_domain",
                }
            )

    all_pairs = positives + negatives
    cache_file.write_text(json.dumps(all_pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    on_status(
        "loading",
        f"Dataset v8.2 ready: {len(positives)} positives + {len(negatives)} absence hard negatives = {len(all_pairs)} pairs",
        14,
        "7 languages",
    )
    return all_pairs


def _train_supersam_v82_sync(
    *,
    base_key: Path,
    out_path: Path,
    steps: int,
    lr_bridge: float,
    lr_lora: float,
    adapter_blocks: int,
    rank: int,
    grad_accum: int,
    validate_every: int,
    device: torch.device,
    should_stop,
    on_step,
    on_val,
    on_status,
) -> dict[str, Any]:
    _ensure_sam3_deps()
    from train_v6_multimodal_bridge import dice_loss, load_molmo_with_key, load_sam3
    from train_v8_instance_bridge import (
        Molmo3InstanceBridge,
        augment_ref,
        extract_ref_and_tgt_l28,
        sam3_forward_with_geo_feats,
    )

    on_status("loading", "Loading SAM 3.1 Multiplex teacher...", 2, str(device))
    sam3_model, sam3_proc = load_sam3(device)

    cache_dir = Path("/mnt/c/Models/supersam_v82_dataset")
    pairs = _build_v82_dataset(sam3_model, sam3_proc, device, cache_dir, on_status)

    rng = random.Random(2026082)
    pos_all = [p for p in pairs if not p.get("is_absent", False)]
    neg_all = [p for p in pairs if p.get("is_absent", False)]
    rng.shuffle(pos_all)
    rng.shuffle(neg_all)

    val_pos = pos_all[:32]
    val_neg = neg_all[:24]
    train_pos = pos_all[32:]
    train_neg = neg_all[24:]
    train_pairs = train_pos + train_neg
    rng.shuffle(train_pairs)

    on_status(
        "loading",
        f"Split ready: {len(train_pos)} pos + {len(train_neg)} neg train | {len(val_pos)} pos + {len(val_neg)} neg val",
        16,
        "caching concepts",
    )

    with torch.no_grad():
        vis_txt = sam3_model.backbone.forward_text(["visual"], device=str(device))
        vis_txt = {k: v.detach().clone() for k, v in vis_txt.items()}
        en_clip_cache = {}
        for en in CONCEPTS_7LANG.keys():
            out = sam3_model.backbone.forward_text([en], device=str(device))
            lf = out["language_features"][:, 0, :].float().detach().cpu().clone()
            lm = out["language_mask"][0].detach().cpu().clone()
            en_clip_cache[en] = {
                "valid_states": lf[~lm],
                "full_out": {k: v.detach().cpu().clone() for k, v in out.items()},
            }
        sam3_bos = en_clip_cache["person"]["valid_states"][0:1].to(device)
        ndtype = vis_txt["language_features"].dtype

    on_status("loading", f"Loading Molmo-3 4B & warm-starting from {base_key.name}...", 20, f"blocks={adapter_blocks} r={rank}")
    molmo_model, molmo_proc, key_obj, layer_attr, blocks, target_layer, adapters, lora_params, proj, d_mean, t_mean = (
        load_molmo_with_key(base_key, device, adapter_blocks, rank)
    )
    bridge = Molmo3InstanceBridge(donor_dim=2560, sam_dim=256, mid_dim=256).to(device)
    with safe_open(str(base_key), framework="pt", device="cpu") as f:
        base_meta = f.metadata() or {}
        b_sd = {k[len("instance_bridge."):]: f.get_tensor(k) for k in f.keys() if k.startswith("instance_bridge.")}
    if b_sd:
        bridge.load_state_dict(b_sd, strict=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": list(bridge.parameters()), "lr": lr_bridge, "weight_decay": 0.01},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
            {"params": [proj, t_mean], "lr": 1e-5, "weight_decay": 0.0},
        ]
    )
    all_trainable = list(bridge.parameters()) + list(lora_params) + [proj, t_mean]
    warmup = max(12, steps // 15)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        p = float(s - warmup) / float(max(1, steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    img_backbone_cache: dict[str, dict] = {}
    img_pil_cache: dict[str, Image.Image] = {}

    def get_target_img_and_bb(img_path: str):
        if img_path not in img_pil_cache:
            im = Image.open(img_path).convert("RGB")
            if max(im.size) > 640:
                sc = 640.0 / max(im.size)
                im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
            img_pil_cache[img_path] = im
        if img_path not in img_backbone_cache:
            with torch.inference_mode():
                st = sam3_proc.set_image(img_pil_cache[img_path])
                bb = {
                    k: (
                        v.detach().cpu()
                        if torch.is_tensor(v)
                        else [x.detach().cpu() if torch.is_tensor(x) else x for x in v]
                        if isinstance(v, list)
                        else v
                    )
                    for k, v in st["backbone_out"].items()
                    if not k.startswith("language_")
                }
                img_backbone_cache[img_path] = bb
        bb_cpu = img_backbone_cache[img_path]
        bb_gpu = {
            k: (
                v.to(device).clone()
                if torch.is_tensor(v)
                else [x.to(device).clone() if torch.is_tensor(x) else x for x in v]
                if isinstance(v, list)
                else v
            )
            for k, v in bb_cpu.items()
        }
        return img_pil_cache[img_path], bb_gpu

    def run_sample(sample: dict[str, Any], prompt_text: str, augment: bool = True):
        tgt_img, bb_gpu = get_target_img_and_bb(sample["target_image"])
        if sample.get("crop_box") is not None:
            raw_ref = Image.open(sample["ref_image"]).convert("RGB")
            x0, y0, x1, y1 = sample["crop_box"]
            ref_img = raw_ref.crop((x0, y0, x1, y1))
        else:
            ref_img = Image.open(sample["ref_image"]).convert("RGB")
        if augment:
            ref_img = augment_ref(ref_img, rng)
        elif max(ref_img.size) > 384:
            sc = 384.0 / max(ref_img.size)
            ref_img = ref_img.resize((int(ref_img.width * sc), int(ref_img.height * sc)), Image.LANCZOS)

        en_c = sample.get("en_concept", "person")
        if en_c not in en_clip_cache:
            en_c = "person"
        is_absent = bool(sample.get("is_absent", False))

        with torch.no_grad():
            t_bb = dict(bb_gpu)
            t_bb.update(vis_txt)
            _, img_feats, img_pos_embeds, vis_feat_sizes = sam3_model._get_img_feats(t_bb, sam3_proc.find_stage.img_ids)
            sam_img_feat = img_feats[-1].detach().clone()
            sam_pos_emb = img_pos_embeds[-1].detach().clone()
            sam_hw = tuple(vis_feat_sizes[-1])

            # Native SAM 3.1 English concept teacher for language_features preservation
            c_bb = dict(bb_gpu)
            for k, v in en_clip_cache[en_c]["full_out"].items():
                c_bb[k] = v.to(device)
            c_out = sam3_model.forward_grounding(
                backbone_out=c_bb,
                find_input=sam3_proc.find_stage,
                geometric_prompt=sam3_model._get_dummy_prompt(),
                find_target=None,
            )
            c_logits = c_out["pred_logits"].float().detach()
            c_pres = c_out["presence_logit_dec"].float().detach() if "presence_logit_dec" in c_out else None

            if not is_absent:
                gt_box = torch.tensor(sample["gt_box_cxcywh"], dtype=torch.float32, device=device).view(1, 1, 4)
                gt_prompt = sam3_model._get_dummy_prompt()
                gt_prompt.append_boxes(gt_box, torch.ones((1, 1), dtype=torch.long, device=device))
                target_geo_feats, _ = sam3_model.geometry_encoder(
                    geo_prompt=gt_prompt, img_feats=img_feats, img_sizes=vis_feat_sizes, img_pos_embeds=img_pos_embeds
                )
                target_geo_feats = target_geo_feats.float().detach()
                t_out = sam3_forward_with_geo_feats(sam3_model, t_bb, sam3_proc.find_stage, target_geo_feats)
                t_logits = t_out["pred_logits"].float().detach()
                t_masks = t_out["pred_masks"].float().detach()
                t_pres = t_out["presence_logit_dec"].float().detach() if "presence_logit_dec" in t_out else None
                t_pres_p = t_pres.sigmoid().unsqueeze(1) if t_pres is not None else 1.0
                t_probs = t_logits.sigmoid() * t_pres_p
                best_t_q = int(t_probs.squeeze(-1)[0].argmax().item())
                gt_mask_14 = F.interpolate(
                    t_masks[0:1, best_t_q : best_t_q + 1].sigmoid(), size=(14, 14), mode="bilinear", align_corners=False
                ).detach()
                gt_mask_full = (t_masks[0, best_t_q].sigmoid() > 0.5).float().detach()
            else:
                target_geo_feats = None
                gt_mask_14 = torch.zeros((1, 1, 14, 14), dtype=torch.float32, device=device)
                gt_mask_full = None

        # Fast-video Motion Blur augmentation (25% of training steps on target image seen by Molmo-3,
        # while keeping sharp SAM 3.1 GT mask so L28 + InstanceBridge stays locked during fast motion!)
        tgt_molmo_img = tgt_img
        if augment and (rng.random() < 0.25):
            tgt_molmo_img = tgt_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.6)))

        # Single forward pass through Molmo-3 4B L28
        h_ref, h_tgt, h_prompt = extract_ref_and_tgt_l28(
            molmo_model, blocks, molmo_proc, ref_img, tgt_molmo_img, prompt_text, target_layer, device
        )
        pred_geo_feats, attn_logits_14 = bridge(h_ref, h_tgt, h_prompt, sam_img_feat, sam_pos_emb, sam_hw)

        # Multilingual language_features anchor + 25% Pure Ref-Only (h_ref.mean) supervision!
        use_ref_only_lang = (not is_absent) and augment and (rng.random() < 0.25)
        h_lang_in = h_ref.mean(dim=0, keepdim=True) if use_ref_only_lang else h_prompt
        y_lang = (h_lang_in - d_mean) @ proj + t_mean
        seq_lang = torch.cat([sam3_bos, y_lang], dim=0).unsqueeze(1).to(dtype=ndtype)
        S = seq_lang.shape[0]
        s_lang_bb = dict(bb_gpu)
        s_lang_bb["language_features"] = seq_lang
        s_lang_bb["language_mask"] = torch.zeros((1, S), dtype=torch.bool, device=device)
        s_lang_bb["language_embeds"] = seq_lang
        s_lang_out = sam3_model.forward_grounding(
            backbone_out=s_lang_bb,
            find_input=sam3_proc.find_stage,
            geometric_prompt=sam3_model._get_dummy_prompt(),
            find_target=None,
        )
        loss_lang = F.mse_loss(s_lang_out["pred_logits"].float(), c_logits)
        if c_pres is not None and "presence_logit_dec" in s_lang_out:
            loss_lang = loss_lang + 0.5 * F.mse_loss(s_lang_out["presence_logit_dec"].float(), c_pres)

        if is_absent:
            # ABSENCE HARD NEGATIVE: crush ALL 196 patches AND suppress any corner/peak spike!
            probs_14 = attn_logits_14.sigmoid()
            loss_abs_bce = F.binary_cross_entropy_with_logits(attn_logits_14, gt_mask_14)
            loss_abs_peak = probs_14.max()
            loss_abs_top4 = probs_14.flatten().topk(4).values.mean()
            total_loss = 1.8 * loss_abs_bce + 2.5 * loss_abs_peak + 1.5 * loss_abs_top4 + 0.20 * loss_lang
            return total_loss, {
                "is_absent": True,
                "heat_peak": float(probs_14.max().item()),
                "heat_mean": float(probs_14.mean().item()),
            }
        else:
            # POSITIVE REF-ID: crisp 14x14 attention + geo_feats alignment + multilingual language anchor
            loss_heat_bce = F.binary_cross_entropy_with_logits(attn_logits_14, gt_mask_14)
            loss_heat_dice = dice_loss(attn_logits_14, gt_mask_14)
            loss_geo = F.mse_loss(pred_geo_feats.float(), target_geo_feats)
            total_loss = 1.5 * loss_heat_bce + 1.5 * loss_heat_dice + 0.4 * loss_geo + 0.30 * loss_lang

            # Compute gated mask IoU metric (no grad)
            with torch.no_grad():
                heat_t = attn_logits_14[0, 0].sigmoid()
                heat_iou = float(
                    (((heat_t > 0.45).float() * (gt_mask_14[0, 0] > 0.45).float()).sum()
                     / (((heat_t > 0.45).float() + (gt_mask_14[0, 0] > 0.45).float()).clamp(max=1.0).sum().clamp(min=1.0))).item()
                )
                s_pres = s_lang_out["presence_logit_dec"].sigmoid().unsqueeze(1) if "presence_logit_dec" in s_lang_out else 1.0
                s_probs = (s_lang_out["pred_logits"].sigmoid() * s_pres).squeeze(-1)[0]
                s_masks = s_lang_out["pred_masks"][0].sigmoid()
                keep = (s_probs >= 0.30).nonzero(as_tuple=False).squeeze(-1)
                mask_iou = 0.0
                if keep.numel() > 0:
                    heat_up = F.interpolate(heat_t[None, None], size=s_masks.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                    cm = (s_masks[keep] > 0.5).float()
                    m_area = cm.sum(dim=(-2, -1)).clamp(min=1.0)
                    inter = (cm * heat_up[None]).sum(dim=(-2, -1))
                    l28_f1 = (2.0 * inter) / (m_area + heat_up.sum().clamp(min=1.0))
                    joint = 0.20 * s_probs[keep] + 0.80 * l28_f1
                    best_q = int(keep[joint.argmax()].item())
                    pred_m = (s_masks[best_q] > 0.5).float()
                    inter_m = (pred_m * gt_mask_full).sum()
                    union_m = (pred_m + gt_mask_full).clamp(max=1.0).sum().clamp(min=1.0)
                    mask_iou = float((inter_m / union_m).item())
            return total_loss, {
                "is_absent": False,
                "mask_iou": mask_iou,
                "heat_iou": heat_iou,
                "heat_peak": float(attn_logits_14.sigmoid().max().item()),
            }

    def run_validation() -> dict[str, float]:
        bridge.eval()
        pos_ious, pos_heats, pos_peaks = [], [], []
        neg_peaks, neg_fps = [], []
        with torch.no_grad():
            for sp in val_pos:
                pr = sp["variants"][0]
                _, info = run_sample(sp, pr, augment=False)
                pos_ious.append(info["mask_iou"])
                pos_heats.append(info["heat_iou"])
                pos_peaks.append(info["heat_peak"])
            for sn in val_neg:
                pr = sn["variants"][0]
                _, info = run_sample(sn, pr, augment=False)
                neg_peaks.append(info["heat_peak"])
                neg_fps.append(1.0 if info["heat_peak"] >= 0.45 else 0.0)
        bridge.train()
        pos_iou = float(sum(pos_ious) / max(1, len(pos_ious)))
        pos_heat = float(sum(pos_heats) / max(1, len(pos_heats)))
        neg_peak = float(sum(neg_peaks) / max(1, len(neg_peaks)))
        neg_fp = float(sum(neg_fps) / max(1, len(neg_fps)))
        score = pos_iou - 0.50 * neg_fp - 0.15 * neg_peak
        return {
            "pos_mask_iou": pos_iou,
            "pos_heat_iou": pos_heat,
            "pos_peak": float(sum(pos_peaks) / max(1, len(pos_peaks))),
            "neg_max_peak": neg_peak,
            "neg_fp_rate": neg_fp,
            "composite_score": score,
        }

    def save_checkpoint(val_metrics: dict[str, float], step_idx: int) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        scale_val = float(key_obj.scale)
        R_save = (proj.detach().float().cpu() / max(1e-8, scale_val)).to(torch.float32)
        tensors = {
            "R": R_save,
            "scale": torch.tensor(scale_val, dtype=torch.float32),
            "donor_mean": d_mean.detach().float().cpu(),
            "target_mean": t_mean.detach().float().cpu(),
        }
        for name, mod in adapters:
            tensors[f"te_lora.{name}.lora_A"] = mod.lora_down.detach().float().cpu()
            tensors[f"te_lora.{name}.lora_B"] = mod.lora_up.detach().float().cpu()
        for k, v in bridge.state_dict().items():
            tensors[f"instance_bridge.{k}"] = v.detach().float().cpu()
        meta = dict(base_meta)
        meta.update(
            {
                "variant": "pk_lora_supersam_v82_universal_absence",
                "v82_best_step": str(step_idx),
                "v82_val_pos_mask_iou": f"{val_metrics['pos_mask_iou']:.4f}",
                "v82_val_pos_heat_iou": f"{val_metrics['pos_heat_iou']:.4f}",
                "v82_val_neg_max_peak": f"{val_metrics['neg_max_peak']:.4f}",
                "v82_val_neg_fp_rate": f"{val_metrics['neg_fp_rate']:.4f}",
                "has_instance_bridge": "true",
                "has_absence_negatives": "true",
                "languages": "en,pt,es,fr,de,ja,zh",
            }
        )
        save_file(tensors, str(out_path), metadata=meta)

    # Step 0 baseline validation
    on_status("loading", "Running baseline v8.1 validation (pos + absence hard negatives)...", 24, "step 0")
    base_val = run_validation()
    on_val(0, base_val)
    best_score = base_val["composite_score"]
    save_checkpoint(base_val, 0)

    # Training loop
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    ema_loss = None
    best_metrics = dict(base_val)

    for step in range(1, steps + 1):
        if should_stop():
            break
        t0 = time.perf_counter()
        step_loss_val = 0.0
        for acc_i in range(grad_accum):
            # Balanced sampling: ~65% positive, ~35% absence hard negative
            if train_neg and rng.random() < 0.35:
                sample = rng.choice(train_neg)
            else:
                sample = rng.choice(train_pos)
            prompt_text = rng.choice(sample["variants"])
            loss, _ = run_sample(sample, prompt_text, augment=True)
            (loss / float(grad_accum)).backward()
            step_loss_val += float(loss.item()) / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step_ms = (time.perf_counter() - t0) * 1000.0
        ema_loss = step_loss_val if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss_val)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        on_step(step, step_loss_val, ema_loss, cur_lr, grad_norm, step_ms)

        if step % validate_every == 0 or step == steps:
            vm = run_validation()
            on_val(step, vm)
            if vm["composite_score"] > best_score:
                best_score = vm["composite_score"]
                best_metrics = dict(vm)
                save_checkpoint(vm, step)

    return best_metrics


async def run_supersam_v82_workflow(session, plan, node, broadcast, emit_log, reporter) -> bool:
    root = Path(__file__).resolve().parents[3]
    params = node.params

    def _resolve(name: str, default: str = "") -> Path:
        raw = str(params.get(name) or default).strip()
        p = Path(raw).expanduser()
        return p if p.is_absolute() else (root / p)

    base_key = _resolve(
        "text_base_key_path",
        "./workspace/platos_keys/molmo3_4b_pk_v81_universal_sam31_256d.safetensors",
    )
    out_path = _resolve(
        "output_path",
        "./workspace/platos_keys/molmo3_4b_pk_v82_universal_absence_sam31_256d.safetensors",
    )
    steps = max(20, int(params.get("text_adapter_steps") or 600))
    lr_bridge = float(params.get("text_proj_lr") or 1.2e-4)
    lr_lora = float(params.get("text_adapter_lr") or 1.5e-5)
    adapter_blocks = max(1, int(params.get("text_adapter_blocks") or 8))
    grad_accum = max(1, int(params.get("text_grad_accum") or 4))
    validate_every = max(10, int(params.get("text_validate_every") or 50))
    lora_node = next((n for n in plan.nodes_by_id.values() if n.type == "lora_adapter"), None)
    rank = int((lora_node.params if lora_node else {}).get("rank", 32))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loop = asyncio.get_running_loop()

    def send(coro):
        asyncio.run_coroutine_threadsafe(coro, loop).result()

    async def _emit_step(step: int, loss: float, ema: float, lr: float, grad_norm: float, step_ms: float):
        event = {
            "type": "step_metrics",
            "tab_id": session.tab_id,
            "run_id": session.run_id,
            "step": step,
            "max_steps": steps,
            "loss": loss,
            "lr": lr,
            "grad_norm": grad_norm,
            "step_ms": step_ms,
            "per_node": {
                node.id: {
                    "primary_label": "SuperSAM v8.2 Loss",
                    "primary_value": f"{ema:.4f}",
                    "chart_key": "loss",
                    "chart_value": loss,
                    "details": {"ema_loss": round(ema, 4), "step_ms": round(step_ms, 1)},
                }
            },
        }
        session.metrics.append(event)
        db_insert_metric(session.run_id, step=step, loss=loss, lr=lr, grad_norm=grad_norm, step_ms=step_ms)
        db_update_run_progress(session.run_id, current_step=step, max_steps=steps, loss=loss)
        await broadcast(event)
        if step == 1 or step % 10 == 0:
            await emit_log(
                session,
                "info",
                f"[SuperSAM v8.2] Step {step}/{steps} | loss={loss:.4f} (ema={ema:.4f}) | lr={lr:.2e} | {step_ms:.0f}ms",
            )

    async def _emit_val(step: int, vm: dict[str, float]):
        await emit_log(
            session,
            "info",
            f"[SuperSAM v8.2 VAL step {step}/{steps}] "
            f"pos_mask_IoU={vm['pos_mask_iou']*100:.1f}% | pos_heat_IoU={vm['pos_heat_iou']*100:.1f}% | "
            f"neg_max_peak={vm['neg_max_peak']:.3f} | neg_FP_rate={vm['neg_fp_rate']*100:.1f}% | "
            f"score={vm['composite_score']:.4f}",
        )

    await emit_log(
        session,
        "info",
        f"[SuperSAM v8.2] Starting Universal + Absence Hard-Negative training ({steps} steps, grad_accum={grad_accum}, 7 languages) → {out_path.name}",
    )

    best = await asyncio.to_thread(
        _train_supersam_v82_sync,
        base_key=base_key,
        out_path=out_path,
        steps=steps,
        lr_bridge=lr_bridge,
        lr_lora=lr_lora,
        adapter_blocks=adapter_blocks,
        rank=rank,
        grad_accum=grad_accum,
        validate_every=validate_every,
        device=device,
        should_stop=session.stop_event.is_set,
        on_step=lambda s, l, ema, lr, gn, ms: (reporter.clear() if s == 1 else None, send(_emit_step(s, l, ema, lr, gn, ms))),
        on_val=lambda s, vm: send(_emit_val(s, vm)),
        on_status=lambda phase, msg, pct, detail="": reporter.report(phase, msg, pct, detail, force=True, log_line=True),
    )

    await emit_log(
        session,
        "info",
        f"[SuperSAM v8.2] DONE! Best validated key saved → {out_path} | "
        f"pos_mask_IoU={best['pos_mask_iou']*100:.1f}% | neg_max_peak={best['neg_max_peak']:.3f} | neg_FP={best['neg_fp_rate']*100:.1f}%",
    )
    await CheckpointSyncEngine(plan, session, emit_log).sync_checkpoint(out_path, is_final=True)
    return True
