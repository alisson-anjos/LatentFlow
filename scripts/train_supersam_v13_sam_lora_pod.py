#!/usr/bin/env python3
"""SuperSAM v13: SAM 3.1 DETR Decoder LoRA + Decoupled 28x28 Open-World Spatial Bridge Trainer (A100 80GB BF16).

Teaches SAM 3.1's DETR prompt-reading decoder (via zero-init mergeable LoRA on nn.Linear layers)
to natively interpret Molmo-3 4B's pure internal states, while keeping:
  - SAM 3.1 Vision Backbone, Pixel Decoder & Video Tracker 100% FROZEN (preserves razor-sharp 1008x1008 edges & tracking)
  - v10.4 Ref-Only branch & v9.2 R / te_lora 100% FROZEN bit-exact
  - Zero inference overhead once merged into sam3.detector.* weights!
"""

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "backend"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from latentflow.training.platos_spatial_grounding import (
    LOW_RES_TOKEN_ID,
    MultiLayerFusion,
    _ensure_sam3_importable,
    dice_loss,
    load_sam3_teacher,
    sam3_forward_with_geo_feats,
)
from train_supersam_v12_pod import (
    UnifiedMolmo3BridgeV12,
    _FrozenLoRALinear,
    forward_capture_layers,
    rasterize_mask,
)

GROUND_TEMPLATES = [
    "{q}",
    "Point to {q}.",
    "Locate {q}.",
    "Segment {q}.",
    "Find {q} in this image.",
]


class TrainableLoRALinear(nn.Module):
    """Zero-initialized mergeable LoRA wrapper for SAM 3.1 DETR decoder nn.Linear layers."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(max(1, self.rank))
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((self.rank, in_f), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((out_f, self.rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        delta = (self.lora_b @ self.lora_a) * self.scale
        return self.base.weight + delta.to(dtype=self.base.weight.dtype)

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(dtype=out.dtype)


SAM_DECODER_LORA_PATTERNS = (
    "dot_prod_scoring.hs_proj",
    "dot_prod_scoring.prompt_proj",
    "dot_prod_scoring.prompt_mlp.layers.",
    "transformer.decoder.layers.",
    "segmentation_head.cross_attend_prompt.out_proj",
    "segmentation_head.mask_predictor.mask_embed.layers.",
)

SAM_DECODER_LORA_EXCLUDES = (
    "backbone",
    "tracker",
    "pixel_decoder",
    "norm",
    "bbox_embed",
    "boxRPB",
)


def inject_sam3_decoder_lora(sam3_model: nn.Module, rank: int = 16, alpha: float = 32.0) -> dict[str, TrainableLoRALinear]:
    """Wrap targeted SAM 3.1 detector nn.Linear layers with zero-init mergeable LoRA."""
    injected: dict[str, TrainableLoRALinear] = {}
    for name, mod in list(sam3_model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(ex in name for ex in SAM_DECODER_LORA_EXCLUDES):
            continue
        if not any(pat in name for pat in SAM_DECODER_LORA_PATTERNS):
            continue
        # For transformer.decoder.layers.*, target prompt/image cross-attn out_proj and FFN
        if "transformer.decoder.layers." in name:
            if not any(s in name for s in ("ca_text.out_proj", "cross_attn.out_proj", "linear1", "linear2")):
                continue
        parts = name.split(".")
        parent = sam3_model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        wrapper = TrainableLoRALinear(mod, rank=rank, alpha=alpha)
        setattr(parent, parts[-1], wrapper)
        injected[name] = wrapper
    return injected


def load_dataset_records(dataset_arg: str, img_cache_dir: Path) -> list[dict]:
    p = Path(dataset_arg)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))

    from datasets import load_dataset

    img_cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = img_cache_dir / "manifest.json"
    if manifest.exists():
        print(f"[v13] Using cached dataset manifest {manifest}", flush=True)
        return json.loads(manifest.read_text(encoding="utf-8"))

    print(f"[v13] Downloading HF Parquet dataset {dataset_arg} -> {img_cache_dir}...", flush=True)
    ds = load_dataset(dataset_arg, split="train")
    records = []
    for i, row in enumerate(ds):
        img_p = img_cache_dir / f"img_{i:06d}.jpg"
        if not img_p.exists():
            row["image"].convert("RGB").save(img_p, quality=92)
        ml = {}
        for lc in ("pt", "es", "zh", "ja"):
            val = str(row.get(f"ml_{lc}") or "").strip()
            if val:
                ml[lc] = val
        poly = row.get("poly_norm")
        records.append({
            "source": str(row.get("source") or dataset_arg),
            "image": str(img_p),
            "expressions": [str(e) for e in (row.get("expressions") or []) if str(e).strip()],
            "ml_expressions": ml,
            "bbox_cxcywh": [float(x) for x in row["bbox_cxcywh"]],
            "poly_norm": [float(x) for x in poly] if poly else None,
        })
    manifest.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    print(f"[v13] Materialized {len(records)} records to {img_cache_dir}", flush=True)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Alissonerdx/SuperSAM-v12-dataset")
    ap.add_argument("--img_cache", default="/dev/shm/v13_dataset_cache")
    ap.add_argument("--warm_start", required=True, help="v12 Plato's Key .safetensors")
    ap.add_argument("--molmo_dir", default="allenai/Molmo3-4B")
    ap.add_argument("--sam3_ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log_jsonl", default="/dev/shm/v13_train_log.jsonl")
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr_bridge", type=float, default=6e-5)
    ap.add_argument("--lr_sam_lora", type=float, default=2.5e-5)
    ap.add_argument("--sam_lora_rank", type=int, default=16)
    ap.add_argument("--sam_lora_alpha", type=float, default=32.0)
    ap.add_argument("--validate_every", type=int, default=100)
    args = ap.parse_args()

    device = torch.device("cuda")
    rng = random.Random(2026)
    _ensure_sam3_importable()

    records = load_dataset_records(args.dataset, Path(args.img_cache))
    rng.shuffle(records)
    val_en = records[:120]
    train_recs = records[120:]
    val_ml = [r for r in val_en if r.get("ml_expressions")][:60]
    if len(val_ml) < 40:
        extra_ml = [r for r in train_recs if r.get("ml_expressions")][:40]
        val_ml = (val_ml + extra_ml)[:60]
    print(f"[v13] Dataset: {len(train_recs)} train | {len(val_en)} val_en | {len(val_ml)} val_ml", flush=True)

    # 1. Load warm-start v12 key
    with safe_open(args.warm_start, framework="pt", device="cpu") as f:
        ws_meta = dict(f.metadata() or {})
        ws_sd = {k: f.get_tensor(k) for k in f.keys()}
    donor_layers = json.loads(ws_meta.get("donor_layers", "[16, 22, 28]"))

    # 2. Load frozen Molmo-3 4B BF16 + baked v9.2 te_lora
    print(f"[v13] Loading Molmo-3 4B BF16 from {args.molmo_dir}...", flush=True)
    molmo_proc = AutoProcessor.from_pretrained(args.molmo_dir, trust_remote_code=True)
    molmo_model = AutoModelForImageTextToText.from_pretrained(
        args.molmo_dir, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()
    for p in molmo_model.parameters():
        p.requires_grad_(False)

    import re
    from latentflow.training.platos_spatial_grounding import LORA_PATTERN

    tr = getattr(getattr(molmo_model, "model", molmo_model), "transformer", None)
    if tr is not None and hasattr(tr, "blocks"):
        blocks, attr_name = tr.blocks, "blocks"
    else:
        blocks, attr_name = molmo_model.model.language_model.layers, "layers"

    lora_rank = int(ws_meta.get("lora_rank", 32))
    lora_alpha = float(ws_meta.get("lora_alpha", lora_rank))
    n_te_lora = 0
    for b_idx, block in enumerate(blocks):
        for mname, mod in list(block.named_modules()):
            if isinstance(mod, nn.Linear) and re.search(LORA_PATTERN, mname):
                prefix = f"te_lora.{attr_name}.{b_idx}.{mname}"
                if f"{prefix}.lora_A" in ws_sd and f"{prefix}.lora_B" in ws_sd:
                    wrapped = _FrozenLoRALinear(mod, ws_sd[f"{prefix}.lora_A"], ws_sd[f"{prefix}.lora_B"], lora_rank, lora_alpha).to(device)
                    parent = block
                    parts = mname.split(".")
                    for pt in parts[:-1]:
                        parent = getattr(parent, pt)
                    setattr(parent, parts[-1], wrapped)
                    n_te_lora += 1
    print(f"[v13] Mounted {n_te_lora} frozen v9.2 Molmo te_lora layers | layers={donor_layers}", flush=True)

    # 3. Load SAM 3.1 teacher & inject zero-init mergeable DETR Decoder LoRA
    print(f"[v13] Loading SAM 3.1 Multiplex from {args.sam3_ckpt}...", flush=True)
    sam3_model, sam3_proc = load_sam3_teacher(Path(args.sam3_ckpt), device)
    sam3_model.eval()
    for p in sam3_model.parameters():
        p.requires_grad_(False)

    sam_lora_modules = inject_sam3_decoder_lora(sam3_model, rank=args.sam_lora_rank, alpha=args.sam_lora_alpha)
    sam_lora_loaded = 0
    for mod_name, lora_mod in sam_lora_modules.items():
        ak = f"sam_decoder_lora.{mod_name}.lora_a"
        bk = f"sam_decoder_lora.{mod_name}.lora_b"
        if ak in ws_sd and bk in ws_sd:
            with torch.no_grad():
                lora_mod.lora_a.copy_(ws_sd[ak].to(device=device, dtype=torch.float32))
                lora_mod.lora_b.copy_(ws_sd[bk].to(device=device, dtype=torch.float32))
            sam_lora_loaded += 1
    sam_lora_params = [p for m in sam_lora_modules.values() for p in (m.lora_a, m.lora_b)]
    print(
        f"[v13] Injected {len(sam_lora_modules)} SAM 3.1 DETR Decoder LoRA layers "
        f"(warm_loaded={sam_lora_loaded}, r={args.sam_lora_rank}, alpha={args.sam_lora_alpha}, "
        f"{sum(p.numel() for p in sam_lora_params)/1e6:.2f}M trainable params).",
        flush=True,
    )

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        vis_txt = sam3_model.backbone.forward_text(["visual"], device=device)
        vis_txt = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in vis_txt.items()}

    # 4. Load frozen MultiLayerFusion + UnifiedMolmo3BridgeV12 (warm-started from v12!)
    layer_fusion = MultiLayerFusion(num_layers=len(donor_layers), hidden_dim=2560).to(device).eval()
    lf_sd = {k[len("layer_fusion.") :]: v for k, v in ws_sd.items() if k.startswith("layer_fusion.")}
    if lf_sd:
        layer_fusion.load_state_dict(lf_sd, strict=True)
    for p in layer_fusion.parameters():
        p.requires_grad_(False)

    bridge = UnifiedMolmo3BridgeV12(donor_dim=2560, sam_dim=256, mid_dim=256, num_heads=4).to(device)
    ib_sd = {k[len("instance_bridge.") :]: v for k, v in ws_sd.items() if k.startswith("instance_bridge.")}
    missing, unexpected = bridge.load_state_dict(ib_sd, strict=False)
    print(f"[v13] Warm-started bridge from v12 (missing={len(missing)}, unexpected={len(unexpected)}).", flush=True)

    # Freeze Ref-Only branch bit-exact; train ONLY txt_* + txt_sam_refine_28 + SAM 3.1 Decoder LoRA!
    for name, p in bridge.named_parameters():
        if name.startswith("txt_"):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    bridge_params = [p for p in bridge.parameters() if p.requires_grad]
    print(
        f"[v13] Trainable params: bridge_txt={sum(p.numel() for p in bridge_params)/1e6:.2f}M | "
        f"sam_decoder_lora={sum(p.numel() for p in sam_lora_params)/1e6:.2f}M",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": bridge_params, "lr": args.lr_bridge, "weight_decay": 0.01},
            {"params": sam_lora_params, "lr": args.lr_sam_lora, "weight_decay": 0.01},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=2e-6)

    # Bounded LRU cache for PIL images and frozen SAM 3.1 backbone features (RAM-backed)
    bb_cache: OrderedDict[str, tuple[Image.Image, dict]] = OrderedDict()
    MAX_CACHE = 128

    def _to_cpu(v):
        if torch.is_tensor(v):
            return v.detach().cpu()
        if isinstance(v, list):
            return [_to_cpu(x) for x in v]
        if isinstance(v, dict):
            return {k: _to_cpu(x) for k, x in v.items()}
        return v

    def _to_gpu(v):
        if torch.is_tensor(v):
            return v.to(device, non_blocking=True)
        if isinstance(v, list):
            return [_to_gpu(x) for x in v]
        if isinstance(v, dict):
            return {k: _to_gpu(x) for k, x in v.items()}
        return v

    def get_img_and_bb(img_path: str):
        if img_path in bb_cache:
            bb_cache.move_to_end(img_path)
            im, bb_cpu = bb_cache[img_path]
            return im, _to_gpu(bb_cpu)
        im = Image.open(img_path).convert("RGB")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = sam3_proc.set_image(im)
            bb_gpu = st["backbone_out"]
        bb_cache[img_path] = (im, _to_cpu(bb_gpu))
        if len(bb_cache) > MAX_CACHE:
            bb_cache.popitem(last=False)
        return im, bb_gpu

    def extract_text_states(tgt_img: Image.Image, prompt_text: str):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
        txt = molmo_proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inp = molmo_proc(images=[tgt_img], text=txt, return_tensors="pt")
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        ids = inp["input_ids"][0]
        low_pos = (ids == LOW_RES_TOKEN_ID).nonzero(as_tuple=False).squeeze(-1)[:196]
        after_img = int(low_pos[-1].item()) + 1 if low_pos.numel() > 0 else 0
        p_start = max(after_img, ids.shape[0] - 48)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ls = forward_capture_layers(molmo_model, blocks, donor_layers, **inp)
            h_tgt = layer_fusion.fuse_spatial([hs.index_select(0, low_pos) for hs in ls])
            h_prompt = layer_fusion.fuse_spatial([hs[p_start:] for hs in ls])
        return h_tgt, h_prompt

    def run_pos(rec, prompt_override=None, augment=True):
        tgt_img, bb_gpu = get_img_and_bb(rec["image"])
        if prompt_override is not None:
            pr = prompt_override
        else:
            ml = rec.get("ml_expressions") or {}
            if augment and ml and rng.random() < 0.45:
                expr = rng.choice(list(ml.values()))
            else:
                expr = rng.choice(rec["expressions"]) if augment else rec["expressions"][0]
            pr = rng.choice(GROUND_TEMPLATES).format(q=expr) if augment else expr

        t_bb = dict(bb_gpu)
        t_bb.update(vis_txt)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, img_feats, img_pos_embeds, vis_feat_sizes = sam3_model._get_img_feats(t_bb, sam3_proc.find_stage.img_ids)
            sam_img_feat = img_feats[-1].detach().clone()
            sam_pos_emb = img_pos_embeds[-1].detach().clone()
            sam_hw = tuple(vis_feat_sizes[-1])
            gt_box = torch.tensor(rec["bbox_cxcywh"], dtype=torch.float32, device=device).view(1, 1, 4)
            gt_prompt = sam3_model._get_dummy_prompt()
            gt_prompt.append_boxes(gt_box, torch.ones((1, 1), dtype=torch.long, device=device))
            target_geo, _ = sam3_model.geometry_encoder(
                geo_prompt=gt_prompt, img_feats=img_feats, img_sizes=vis_feat_sizes, img_pos_embeds=img_pos_embeds
            )
            target_geo = target_geo.float().detach()

        gt_28 = torch.from_numpy(rasterize_mask(rec.get("poly_norm"), rec["bbox_cxcywh"], size=28)).to(device)[None, None]
        gt_288 = torch.from_numpy(rasterize_mask(rec.get("poly_norm"), rec["bbox_cxcywh"], size=288)).to(device)

        tgt_in = tgt_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.3))) if (augment and rng.random() < 0.10) else tgt_img
        h_tgt, h_prompt = extract_text_states(tgt_in, pr)
        pred_geo, attn_logits_28 = bridge(None, h_tgt, h_prompt, sam_img_feat, sam_pos_emb, sam_hw)

        pos_w = torch.tensor([2.5], device=device)
        loss_attn = 1.2 * F.binary_cross_entropy_with_logits(attn_logits_28, gt_28, pos_weight=pos_w) + 2.0 * dice_loss(attn_logits_28, gt_28)
        loss_mse = F.mse_loss(pred_geo.float(), target_geo.float())

        # End-to-End SAM 3.1 DETR Decoder (with trainable LoRA!) on 100% of positive steps
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g_out = sam3_forward_with_geo_feats(sam3_model, t_bb, sam3_proc.find_stage, pred_geo)
        g_logits = g_out["pred_logits"][0].float().squeeze(-1)
        g_masks = g_out["pred_masks"][0].float()
        g_pres = g_out["presence_logit_dec"][0].float().squeeze() if "presence_logit_dec" in g_out else None

        with torch.no_grad():
            pm = g_masks.sigmoid()
            inter = (pm * gt_288[None]).sum(dim=(-2, -1))
            union = pm.sum(dim=(-2, -1)) + gt_288.sum() - inter + 1e-5
            ious = inter / union
            best_q = int((ious + 0.25 * g_logits.sigmoid()).argmax().item())
            top1_q = int(g_logits.argmax().item())
            geo_iou = float(
                (((pm[top1_q] > 0.5).float() * gt_288).sum() / ((pm[top1_q] > 0.5).float() + gt_288).clamp(max=1.0).sum().clamp(min=1.0)).item()
            )
            # Hard false-positive DETR queries (wrong object with high confidence!)
            fp_mask = (ious < 0.15) & (torch.arange(len(ious), device=device) != best_q)

        pm_l = g_masks[best_q : best_q + 1].unsqueeze(0)
        gt_4d = gt_288[None, None]
        loss_mask = 0.8 * F.binary_cross_entropy_with_logits(pm_l, gt_4d) + 1.0 * dice_loss(pm_l, gt_4d)
        loss_cls = 0.4 * F.binary_cross_entropy_with_logits(g_logits[best_q], torch.tensor(1.0, device=device))
        if fp_mask.any():
            fp_logits = g_logits[fp_mask]
            top_fp = fp_logits.topk(min(4, fp_logits.numel())).values
            loss_cls = loss_cls + 0.35 * F.binary_cross_entropy_with_logits(top_fp, torch.zeros_like(top_fp))
        if g_pres is not None:
            loss_cls = loss_cls + 0.3 * F.binary_cross_entropy_with_logits(g_pres, torch.tensor(1.0, device=device))

        loss_total = loss_attn + 0.4 * loss_mse + loss_mask + loss_cls
        with torch.no_grad():
            ht = attn_logits_28[0, 0].sigmoid()
            heat_iou = float(
                (((ht > 0.45).float() * (gt_28[0, 0] > 0.45).float()).sum() / (((ht > 0.45).float() + (gt_28[0, 0] > 0.45).float()).clamp(max=1.0).sum().clamp(min=1.0))).item()
            )
        return loss_total, {"heat_iou": heat_iou, "geo_iou": geo_iou, "pk": float(ht.max().item())}

    def run_neg(img_path, neg_prompt):
        tgt_img, bb_gpu = get_img_and_bb(img_path)
        t_bb = dict(bb_gpu)
        t_bb.update(vis_txt)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, img_feats, img_pos_embeds, vis_feat_sizes = sam3_model._get_img_feats(t_bb, sam3_proc.find_stage.img_ids)
            sam_img_feat = img_feats[-1].detach().clone()
            sam_pos_emb = img_pos_embeds[-1].detach().clone()
            sam_hw = tuple(vis_feat_sizes[-1])
        h_tgt, h_prompt = extract_text_states(tgt_img, neg_prompt)
        pred_geo, attn_logits_28 = bridge(None, h_tgt, h_prompt, sam_img_feat, sam_pos_emb, sam_hw)
        probs = attn_logits_28.sigmoid()
        gt0 = torch.zeros_like(attn_logits_28)
        loss_attn = 1.8 * F.binary_cross_entropy_with_logits(attn_logits_28, gt0) + 1.5 * probs.max() + 0.8 * probs.flatten().topk(8).values.mean()

        # Also teach SAM 3.1 DETR decoder LoRA to output low score/presence on absent prompts!
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g_out = sam3_forward_with_geo_feats(sam3_model, t_bb, sam3_proc.find_stage, pred_geo)
        g_logits = g_out["pred_logits"][0].float().squeeze(-1)
        top_neg = g_logits.topk(4).values
        loss_sam_neg = 0.5 * F.binary_cross_entropy_with_logits(top_neg, torch.zeros_like(top_neg))
        if "presence_logit_dec" in g_out:
            g_pres = g_out["presence_logit_dec"][0].float().squeeze()
            loss_sam_neg = loss_sam_neg + 0.5 * F.binary_cross_entropy_with_logits(g_pres, torch.tensor(0.0, device=device))

        return loss_attn + loss_sam_neg, {"pk": float(probs.max().item()), "sam_pk": float(top_neg.sigmoid().max().item())}

    def validate():
        bridge.eval()
        en_h, en_g, en_pk, ml_h, ml_g, neg_pk, neg_sam_pk = [], [], [], [], [], [], []
        with torch.no_grad():
            for i, rec in enumerate(val_en):
                _, info = run_pos(rec, augment=False)
                en_h.append(info["heat_iou"]); en_g.append(info["geo_iou"]); en_pk.append(info["pk"])
                if i < 20:
                    other = val_en[(i + 23) % len(val_en)]
                    _, ninfo = run_neg(rec["image"], other["expressions"][0])
                    neg_pk.append(ninfo["pk"])
                    neg_sam_pk.append(ninfo["sam_pk"])
            for rec in val_ml:
                ml_pr = next(iter(rec["ml_expressions"].values()))
                _, info = run_pos(rec, prompt_override=ml_pr, augment=False)
                ml_h.append(info["heat_iou"]); ml_g.append(info["geo_iou"])
        bridge.train()
        gc.collect(); torch.cuda.empty_cache()
        eh, eg = float(np.mean(en_h)), float(np.mean(en_g))
        mh = float(np.mean(ml_h)) if ml_h else eh
        mg = float(np.mean(ml_g)) if ml_g else eg
        pp, npk = float(np.mean(en_pk)), float(np.mean(neg_pk))
        nfp = float(np.mean([1.0 if p >= 0.50 else 0.0 for p in neg_pk]))
        sam_nfp = float(np.mean([1.0 if p >= 0.50 else 0.0 for p in neg_sam_pk]))
        comp = 0.35 * eg + 0.15 * eh + 0.35 * mg + 0.15 * mh - 0.25 * nfp - 0.15 * sam_nfp
        return {
            "comp": comp,
            "en_heat": eh,
            "en_geo": eg,
            "ml_heat": mh,
            "ml_geo": mg,
            "pos_pk": pp,
            "neg_pk": npk,
            "neg_fp": nfp,
            "sam_neg_fp": sam_nfp,
        }

    def save_ckpt(vm, step):
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.clone() for k, v in ws_sd.items() if not k.startswith("instance_bridge.") and not k.startswith("sam_decoder_lora.")}
        for k, v in bridge.state_dict().items():
            tensors[f"instance_bridge.{k}"] = v.detach().float().cpu()
        for mod_name, lora_mod in sam_lora_modules.items():
            tensors[f"sam_decoder_lora.{mod_name}.lora_a"] = lora_mod.lora_a.detach().float().cpu()
            tensors[f"sam_decoder_lora.{mod_name}.lora_b"] = lora_mod.lora_b.detach().float().cpu()
        meta = dict(ws_meta)
        meta.update({
            "supersam_version": "v2.0",
            "bridge_arch": "supersam_v2_sam_decoder_lora_28x28",
            "has_sam_decoder_lora": "true",
            "sam_decoder_lora_rank": str(args.sam_lora_rank),
            "sam_decoder_lora_alpha": str(args.sam_lora_alpha),
            "text_uses_gen_prompt": "true",
            "best_step": str(step),
            "val_en_heat_28": f"{vm['en_heat']:.4f}",
            "val_en_geo": f"{vm['en_geo']:.4f}",
            "val_ml_heat_28": f"{vm['ml_heat']:.4f}",
            "val_ml_geo": f"{vm['ml_geo']:.4f}",
            "val_neg_fp": f"{vm['neg_fp']:.4f}",
            "val_sam_neg_fp": f"{vm['sam_neg_fp']:.4f}",
        })
        save_file(tensors, args.out, metadata=meta)

    def log_event(obj):
        with open(args.log_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")

    print("[v13] Running Step 0 baseline validation (exact v12 parity check)...", flush=True)
    vm0 = validate()
    best_comp = vm0["comp"]
    print(
        f"[v13 VAL step 0] comp={vm0['comp']:.4f} | en_ht={vm0['en_heat']:.3f} en_geo={vm0['en_geo']:.3f} | "
        f"ml_ht={vm0['ml_heat']:.3f} ml_geo={vm0['ml_geo']:.3f} | neg_fp={vm0['neg_fp']:.2f} sam_nfp={vm0['sam_neg_fp']:.2f}",
        flush=True,
    )
    log_event({"type": "val", "step": 0, **vm0})
    save_ckpt(vm0, 0)

    ema = 0.0
    t_start = time.time()
    all_trainable = bridge_params + sam_lora_params

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if rng.random() < 0.16:
                r1 = rng.choice(train_recs)
                r2 = rng.choice(train_recs)
                neg_pr = rng.choice(r2["expressions"])
                loss, _ = run_neg(r1["image"], neg_pr)
            else:
                r1 = rng.choice(train_recs)
                loss, _ = run_pos(r1, augment=True)
            (loss / float(args.grad_accum)).backward()
            step_loss += float(loss.item()) / float(args.grad_accum)

        gn = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        opt.step()
        sched.step()
        ema = step_loss if step == 1 else (0.95 * ema + 0.05 * step_loss)

        if step == 1 or step % 20 == 0:
            elapsed = time.time() - t_start
            eta_min = (elapsed / step) * (args.steps - step) / 60.0
            print(
                f"[v13 step {step:4d}/{args.steps}] loss={step_loss:.4f} (ema={ema:.4f}) | gn={gn:.2f} | "
                f"lr_b={opt.param_groups[0]['lr']:.2e} lr_s={opt.param_groups[1]['lr']:.2e} | ETA={eta_min:.1f}m",
                flush=True,
            )
            log_event({"type": "step", "step": step, "loss": step_loss, "ema": ema, "gn": gn})

        if step % args.validate_every == 0 or step == args.steps:
            vm = validate()
            star = ""
            if vm["comp"] > best_comp:
                best_comp = vm["comp"]
                save_ckpt(vm, step)
                star = " ★ NEW BEST"
            print(
                f"[v13 VAL step {step:4d}] comp={vm['comp']:.4f} | en_ht={vm['en_heat']:.3f} en_geo={vm['en_geo']:.3f} | "
                f"ml_ht={vm['ml_heat']:.3f} ml_geo={vm['ml_geo']:.3f} | neg_fp={vm['neg_fp']:.2f} sam_nfp={vm['sam_neg_fp']:.2f}{star}",
                flush=True,
            )
            log_event({"type": "val", "step": step, **vm})

    print(f"\n[v13] TRAINING COMPLETE! Best comp={best_comp:.4f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
