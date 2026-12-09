#!/usr/bin/env python3
"""SuperSAM v12 Open-World Multi-Language + SAM-Guided 28x28 Spatial Bridge Trainer (A100 80GB BF16).

100% pure internal states (zero molmo.generate(), zero (x,y) coordinates, zero bounding boxes):
  - Keeps v10.4/v11 Ref-ID & Pure Ref-Only branch 100% FROZEN bit-exact.
  - Keeps v9.2 multilingual Plato's Key (R + te_lora blocks.20..27) 100% FROZEN bit-exact.
  - Upgrades Text-Only branch with SAM-guided 28x28 spatial refinement (zero-init residual over v11 14x14!).
  - Trains on ~15,000 open-world RefCOCO+/RefCOCOg/RefCOCO examples + 2,400 PT/ES/ZH/JA translations + hard negatives.
"""

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from latentflow.training.platos_spatial_grounding import (
    LOW_RES_TOKEN_ID,
    LORA_PATTERN,
    MultiLayerFusion,
    _ensure_sam3_importable,
    dice_loss,
    load_sam3_teacher,
    sam3_forward_with_geo_feats,
)


class _FrozenLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, lora_a: torch.Tensor, lora_b: torch.Tensor, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = float(alpha) / float(max(1, rank))
        self.register_buffer("lora_down", lora_a.float())
        self.register_buffer("lora_up", lora_b.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_down), self.lora_up) * self.scale
        return out + delta.to(dtype=out.dtype)


class _MolmoEarlyExit(Exception):
    pass


def forward_capture_layers(molmo_model, blocks, layers: list[int], **inputs) -> list[torch.Tensor]:
    max_layer = max(layers)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def _mk(l_idx: int):
        def _hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            captured[l_idx] = hs[0].float().detach()
            if l_idx == max_layer:
                raise _MolmoEarlyExit()
        return _hook

    for l_idx in sorted(set(layers)):
        handles.append(blocks[l_idx - 1].register_forward_hook(_mk(l_idx)))
    try:
        molmo_model(**inputs, use_cache=False)
    except _MolmoEarlyExit:
        pass
    finally:
        for h in handles:
            h.remove()
    return [captured[l_idx] for l_idx in layers]


class UnifiedMolmo3BridgeV12(nn.Module):
    """SuperSAM v12 Decoupled Dual-Branch Bridge with SAM-Guided 28x28 Spatial Refinement."""

    def __init__(self, donor_dim: int = 2560, sam_dim: int = 256, mid_dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.donor_dim = donor_dim
        self.sam_dim = sam_dim
        self.mid_dim = mid_dim
        self.num_heads = num_heads

        # --- Branch 1: Reference-Guided (100% Frozen from v10.4/v11) ---
        self.tgt_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.ref_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.prompt_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.null_ref_token = nn.Parameter(torch.randn(1, mid_dim) * 0.02)
        self.ref_type_emb = nn.Parameter(torch.randn(1, mid_dim) * 0.02)
        self.txt_type_emb = nn.Parameter(torch.randn(1, mid_dim) * 0.02)
        self.tgt_pos_emb = nn.Parameter(torch.randn(196, mid_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(mid_dim, num_heads, dropout=0.05, batch_first=True)
        self.cross_norm = nn.LayerNorm(mid_dim)
        self.cross_ffn = nn.Sequential(nn.Linear(mid_dim, mid_dim * 2), nn.GELU(), nn.Linear(mid_dim * 2, mid_dim))
        self.ffn_norm = nn.LayerNorm(mid_dim)
        self.spatial_in = nn.Sequential(nn.Conv2d(mid_dim * 3 + 3, mid_dim, 3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU())
        self.spatial_res1 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, 3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, 3, padding=1), nn.GroupNorm(8, mid_dim),
        )
        self.spatial_out = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim // 2, 3, padding=1), nn.GroupNorm(8, mid_dim // 2), nn.GELU(),
            nn.Conv2d(mid_dim // 2, 1, 1),
        )
        self.box_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2), nn.LayerNorm(sam_dim * 2), nn.GELU(), nn.Linear(sam_dim * 2, sam_dim),
        )
        self.cls_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2), nn.LayerNorm(sam_dim * 2), nn.GELU(), nn.Linear(sam_dim * 2, sam_dim),
        )

        # --- Branch 2: Open-World Text-Only with SAM-Guided 28x28 Refinement ---
        self.txt_q_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.txt_k_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.txt_p2i_attn = nn.MultiheadAttention(mid_dim, 8, dropout=0.05, batch_first=True)
        self.txt_spatial_in = nn.Sequential(nn.Conv2d(mid_dim * 2 + 10, mid_dim, 3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU())
        self.txt_spatial_res1 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, 3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, 3, padding=1), nn.GroupNorm(8, mid_dim),
        )
        self.txt_spatial_res2 = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, 3, padding=1), nn.GroupNorm(8, mid_dim), nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, 3, padding=1), nn.GroupNorm(8, mid_dim),
        )
        self.txt_spatial_out = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim // 2, 3, padding=1), nn.GroupNorm(8, mid_dim // 2), nn.GELU(),
            nn.Conv2d(mid_dim // 2, 1, 1),
        )
        # NEW v12: Zero-init SAM-guided 28x28 residual spatial refiner (uses free 72x72 SAM features!)
        self.txt_sam_refine_28 = nn.Sequential(
            nn.Conv2d(sam_dim + 1, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )
        nn.init.zeros_(self.txt_sam_refine_28[-1].weight)
        nn.init.zeros_(self.txt_sam_refine_28[-1].bias)

        self.txt_box_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2), nn.LayerNorm(sam_dim * 2), nn.GELU(), nn.Linear(sam_dim * 2, sam_dim),
        )
        self.txt_cls_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2), nn.LayerNorm(sam_dim * 2), nn.GELU(), nn.Linear(sam_dim * 2, sam_dim),
        )

    def forward(self, h_ref, h_tgt, h_prompt, sam_img_feat, sam_pos_emb, sam_hw):
        H, W = sam_hw
        dev = h_tgt.device
        if h_ref is not None:
            t_feat = self.tgt_proj(h_tgt.float())
            r_feat = self.ref_proj(h_ref.float())
            ref_sim = (F.normalize(t_feat, dim=-1) @ F.normalize(r_feat, dim=-1).T).max(dim=-1).values
            r_ctx = r_feat + self.ref_type_emb
            r_global = r_feat.mean(dim=0)
            if h_prompt is not None and h_prompt.numel() > 0:
                p_tokens = self.prompt_proj(h_prompt.float())
                txt_sim = (F.normalize(t_feat, dim=-1) @ F.normalize(p_tokens, dim=-1).T).max(dim=-1).values
                ctx_tokens = torch.cat([r_ctx, p_tokens + self.txt_type_emb], dim=0)
                p_global = p_tokens.mean(dim=0)
            else:
                txt_sim = torch.zeros((196,), dtype=torch.float32, device=dev)
                ctx_tokens = r_ctx
                p_global = torch.zeros((self.mid_dim,), dtype=torch.float32, device=dev)
            q = (t_feat + self.tgt_pos_emb).unsqueeze(0)
            kv = ctx_tokens.unsqueeze(0)
            att_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
            t_att = self.cross_norm(t_feat + att_out.squeeze(0))
            t_att = self.ffn_norm(t_att + self.cross_ffn(t_att))
            global_ctx = r_global + p_global
            x = self.spatial_in(torch.cat([
                t_feat.transpose(0, 1).view(1, -1, 14, 14),
                t_att.transpose(0, 1).view(1, -1, 14, 14),
                global_ctx.view(1, -1, 1, 1).expand(1, -1, 14, 14),
                ref_sim.view(1, 1, 14, 14),
                txt_sim.view(1, 1, 14, 14),
                torch.ones((1, 1, 14, 14), dtype=torch.float32, device=dev),
            ], dim=1))
            x = F.gelu(x + self.spatial_res1(x))
            attn_logits = self.spatial_out(x)  # [1, 1, 14, 14]
            attn_w_14 = F.softmax(attn_logits.flatten(2), dim=-1)
            molmo_feats = t_att
            box_head, cls_head = self.box_token_head, self.cls_token_head
        else:
            tk = self.txt_k_proj(h_tgt.float())
            tq = self.txt_q_proj(h_prompt.float())
            p_global = tq.mean(dim=0)
            _, p2i_w = self.txt_p2i_attn(
                tq.unsqueeze(0), (tk + self.tgt_pos_emb).unsqueeze(0), tk.unsqueeze(0),
                need_weights=True, average_attn_weights=False,
            )
            head_maps = p2i_w.mean(dim=2).view(1, 8, 14, 14) * 196.0
            sim_mat = F.normalize(tk, dim=-1) @ F.normalize(tq, dim=-1).T
            sim_max = sim_mat.max(dim=-1).values.view(1, 1, 14, 14)
            sim_mean = sim_mat.mean(dim=-1).view(1, 1, 14, 14)
            hadamard = (tk * p_global.unsqueeze(0)).transpose(0, 1).view(1, -1, 14, 14)
            tk_2d = tk.transpose(0, 1).view(1, -1, 14, 14)
            x = self.txt_spatial_in(torch.cat([tk_2d, hadamard, head_maps, sim_max, sim_mean], dim=1))
            x = F.gelu(x + self.txt_spatial_res1(x))
            x = F.gelu(x + self.txt_spatial_res2(x))
            attn_14 = self.txt_spatial_out(x)  # [1, 1, 14, 14]
            attn_w_14 = F.softmax(attn_14.flatten(2), dim=-1)

            # SAM-Guided 28x28 residual spatial refinement!
            attn_28_base = F.interpolate(attn_14, size=(28, 28), mode="bilinear", align_corners=False)
            sam_2d = sam_img_feat[:, 0, :].float().transpose(0, 1).view(1, self.sam_dim, H, W)
            sam_28 = F.adaptive_avg_pool2d(sam_2d, (28, 28))
            attn_logits = attn_28_base + self.txt_sam_refine_28(torch.cat([sam_28, attn_28_base], dim=1))  # [1, 1, 28, 28]
            molmo_feats = tk
            global_ctx = p_global
            box_head, cls_head = self.txt_box_token_head, self.txt_cls_token_head

        attn_hw = F.interpolate(attn_logits, size=(H, W), mode="bilinear", align_corners=False)
        attn_w_hw = F.softmax(attn_hw.flatten(2), dim=-1).squeeze(0)
        pooled_sam_f = (attn_w_hw @ sam_img_feat[:, 0, :].float()).squeeze(0)
        pooled_sam_p = (attn_w_hw @ sam_pos_emb[:, 0, :].float()).squeeze(0)
        pooled_molmo = (attn_w_14.squeeze(0) @ molmo_feats).squeeze(0)
        fused = torch.cat([pooled_sam_f, pooled_sam_p, pooled_molmo, global_ctx], dim=-1)
        pred_geo = torch.stack([box_head(fused), cls_head(fused)], dim=0).unsqueeze(1)
        return pred_geo, attn_logits


def rasterize_mask(poly_norm, bbox_cxcywh, size=28):
    mask = np.zeros((size, size), dtype=np.float32)
    if poly_norm and len(poly_norm) >= 6:
        pts = np.array(poly_norm, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= size
        pts[:, 1] *= size
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1.0)
    if mask.max() < 0.5:
        cx, cy, w, h = bbox_cxcywh
        x0 = max(0, int(round((cx - 0.5 * w) * size)))
        y0 = max(0, int(round((cy - 0.5 * h) * size)))
        x1 = min(size, max(x0 + 1, int(round((cx + 0.5 * w) * size))))
        y1 = min(size, max(y0 + 1, int(round((cy + 0.5 * h) * size))))
        mask[y0:y1, x0:x1] = 1.0
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--warm_start", type=str, required=True)
    ap.add_argument("--sam3_ckpt", type=str, required=True)
    ap.add_argument("--molmo_dir", type=str, default="allenai/Molmo3-4B")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--log_jsonl", type=str, default="/workspace/LatentFlow/workspace/v12_train_log.jsonl")
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val_every", type=int, default=300)
    args = ap.parse_args()

    rng = random.Random(2026)
    torch.manual_seed(2026)
    device = torch.device("cuda")

    print(f"[v12] Loading SAM 3.1 FP16 from {args.sam3_ckpt}...", flush=True)
    sam3_model, sam3_proc = load_sam3_teacher(Path(args.sam3_ckpt), device)
    with torch.no_grad():
        vis_txt = sam3_model.backbone.forward_text(["visual"], device=device)
    sam3_model.eval()
    for p in sam3_model.parameters():
        p.requires_grad_(False)

    print(f"[v12] Loading Molmo-3 4B BF16 from {args.molmo_dir}...", flush=True)
    molmo_proc = AutoProcessor.from_pretrained(args.molmo_dir, trust_remote_code=True)
    molmo_model = AutoModelForImageTextToText.from_pretrained(
        args.molmo_dir, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()
    for p in molmo_model.parameters():
        p.requires_grad_(False)

    if hasattr(molmo_model, "model") and hasattr(molmo_model.model, "transformer") and hasattr(molmo_model.model.transformer, "blocks"):
        blocks, attr_name = molmo_model.model.transformer.blocks, "blocks"
    else:
        blocks, attr_name = molmo_model.model.layers, "layers"

    # Load warm-start key (v11) & inject frozen v9.2 LoRA onto Molmo-3 blocks.20..27!
    ws_sd = load_file(args.warm_start, device="cpu")
    with safe_open(args.warm_start, framework="pt", device="cpu") as f:
        ws_meta = dict(f.metadata() or {})

    active_layers = [int(x) for x in json.loads(ws_meta.get("donor_layers", "[16, 22, 28]"))]
    rank = int(ws_meta.get("lora_rank", 32))
    alpha = float(ws_meta.get("lora_alpha", rank))
    lora_loaded = 0
    for b_idx, block in enumerate(blocks):
        for mname, mod in list(block.named_modules()):
            if isinstance(mod, nn.Linear) and re.search(LORA_PATTERN, mname):
                prefix = f"te_lora.{attr_name}.{b_idx}.{mname}"
                if f"{prefix}.lora_A" in ws_sd and f"{prefix}.lora_B" in ws_sd:
                    wrapped = _FrozenLoRALinear(mod, ws_sd[f"{prefix}.lora_A"], ws_sd[f"{prefix}.lora_B"], rank, alpha).to(device)
                    parent = block
                    parts = mname.split(".")
                    for pt in parts[:-1]:
                        parent = getattr(parent, pt)
                    setattr(parent, parts[-1], wrapped)
                    lora_loaded += 1
    print(f"[v12] Injected {lora_loaded} frozen LoRA modules | layers={active_layers}", flush=True)

    layer_fusion = MultiLayerFusion(num_layers=len(active_layers), hidden_dim=2560).to(device).eval()
    layer_fusion.load_state_dict({k[len("layer_fusion."):]: v for k, v in ws_sd.items() if k.startswith("layer_fusion.")}, strict=True)
    for p in layer_fusion.parameters():
        p.requires_grad_(False)

    bridge = UnifiedMolmo3BridgeV12(donor_dim=2560, sam_dim=256, mid_dim=256, num_heads=4).to(device)
    b_cur = bridge.state_dict()
    matched = 0
    for k, v in ws_sd.items():
        if k.startswith("instance_bridge."):
            sub = k[len("instance_bridge."):]
            if sub in b_cur and b_cur[sub].shape == v.shape:
                b_cur[sub] = v.to(device)
                matched += 1
    bridge.load_state_dict(b_cur)

    trainable = []
    for n, p in bridge.named_parameters():
        if n.startswith("txt_"):
            p.requires_grad_(True)
            trainable.append(p)
        else:
            p.requires_grad_(False)
    print(f"[v12] Warm-started {matched} bridge tensors | training {sum(p.numel() for p in trainable)/1e6:.2f}M txt_* params (incl. SAM-guided 28x28 refiner)!", flush=True)

    records = json.load(open(args.dataset, encoding="utf-8"))
    rng.shuffle(records)
    val_en = records[:60]
    train_rc = records[60:]
    ml_records = [r for r in train_rc if r.get("ml_expressions")]
    val_ml = [r for r in val_en if r.get("ml_expressions")][:20]
    print(f"[v12] Dataset: train={len(train_rc)} (multilingual={len(ml_records)}), val_en={len(val_en)}, val_ml={len(val_ml)}", flush=True)

    GROUND_TEMPLATES = ["{q}", "{q}", "{q}", "Locate: {q}", "Segment: {q}", "Point to {q}"]

    img_pil_cache, img_bb_cache = OrderedDict(), OrderedDict()

    def _to_cpu(v):
        if torch.is_tensor(v): return v.detach().cpu()
        if isinstance(v, list): return [_to_cpu(x) for x in v]
        if isinstance(v, tuple): return tuple(_to_cpu(x) for x in v)
        if isinstance(v, dict): return {k: _to_cpu(val) for k, val in v.items()}
        return v

    def _to_gpu(v):
        if torch.is_tensor(v): return v.to(device=device)
        if isinstance(v, list): return [_to_gpu(x) for x in v]
        if isinstance(v, tuple): return tuple(_to_gpu(x) for x in v)
        if isinstance(v, dict): return {k: _to_gpu(val) for k, val in v.items()}
        return v

    def get_img_and_bb(img_path: str):
        if img_path in img_pil_cache:
            img_pil_cache.move_to_end(img_path)
        else:
            img_pil_cache[img_path] = Image.open(img_path).convert("RGB")
            while len(img_pil_cache) > 512:
                img_pil_cache.popitem(last=False)
        if img_path in img_bb_cache:
            img_bb_cache.move_to_end(img_path)
        else:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st = sam3_proc.set_image(img_pil_cache[img_path])
                img_bb_cache[img_path] = {k: _to_cpu(v) for k, v in st["backbone_out"].items() if not k.startswith("language_")}
            while len(img_bb_cache) > 96:
                img_bb_cache.popitem(last=False)
        return img_pil_cache[img_path], {k: _to_gpu(v) for k, v in img_bb_cache[img_path].items()}

    def extract_text_states(tgt_img: Image.Image, prompt_text: str):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
        text = molmo_proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = molmo_proc(images=[tgt_img], text=text, return_tensors="pt")
        inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        ids = inputs["input_ids"][0]
        low_pos = (ids == LOW_RES_TOKEN_ID).nonzero(as_tuple=False).squeeze(-1)[:196]
        after_img = int(low_pos[-1].item()) + 1 if low_pos.numel() > 0 else 0
        p_start = max(after_img, ids.shape[0] - 48)
        with torch.no_grad():
            ls = forward_capture_layers(molmo_model, blocks, active_layers, **inputs)
            h_tgt = layer_fusion.fuse_spatial([hs.index_select(0, low_pos) for hs in ls])
            h_prompt = layer_fusion.fuse_spatial([hs[p_start:] for hs in ls])
        return h_tgt, h_prompt

    def run_pos(rec, prompt_override=None, augment=True, e2e_geo=True):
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
            sam_img_feat, sam_pos_emb, sam_hw = img_feats[-1].detach().clone(), img_pos_embeds[-1].detach().clone(), tuple(vis_feat_sizes[-1])
            gt_box = torch.tensor(rec["bbox_cxcywh"], dtype=torch.float32, device=device).view(1, 1, 4)
            gt_prompt = sam3_model._get_dummy_prompt()
            gt_prompt.append_boxes(gt_box, torch.ones((1, 1), dtype=torch.long, device=device))
            target_geo, _ = sam3_model.geometry_encoder(geo_prompt=gt_prompt, img_feats=img_feats, img_sizes=vis_feat_sizes, img_pos_embeds=img_pos_embeds)
            target_geo = target_geo.float().detach()

        gt_28 = torch.from_numpy(rasterize_mask(rec.get("poly_norm"), rec["bbox_cxcywh"], size=28)).to(device)[None, None]
        gt_288 = torch.from_numpy(rasterize_mask(rec.get("poly_norm"), rec["bbox_cxcywh"], size=288)).to(device)

        tgt_in = tgt_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.4))) if (augment and rng.random() < 0.12) else tgt_img
        h_tgt, h_prompt = extract_text_states(tgt_in, pr)
        pred_geo, attn_logits_28 = bridge(None, h_tgt, h_prompt, sam_img_feat, sam_pos_emb, sam_hw)

        pos_w = torch.tensor([2.5], device=device)
        loss_attn = 1.5 * F.binary_cross_entropy_with_logits(attn_logits_28, gt_28, pos_weight=pos_w) + 2.5 * dice_loss(attn_logits_28, gt_28)
        loss_mse = F.mse_loss(pred_geo.float(), target_geo.float())
        geo_iou = 0.0
        if e2e_geo:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g_out = sam3_forward_with_geo_feats(sam3_model, t_bb, sam3_proc.find_stage, pred_geo)
            g_logits = g_out["pred_logits"][0].float().squeeze(-1)
            g_masks = g_out["pred_masks"][0].float()
            g_pres = g_out["presence_logit_dec"][0].float().squeeze() if "presence_logit_dec" in g_out else None
            with torch.no_grad():
                pm = g_masks.sigmoid()
                inter = (pm * gt_288[None]).sum(dim=(-2, -1))
                union = pm.sum(dim=(-2, -1)) + gt_288.sum() - inter + 1e-5
                best_q = int((inter / union + 0.25 * g_logits.sigmoid()).argmax().item())
                top1_q = int(g_logits.argmax().item())
                geo_iou = float((((pm[top1_q] > 0.5).float() * gt_288).sum() / ((pm[top1_q] > 0.5).float() + gt_288).clamp(max=1.0).sum().clamp(min=1.0)).item())
            pm_l = g_masks[best_q : best_q + 1].unsqueeze(0)
            gt_4d = gt_288[None, None]
            loss_mask = 0.5 * F.binary_cross_entropy_with_logits(pm_l, gt_4d) + 0.5 * dice_loss(pm_l, gt_4d)
            loss_cls = 0.25 * F.binary_cross_entropy_with_logits(g_logits[best_q], torch.tensor(1.0, device=device))
            if g_pres is not None:
                loss_cls = loss_cls + 0.25 * F.binary_cross_entropy_with_logits(g_pres, torch.tensor(1.0, device=device))
            loss_geo = 0.6 * loss_mse + loss_mask + loss_cls
        else:
            loss_geo = 0.6 * loss_mse

        with torch.no_grad():
            ht = attn_logits_28[0, 0].sigmoid()
            heat_iou = float((((ht > 0.45).float() * (gt_28[0, 0] > 0.45).float()).sum() / (((ht > 0.45).float() + (gt_28[0, 0] > 0.45).float()).clamp(max=1.0).sum().clamp(min=1.0))).item())
        return loss_attn + loss_geo, {"heat_iou": heat_iou, "geo_iou": geo_iou, "pk": float(ht.max().item())}

    def run_neg(img_path, neg_prompt):
        tgt_img, bb_gpu = get_img_and_bb(img_path)
        t_bb = dict(bb_gpu)
        t_bb.update(vis_txt)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, img_feats, img_pos_embeds, vis_feat_sizes = sam3_model._get_img_feats(t_bb, sam3_proc.find_stage.img_ids)
            sam_img_feat, sam_pos_emb, sam_hw = img_feats[-1].detach().clone(), img_pos_embeds[-1].detach().clone(), tuple(vis_feat_sizes[-1])
        h_tgt, h_prompt = extract_text_states(tgt_img, neg_prompt)
        _, attn_logits_28 = bridge(None, h_tgt, h_prompt, sam_img_feat, sam_pos_emb, sam_hw)
        probs = attn_logits_28.sigmoid()
        gt0 = torch.zeros_like(attn_logits_28)
        loss = 1.8 * F.binary_cross_entropy_with_logits(attn_logits_28, gt0) + 1.5 * probs.max() + 0.8 * probs.flatten().topk(8).values.mean()
        return loss, {"pk": float(probs.max().item())}

    def validate():
        bridge.eval()
        en_h, en_g, en_pk, ml_h, ml_g, neg_pk = [], [], [], [], [], []
        with torch.no_grad():
            for i, rec in enumerate(val_en):
                _, info = run_pos(rec, augment=False, e2e_geo=True)
                en_h.append(info["heat_iou"]); en_g.append(info["geo_iou"]); en_pk.append(info["pk"])
                if i < 20:
                    other = val_en[(i + 23) % len(val_en)]
                    _, ninfo = run_neg(rec["image"], other["expressions"][0])
                    neg_pk.append(ninfo["pk"])
            for rec in val_ml:
                ml_pr = next(iter(rec["ml_expressions"].values()))
                _, info = run_pos(rec, prompt_override=ml_pr, augment=False, e2e_geo=True)
                ml_h.append(info["heat_iou"]); ml_g.append(info["geo_iou"])
        bridge.train()
        gc.collect(); torch.cuda.empty_cache()
        eh, eg = float(np.mean(en_h)), float(np.mean(en_g))
        mh = float(np.mean(ml_h)) if ml_h else eh
        mg = float(np.mean(ml_g)) if ml_g else eg
        pp, npk = float(np.mean(en_pk)), float(np.mean(neg_pk))
        nfp = float(np.mean([1.0 if p >= 0.50 else 0.0 for p in neg_pk]))
        comp = 0.30 * eg + 0.25 * eh + 0.25 * mg + 0.20 * mh - 0.35 * nfp
        return {"comp": comp, "en_heat": eh, "en_geo": eg, "ml_heat": mh, "ml_geo": mg, "pos_pk": pp, "neg_pk": npk, "neg_fp": nfp}

    def save_ckpt(vm, step):
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.clone() for k, v in ws_sd.items() if not k.startswith("instance_bridge.")}
        for k, v in bridge.state_dict().items():
            tensors[f"instance_bridge.{k}"] = v.detach().float().cpu()
        meta = dict(ws_meta)
        meta.update({
            "bridge_arch": "unified_v12_28x28",
            "text_uses_gen_prompt": "true",
            "best_step": str(step),
            "val_en_heat_28": f"{vm['en_heat']:.4f}",
            "val_en_geo": f"{vm['en_geo']:.4f}",
            "val_ml_heat_28": f"{vm['ml_heat']:.4f}",
            "val_ml_geo": f"{vm['ml_geo']:.4f}",
            "val_neg_fp": f"{vm['neg_fp']:.4f}",
        })
        save_file(tensors, args.out, metadata=meta)

    def log_event(obj):
        with open(args.log_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    warmup = max(30, args.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, args.steps - warmup)))),
    )

    vm0 = validate()
    print(f"[VAL step    0] comp={vm0['comp']:.4f} | en_ht={vm0['en_heat']:.3f} en_geo={vm0['en_geo']:.3f} | ml_ht={vm0['ml_heat']:.3f} ml_geo={vm0['ml_geo']:.3f} | pk={vm0['pos_pk']:.2f}/{vm0['neg_pk']:.2f} fp={vm0['neg_fp']:.2f}", flush=True)
    log_event({"type": "val", "step": 0, **vm0})
    best = vm0["comp"]
    save_ckpt(vm0, 0)

    opt.zero_grad(set_to_none=True)
    ema = None
    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        sl = 0.0
        for _ in range(args.grad_accum):
            r = rng.random()
            if r < 0.55:
                rec = rng.choice(train_rc)
                loss, _ = run_pos(rec, augment=True, e2e_geo=True)
            elif r < 0.80 and ml_records:
                # Explicit multilingual open-world sample (PT / ES / ZH / JA!)
                rec = rng.choice(ml_records)
                ml_pr = rng.choice(list(rec["ml_expressions"].values()))
                loss, _ = run_pos(rec, prompt_override=ml_pr, augment=True, e2e_geo=True)
            else:
                # Hard cross-image open-world negative (mix EN + multilingual)
                rec1, rec2 = rng.choice(train_rc), rng.choice(train_rc)
                while rec2["image"] == rec1["image"]:
                    rec2 = rng.choice(train_rc)
                neg_pr = rng.choice(list(rec2["ml_expressions"].values())) if (rec2.get("ml_expressions") and rng.random() < 0.35) else rng.choice(rec2["expressions"])
                loss, _ = run_neg(rec1["image"], neg_pr)
            (loss / args.grad_accum).backward()
            sl += float(loss.item()) / args.grad_accum
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        ema = sl if ema is None else 0.94 * ema + 0.06 * sl
        if step <= 5 or step % 50 == 0:
            dt = (time.perf_counter() - t0) * 1000.0
            print(f"[step {step:4d}/{args.steps}] loss={sl:.4f} ema={ema:.4f} gn={gn:.2f} lr={opt.param_groups[0]['lr']:.2e} {dt:.0f}ms", flush=True)
            log_event({"type": "step", "step": step, "loss": round(sl, 4), "ema": round(ema, 4), "gn": round(gn, 2), "ms": round(dt, 1)})
        if step % args.val_every == 0 or step == args.steps:
            vm = validate()
            print(f"[VAL step {step:4d}] comp={vm['comp']:.4f} | en_ht={vm['en_heat']:.3f} en_geo={vm['en_geo']:.3f} | ml_ht={vm['ml_heat']:.3f} ml_geo={vm['ml_geo']:.3f} | pk={vm['pos_pk']:.2f}/{vm['neg_pk']:.2f} fp={vm['neg_fp']:.2f}", flush=True)
            log_event({"type": "val", "step": step, **vm})
            if vm["comp"] > best:
                best = vm["comp"]
                save_ckpt(vm, step)
                print(f"  >>> NEW BEST SAVED (comp={best:.4f}) -> {args.out}", flush=True)

    print(f"\n[v12] TRAINING COMPLETE! Best comp={best:.4f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
