"""SuperSAM v12 Open-World 28x28 SAM-Guided Spatial Grounding Trainer for LatentFlow.

Modular, production-ready implementation of:
- UnifiedMolmo3BridgeV12: Decoupled Ref-Only vs Open-World Text-Only heads with a
  zero-initialized SAM-guided 28x28 residual refiner (`txt_sam_refine_28`).
- load_openworld_grounding_dataset: Unified loader supporting Hugging Face Parquet
  datasets (e.g. `Alissonerdx/SuperSAM-v12-dataset`), local JSON manifests, and
  optional streaming builds from RefCOCO+/RefCOCOg/RefCOCO.
- train_spatial_grounding_v12: End-to-end open-world training loop with causal
  dual-readout (`add_generation_prompt=True`), frozen Ref-Only / v9.2 preservation,
  hard cross-image negatives, multilingual sampling, and live Studio telemetry.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file


# ---------------------------------------------------------------------------
# 1. UnifiedMolmo3BridgeV12 (Decoupled Ref vs Open-World Text + 28x28 Refiner)
# ---------------------------------------------------------------------------


class UnifiedMolmo3BridgeV12(nn.Module):
    """Dual-Branch Spatial Grounding Bridge with SAM-Guided 28x28 Residual Refiner.

    - Reference branch (`ref_q_proj`, `ref_k_proj`, `ref_v_proj`, `ref_out`, `ref_ln`,
      `ref_to_256`, `spatial_mlp`, `box_token_head`, `cls_token_head`) stays 100%
      decoupled and can be frozen bit-exact when fine-tuning open-world text grounding.
    - Open-World Text branch (`txt_q_proj`, `txt_k_proj`, `txt_spatial_mlp`,
      `txt_box_token_head`, `txt_cls_token_head`, optional `txt_sam_refine_28`) uses
      8-head Prompt->Image cross-attention fused with SAM 3.1's high-res image features
      at 28x28 resolution.
    """

    def __init__(
        self,
        d_molmo: int = 2560,
        d_sam: int = 256,
        d_attn: int = 512,
        n_heads: int = 8,
        sam_refiner_res: int = 28,
    ) -> None:
        super().__init__()
        self.d_molmo = d_molmo
        self.d_sam = d_sam
        self.d_attn = d_attn
        self.n_heads = n_heads
        self.d_head = d_attn // n_heads
        self.sam_refiner_res = int(sam_refiner_res)

        # Reference-Image Re-ID branch (v9.2 / v10.4)
        self.ref_q_proj = nn.Linear(d_molmo, d_attn)
        self.ref_k_proj = nn.Linear(d_molmo, d_attn)
        self.ref_v_proj = nn.Linear(d_molmo, d_attn)
        self.ref_out = nn.Linear(d_attn, d_molmo)
        self.ref_ln = nn.LayerNorm(d_molmo)
        self.ref_to_256 = nn.Sequential(
            nn.Linear(d_molmo, 512),
            nn.GELU(),
            nn.Linear(512, d_sam),
        )
        self.spatial_mlp = nn.Sequential(
            nn.Conv2d(n_heads + 1, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        self.box_token_head = nn.Sequential(
            nn.Linear(d_molmo + 4, 512),
            nn.GELU(),
            nn.Linear(512, d_sam),
        )
        self.cls_token_head = nn.Sequential(
            nn.Linear(d_molmo + 4, 512),
            nn.GELU(),
            nn.Linear(512, d_sam),
        )

        # Open-World Text-Only branch (v11 / v12)
        self.txt_q_proj = nn.Linear(d_molmo, d_attn)
        self.txt_k_proj = nn.Linear(d_molmo, d_attn)
        self.txt_spatial_mlp = nn.Sequential(
            nn.Conv2d(n_heads + 1, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        self.txt_box_token_head = nn.Sequential(
            nn.Linear(d_molmo + 4, 512),
            nn.GELU(),
            nn.Linear(512, d_sam),
        )
        self.txt_cls_token_head = nn.Sequential(
            nn.Linear(d_molmo + 4, 512),
            nn.GELU(),
            nn.Linear(512, d_sam),
        )

        # SAM-Guided 28x28 Residual Refiner (zero-initialized final conv for smooth warm start)
        self.txt_sam_refine_28: nn.Sequential | None = None
        if self.sam_refiner_res >= 28:
            self.txt_sam_refine_28 = nn.Sequential(
                nn.Conv2d(d_sam + 1, 64, 3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 32, 3, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Conv2d(32, 1, 1),
            )
            nn.init.zeros_(self.txt_sam_refine_28[-1].weight)
            nn.init.zeros_(self.txt_sam_refine_28[-1].bias)

        self.register_buffer("grid_yx", self._make_grid(14), persistent=False)
        self.register_buffer("grid_yx_28", self._make_grid(28), persistent=False)

    @staticmethod
    def _make_grid(side: int) -> torch.Tensor:
        g = (torch.arange(side, dtype=torch.float32) + 0.5) / float(side)
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        return torch.stack([yy, xx], dim=-1)  # (side, side, 2)

    def freeze_ref_branch(self) -> None:
        """Freeze the Reference-Image Re-ID branch bit-exact while keeping Open-World Text trainable."""
        ref_prefixes = (
            "ref_q_proj",
            "ref_k_proj",
            "ref_v_proj",
            "ref_out",
            "ref_ln",
            "ref_to_256",
            "spatial_mlp",
            "box_token_head",
            "cls_token_head",
        )
        for name, p in self.named_parameters():
            if any(name.startswith(pref) for pref in ref_prefixes):
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)

    def forward_text_only(
        self,
        h_tgt: torch.Tensor,
        h_prompt: torch.Tensor,
        sam_img_feat: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute Open-World spatial heatmap (14x14 + optional 28x28) and SAM geometry tokens.

        Args:
            h_tgt: (196, D_molmo) or (B, 196, D_molmo) target visual tokens (14x14 grid).
            h_prompt: (L_p, D_molmo) or (B, L_p, D_molmo) causal dual-readout prompt tokens.
            sam_img_feat: Optional (1, 256, H_s, W_s) or (B, 256, H_s, W_s) SAM 3.1 image feature map.
        """
        unbatched = h_tgt.dim() == 2
        if unbatched:
            h_tgt = h_tgt.unsqueeze(0)
            h_prompt = h_prompt.unsqueeze(0)
            if sam_img_feat is not None and sam_img_feat.dim() == 3:
                sam_img_feat = sam_img_feat.unsqueeze(0)

        bsz, n_t, _ = h_tgt.shape
        side = int(round(math.sqrt(n_t)))
        q = self.txt_q_proj(h_tgt).view(bsz, n_t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.txt_k_proj(h_prompt).view(bsz, h_prompt.shape[1], self.n_heads, self.d_head).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, N_t, L_p)
        per_head = logits.max(dim=-1).values  # (B, H, N_t)
        cos_sim = F.cosine_similarity(
            h_tgt.unsqueeze(2),
            h_prompt.mean(dim=1, keepdim=True).unsqueeze(1),
            dim=-1,
        )  # (B, N_t, 1) -> squeeze
        if cos_sim.dim() == 3:
            cos_sim = cos_sim.squeeze(-1)
        feat_14 = torch.cat([per_head, cos_sim.unsqueeze(1)], dim=1).view(bsz, self.n_heads + 1, side, side)
        heat_14 = self.txt_spatial_mlp(feat_14).squeeze(1)  # (B, 14, 14)

        heat_hi = heat_14
        if self.txt_sam_refine_28 is not None and sam_img_feat is not None:
            up_28 = F.interpolate(heat_14.unsqueeze(1), size=(28, 28), mode="bilinear", align_corners=False)
            sam_28 = F.adaptive_avg_pool2d(sam_img_feat.to(dtype=up_28.dtype), (28, 28))
            delta_28 = self.txt_sam_refine_28(torch.cat([sam_28, up_28], dim=1))
            heat_hi = (up_28 + delta_28).squeeze(1)  # (B, 28, 28)

        probs_14 = torch.sigmoid(heat_14)
        w14 = probs_14.view(bsz, -1, 1)
        w_sum = w14.sum(dim=1, keepdim=True).clamp_min(1e-5)
        pooled = (w14 * h_tgt).sum(dim=1) / w_sum.squeeze(1)  # (B, D_molmo)

        # Compute soft spatial summary [cy, cx, std_y, std_x]
        if heat_hi.shape[-1] == 28:
            probs_hi = torch.sigmoid(heat_hi)
            gyx = self.grid_yx_28.to(device=probs_hi.device, dtype=probs_hi.dtype)
        else:
            probs_hi = probs_14
            gyx = self.grid_yx.to(device=probs_hi.device, dtype=probs_hi.dtype)
        p_norm = probs_hi / probs_hi.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        cy = (p_norm * gyx[..., 0]).sum(dim=(-2, -1))
        cx = (p_norm * gyx[..., 1]).sum(dim=(-2, -1))
        sy = torch.sqrt(((p_norm * (gyx[..., 0] - cy[:, None, None]) ** 2).sum(dim=(-2, -1))).clamp_min(1e-5))
        sx = torch.sqrt(((p_norm * (gyx[..., 1] - cx[:, None, None]) ** 2).sum(dim=(-2, -1))).clamp_min(1e-5))
        geo_stats = torch.stack([cy, cx, sy, sx], dim=-1)

        token_in = torch.cat([pooled, geo_stats], dim=-1)
        box_tok = self.txt_box_token_head(token_in)
        cls_tok = self.txt_cls_token_head(token_in)

        out = {
            "heat_14": heat_14[0] if unbatched else heat_14,
            "heat_hi": heat_hi[0] if unbatched else heat_hi,
            "box_token": box_tok[0] if unbatched else box_tok,
            "cls_token": cls_tok[0] if unbatched else cls_tok,
            "geo_stats": geo_stats[0] if unbatched else geo_stats,
        }
        return out


# ---------------------------------------------------------------------------
# 2. Unified Open-World Multilingual Dataset Loader (HF Parquet / Local JSON)
# ---------------------------------------------------------------------------


def polygon_to_mask(poly_norm: list[float] | None, bbox_cxcywh: list[float], side: int) -> torch.Tensor:
    """Rasterize normalized polygon (or fallback bbox) into a binary (side, side) mask."""
    im = Image.new("L", (side, side), 0)
    draw = ImageDraw.Draw(im)
    if poly_norm and len(poly_norm) >= 6:
        pts = [(poly_norm[i] * side, poly_norm[i + 1] * side) for i in range(0, len(poly_norm) - 1, 2)]
        draw.polygon(pts, fill=255)
    else:
        cx, cy, w, h = bbox_cxcywh
        x0 = max(0.0, (cx - 0.5 * w) * side)
        y0 = max(0.0, (cy - 0.5 * h) * side)
        x1 = min(float(side), (cx + 0.5 * w) * side)
        y1 = min(float(side), (cy + 0.5 * h) * side)
        draw.rectangle([x0, y0, x1, y1], fill=255)
    arr = (np.asarray(im, dtype=np.float32) > 127.0).astype(np.float32)
    return torch.from_numpy(arr)


def load_openworld_grounding_dataset(
    source: str | Path,
    max_samples: int = 0,
    languages: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Load an Open-World Multilingual Referring-Expression dataset.

    Supports:
    - Local JSON manifest (`v12_openworld_dataset.json` or directory containing it)
    - Hugging Face dataset repo ID (e.g. `Alissonerdx/SuperSAM-v12-dataset`, Parquet with embedded images)
    """
    src_str = str(source).strip()
    src_path = Path(src_str).expanduser()
    allowed_langs = set(languages) if languages else {"en", "pt", "es", "zh", "ja"}
    records: list[dict[str, Any]] = []

    if src_path.exists():
        json_file = src_path / "v12_openworld_dataset.json" if src_path.is_dir() else src_path
        if not json_file.exists():
            raise FileNotFoundError(f"Open-world dataset JSON not found at {json_file}")
        raw = json.loads(json_file.read_text(encoding="utf-8"))
        for r in raw:
            ml = {k: v for k, v in (r.get("ml_expressions") or {}).items() if k in allowed_langs and v}
            records.append(
                {
                    "source": r.get("source", "local"),
                    "image": r["image"],
                    "expressions": list(r.get("expressions") or []),
                    "ml_expressions": ml,
                    "bbox_cxcywh": [float(x) for x in r["bbox_cxcywh"]],
                    "poly_norm": r.get("poly_norm"),
                }
            )
            if max_samples > 0 and len(records) >= max_samples:
                break
        return records

    # Otherwise load from Hugging Face Datasets (Parquet with embedded PIL images)
    from datasets import load_dataset

    ds = load_dataset(src_str, split="train")
    limit = min(len(ds), max_samples) if max_samples > 0 else len(ds)
    for i in range(limit):
        row = ds[i]
        ml: dict[str, str] = {}
        for lang in ("pt", "es", "zh", "ja"):
            val = str(row.get(f"ml_{lang}") or "").strip()
            if val and lang in allowed_langs:
                ml[lang] = val
        poly = row.get("poly_norm")
        records.append(
            {
                "source": str(row.get("source") or src_str),
                "image": row["image"],  # PIL.Image embedded in Parquet
                "expressions": [str(e) for e in (row.get("expressions") or []) if str(e).strip()],
                "ml_expressions": ml,
                "bbox_cxcywh": [float(x) for x in row["bbox_cxcywh"]],
                "poly_norm": [float(x) for x in poly] if poly else None,
            }
        )
    return records


def build_openworld_grounding_dataset(
    out_dir: str | Path,
    model_dir: str = "",
    translate_count: int = 2400,
    max_per_split: dict[tuple[str, str], int] | None = None,
) -> Path:
    """Build a fresh Open-World Multilingual dataset from RefCOCO+/RefCOCOg/RefCOCO."""
    from datasets import load_dataset

    out = Path(out_dir).expanduser().resolve()
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    splits = max_per_split or {
        ("lmms-lab/RefCOCOplus", "val"): 2500,
        ("lmms-lab/RefCOCOplus", "testA"): 2000,
        ("lmms-lab/RefCOCOplus", "testB"): 2000,
        ("lmms-lab/RefCOCOg", "val"): 2500,
        ("lmms-lab/RefCOCOg", "test"): 2500,
        ("lmms-lab/RefCOCO", "val"): 1500,
        ("lmms-lab/RefCOCO", "testA"): 1000,
        ("lmms-lab/RefCOCO", "testB"): 1000,
    }

    records: list[dict[str, Any]] = []
    seen_imgs: dict[str, tuple[str, int, int]] = {}
    idx = 0
    for (ds_name, split), limit in splits.items():
        ds = load_dataset(ds_name, split=split, streaming=True)
        count = 0
        for row in ds:
            if count >= limit:
                break
            im = row.get("image")
            bbox = row.get("bbox")
            ans = row.get("answer")
            seg = row.get("segmentation")
            if im is None or not bbox or not ans:
                continue
            exprs = [a.strip() for a in ans if isinstance(a, str) and 2 <= len(a.strip()) <= 220]
            if not exprs:
                continue
            fname = row.get("file_name") or f"{ds_name.split('/')[-1]}_{split}_{idx}.jpg"
            if fname not in seen_imgs:
                rgb = im.convert("RGB")
                orig_w, orig_h = rgb.size
                if max(orig_w, orig_h) > 640:
                    sc = 640.0 / max(orig_w, orig_h)
                    rgb = rgb.resize((int(orig_w * sc), int(orig_h * sc)), Image.LANCZOS)
                save_p = str(img_dir / f"img_{len(seen_imgs):06d}.jpg")
                rgb.save(save_p, quality=90)
                seen_imgs[fname] = (save_p, orig_w, orig_h)
            save_p, orig_w, orig_h = seen_imgs[fname]
            x, y, w, h = [float(v) for v in bbox]
            if w <= 2 or h <= 2 or orig_w <= 0 or orig_h <= 0:
                continue
            poly_norm = None
            if isinstance(seg, list) and len(seg) >= 6 and isinstance(seg[0], (int, float)):
                poly_norm = [round(float(seg[i]) / (orig_w if i % 2 == 0 else orig_h), 4) for i in range(len(seg))]
            records.append(
                {
                    "source": f"{ds_name.split('/')[-1]}_{split}",
                    "image": save_p,
                    "expressions": exprs,
                    "ml_expressions": {},
                    "bbox_cxcywh": [
                        round((x + 0.5 * w) / orig_w, 5),
                        round((y + 0.5 * h) / orig_h, 5),
                        round(w / orig_w, 5),
                        round(h / orig_h, 5),
                    ],
                    "poly_norm": poly_norm,
                }
            )
            count += 1
            idx += 1

    out_json = out / "v12_openworld_dataset.json"
    out_json.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    if model_dir and translate_count > 0:
        _translate_openworld_records(out_json, model_dir=model_dir, n_translate=translate_count)
    return out_json


def _translate_openworld_records(json_path: Path, model_dir: str, n_translate: int = 2400) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    records = json.loads(json_path.read_text(encoding="utf-8"))
    cand_indices = [i for i, r in enumerate(records) if "RefCOCOplus" in r["source"] or "RefCOCOg" in r["source"]]
    rng = random.Random(42)
    rng.shuffle(cand_indices)
    chosen = cand_indices[:n_translate]
    if not chosen:
        return

    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    tok = proc.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda").eval()

    langs = [("pt", "Portuguese"), ("zh", "Simplified Chinese"), ("es", "Spanish"), ("ja", "Japanese")]
    per_lang = max(1, len(chosen) // len(langs))
    for lang_code, lang_name in langs:
        sub = chosen[:per_lang]
        chosen = chosen[per_lang:]
        for b0 in range(0, len(sub), 64):
            batch_idx = sub[b0 : b0 + 64]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": f"Translate this short image description to natural {lang_name}. Output ONLY the translation, nothing else:\n{records[ri]['expressions'][0]}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for ri in batch_idx
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=160).to("cuda")
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=48, do_sample=False)
            gen = out[:, enc["input_ids"].shape[1] :]
            for ri, seq in zip(batch_idx, gen):
                txt = tok.decode(seq, skip_special_tokens=True).strip().splitlines()[0].strip(" \"'“”")
                if txt and len(txt) <= 180:
                    records[ri].setdefault("ml_expressions", {})[lang_code] = txt
    del model
    torch.cuda.empty_cache()
    json_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. End-to-End SuperSAM v12 Training Loop (Studio-Integrated)
# ---------------------------------------------------------------------------


def _dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def _heat_iou(logits: torch.Tensor, target: torch.Tensor, thresh: float = 0.5) -> float:
    pred = (torch.sigmoid(logits) >= thresh).float()
    inter = float((pred * target).sum().item())
    union = float(((pred + target) > 0.5).float().sum().item())
    return inter / max(union, 1e-5)


def train_spatial_grounding_v12(
    *,
    donor_model_path: str,
    sam3_checkpoint: Path,
    base_key_path: Path,
    dataset_source: str | Path,
    out_path: Path,
    steps: int = 3200,
    lr_bridge: float = 1.5e-4,
    grad_accum: int = 4,
    validate_every: int = 100,
    max_samples: int = 0,
    donor_layers: list[int] | None = None,
    freeze_ref_branch: bool = True,
    causal_dual_readout: bool = True,
    sam_refiner_res: int = 28,
    neg_prob: float = 0.20,
    multilingual_prob: float = 0.35,
    languages: list[str] | None = None,
    device: torch.device | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_step: Callable[[int, float, float, float, float, float], None] | None = None,
    on_val: Callable[[int, dict[str, float], list[dict] | None], None] | None = None,
    on_status: Callable[[str, str, float, str], None] | None = None,
) -> dict[str, Any]:
    """Train a SuperSAM v12 Open-World 28x28 SAM-Guided Plato's Key inside LatentFlow."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from latentflow.training.platos_spatial_grounding import load_sam3_teacher

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = sorted(set(donor_layers or [16, 22, 28]))
    stop_fn = should_stop or (lambda: False)

    def status(phase: str, msg: str, pct: float, detail: str = "") -> None:
        if on_status:
            on_status(phase, msg, pct, detail)

    status("dataset", "Loading Open-World Multilingual dataset...", 0.05, str(dataset_source))
    records = load_openworld_grounding_dataset(dataset_source, max_samples=max_samples, languages=languages)
    if len(records) < 20:
        raise RuntimeError(f"Open-world dataset too small ({len(records)} records); need >= 20.")

    rng = random.Random(42)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    n_val = min(100, max(16, len(records) // 20))
    val_records = [records[i] for i in indices[:n_val]]
    train_records = [records[i] for i in indices[n_val:]]

    status("models", "Loading Molmo-3 donor & SAM 3.1 teacher...", 0.15, donor_model_path)
    proc = AutoProcessor.from_pretrained(donor_model_path, trust_remote_code=True)
    donor = AutoModelForImageTextToText.from_pretrained(
        donor_model_path, dtype=torch.bfloat16, trust_remote_code=True
    ).to(dev).eval()
    for p in donor.parameters():
        p.requires_grad_(False)

    sam_model, _sam_proc = load_sam3_teacher(sam3_checkpoint, dev)
    sam_model.eval()
    for p in sam_model.parameters():
        p.requires_grad_(False)

    status("bridge", f"Initializing UnifiedMolmo3BridgeV12 (res={sam_refiner_res}x{sam_refiner_res})...", 0.25, str(base_key_path))
    base_sd = load_file(str(base_key_path)) if base_key_path and Path(base_key_path).exists() else {}
    d_molmo = int(getattr(donor.config.text_config, "hidden_size", 2560))
    bridge = UnifiedMolmo3BridgeV12(d_molmo=d_molmo, d_sam=256, sam_refiner_res=sam_refiner_res).to(dev)
    if base_sd:
        ib_sd = {k[len("instance_bridge.") :]: v for k, v in base_sd.items() if k.startswith("instance_bridge.")}
        if ib_sd:
            bridge.load_state_dict(ib_sd, strict=False)
    if freeze_ref_branch:
        bridge.freeze_ref_branch()

    trainable_params = [p for p in bridge.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr_bridge, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr_bridge * 0.05)

    def _open_img(im_or_path: Any) -> Image.Image:
        if isinstance(im_or_path, Image.Image):
            return im_or_path.convert("RGB")
        return Image.open(im_or_path).convert("RGB")

    def _extract_donor_states(im: Image.Image, prompt_txt: str) -> tuple[torch.Tensor, torch.Tensor]:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_txt}]}]
        txt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=causal_dual_readout)
        inputs = proc(text=[txt], images=[im], return_tensors="pt").to(dev)
        with torch.inference_mode():
            out = donor(**inputs, output_hidden_states=True)
        hs = out.hidden_states
        fused = sum(hs[l + 1][0].float() for l in layers if (l + 1) < len(hs)) / float(max(1, len(layers)))
        input_ids = inputs["input_ids"][0]
        img_tok_id = getattr(donor.config, "image_token_id", 151655)
        img_mask = input_ids == img_tok_id
        h_img = fused[img_mask]
        if h_img.shape[0] != 196:
            h_img = F.adaptive_avg_pool1d(h_img.transpose(0, 1).unsqueeze(0), 196).squeeze(0).transpose(0, 1)
        last_img = int(torch.where(img_mask)[0][-1].item()) if img_mask.any() else 0
        h_prompt = fused[last_img + 1 :]
        if h_prompt.shape[0] == 0:
            h_prompt = fused[-4:]
        return h_img, h_prompt

    def _extract_sam_feat(im: Image.Image) -> torch.Tensor | None:
        if sam_refiner_res < 28 or not hasattr(sam_model, "backbone"):
            return None
        im_r = im.resize((1008, 1008), Image.Resampling.BILINEAR)
        t = torch.from_numpy(np.asarray(im_r, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        t = (t - 0.5) / 0.5
        with torch.inference_mode():
            bb = sam_model.backbone.forward_image(t.to(dtype=torch.bfloat16))
        if isinstance(bb, dict) and "vision_features" in bb:
            return bb["vision_features"].float()
        return None

    def _save_key(score: float, step_num: int) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged = {k: v.detach().cpu() for k, v in base_sd.items() if not k.startswith("instance_bridge.")}
        for k, v in bridge.state_dict().items():
            merged[f"instance_bridge.{k}"] = v.detach().cpu().to(torch.float16)
        meta = {
            "format": "platos_key_v1",
            "variant": "spatial_grounding_sam3",
            "spatial_architecture": "v12_openworld_28x28" if sam_refiner_res >= 28 else "v11_openworld_14x14",
            "text_uses_gen_prompt": "true" if causal_dual_readout else "false",
            "sam_refiner_res": str(sam_refiner_res),
            "donor_layers": ",".join(str(x) for x in layers),
            "best_score": f"{score:.4f}",
            "step": str(step_num),
        }
        save_file(merged, str(out_path), metadata=meta)

    best_score = -1.0
    ema_loss = 0.0
    opt.zero_grad(set_to_none=True)

    for step in range(1, steps + 1):
        if stop_fn():
            break
        t0 = time.perf_counter()
        step_loss_val = 0.0
        for _ in range(grad_accum):
            rec = rng.choice(train_records)
            is_neg = rng.random() < neg_prob
            im = _open_img(rec["image"])
            if is_neg:
                neg_rec = rng.choice(train_records)
                prompt_txt = rng.choice(neg_rec["expressions"])
                gt_14 = torch.zeros((14, 14), device=dev)
                gt_hi = torch.zeros((sam_refiner_res, sam_refiner_res), device=dev)
            else:
                if rec["ml_expressions"] and rng.random() < multilingual_prob:
                    prompt_txt = rng.choice(list(rec["ml_expressions"].values()))
                else:
                    prompt_txt = rng.choice(rec["expressions"])
                gt_14 = polygon_to_mask(rec["poly_norm"], rec["bbox_cxcywh"], 14).to(dev)
                gt_hi = polygon_to_mask(rec["poly_norm"], rec["bbox_cxcywh"], sam_refiner_res).to(dev)

            h_img, h_prompt = _extract_donor_states(im, prompt_txt)
            sam_feat = _extract_sam_feat(im)
            pred = bridge.forward_text_only(h_img, h_prompt, sam_img_feat=sam_feat)

            loss_14 = F.binary_cross_entropy_with_logits(pred["heat_14"], gt_14) + (
                0.0 if is_neg else _dice_loss(pred["heat_14"], gt_14)
            )
            loss_hi = F.binary_cross_entropy_with_logits(pred["heat_hi"], gt_hi) + (
                0.0 if is_neg else _dice_loss(pred["heat_hi"], gt_hi)
            )
            loss = (0.4 * loss_14 + 0.6 * loss_hi) / float(grad_accum)
            loss.backward()
            step_loss_val += float(loss.item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        ema_loss = step_loss_val if step == 1 else (0.9 * ema_loss + 0.1 * step_loss_val)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cur_lr = float(sched.get_last_lr()[0])
        if on_step:
            on_step(step, step_loss_val, ema_loss, cur_lr, grad_norm, dt_ms)

        if step % validate_every == 0 or step == steps:
            bridge.eval()
            en_ious, ml_ious, neg_peaks = [], [], []
            with torch.inference_mode():
                for vr in val_records[:32]:
                    im = _open_img(vr["image"])
                    sam_feat = _extract_sam_feat(im)
                    gt_hi = polygon_to_mask(vr["poly_norm"], vr["bbox_cxcywh"], sam_refiner_res).to(dev)
                    h_img, h_prompt = _extract_donor_states(im, vr["expressions"][0])
                    p_en = bridge.forward_text_only(h_img, h_prompt, sam_img_feat=sam_feat)
                    en_ious.append(_heat_iou(p_en["heat_hi"], gt_hi))
                    if vr["ml_expressions"]:
                        ml_p = next(iter(vr["ml_expressions"].values()))
                        h_img_m, h_prompt_m = _extract_donor_states(im, ml_p)
                        p_ml = bridge.forward_text_only(h_img_m, h_prompt_m, sam_img_feat=sam_feat)
                        ml_ious.append(_heat_iou(p_ml["heat_hi"], gt_hi))
                for vr in val_records[:8]:
                    im = _open_img(vr["image"])
                    neg_other = val_records[(val_records.index(vr) + 1) % len(val_records)]
                    h_img, h_prompt = _extract_donor_states(im, neg_other["expressions"][0])
                    p_neg = bridge.forward_text_only(h_img, h_prompt, sam_img_feat=_extract_sam_feat(im))
                    neg_peaks.append(float(torch.sigmoid(p_neg["heat_hi"]).max().item()))
            bridge.train()

            en_mean = float(np.mean(en_ious)) if en_ious else 0.0
            ml_mean = float(np.mean(ml_ious)) if ml_ious else en_mean
            neg_pk = float(np.mean(neg_peaks)) if neg_peaks else 0.0
            neg_fp = float(np.mean([1.0 if pk > 0.5 else 0.0 for pk in neg_peaks])) if neg_peaks else 0.0
            comp = 0.45 * en_mean + 0.45 * ml_mean + 0.10 * (1.0 - neg_fp)
            vm = {
                "pos_mask_iou": en_mean,
                "pos_heat_iou": ml_mean,
                "neg_max_peak": neg_pk,
                "neg_fp_rate": neg_fp,
                "composite_score": comp,
            }
            if on_val:
                on_val(step, vm, None)
            if comp > best_score:
                best_score = comp
                _save_key(best_score, step)

    return {"best_score": best_score, "out_path": str(out_path), "steps": steps}
