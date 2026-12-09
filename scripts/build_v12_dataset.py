#!/usr/bin/env python3
"""Build the SuperSAM v12 Open-World Multi-Language Referring-Expression Dataset (~15k samples).

Streams RefCOCO+, RefCOCOg, and RefCOCO from Hugging Face (embedded PIL images + exact polygons + bboxes),
then uses Molmo-3 4B's native multilingual LLM backbone in fast batched mode to translate a 2,500-example
appearance-rich subset into PT, ES, ZH, and JA for true open-world multilingual spatial grounding.
"""

import argparse
import json
import os
import random
from pathlib import Path

from datasets import load_dataset
from PIL import Image


def build_base_dataset(out_dir: Path, max_per_split: dict[tuple[str, str], int]) -> Path:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    records = []
    seen_imgs: dict[str, tuple[str, int, int]] = {}
    idx = 0

    for (ds_name, split), limit in max_per_split.items():
        print(f"[v12-data] Streaming up to {limit} from {ds_name} ({split})...", flush=True)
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
            cx = (x + 0.5 * w) / orig_w
            cy = (y + 0.5 * h) / orig_h
            nw, nh = w / orig_w, h / orig_h
            poly_norm = None
            if isinstance(seg, list) and len(seg) >= 6 and isinstance(seg[0], (int, float)):
                poly_norm = [round(float(seg[i]) / (orig_w if i % 2 == 0 else orig_h), 4) for i in range(len(seg))]

            records.append({
                "source": f"{ds_name.split('/')[-1]}_{split}",
                "image": save_p,
                "expressions": exprs,
                "ml_expressions": {},
                "bbox_cxcywh": [round(cx, 5), round(cy, 5), round(nw, 5), round(nh, 5)],
                "poly_norm": poly_norm,
            })
            count += 1
            idx += 1
        print(f"  -> {count} collected (unique images: {len(seen_imgs)})", flush=True)

    out_json = out_dir / "v12_openworld_dataset.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    print(f"[v12-data] Saved {len(records)} records across {len(seen_imgs)} images -> {out_json}", flush=True)
    return out_json


def translate_subset_with_molmo(json_path: Path, model_dir: str, n_translate: int = 2400) -> None:
    """Fast batched text-only translation using Molmo-3 4B's Qwen3-4B LLM backbone (BF16 on A100)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    records = json.load(open(json_path, encoding="utf-8"))
    # Prioritize RefCOCOplus (pure visual appearance) and RefCOCOg (long descriptions)
    cand_indices = [i for i, r in enumerate(records) if "RefCOCOplus" in r["source"] or "RefCOCOg" in r["source"]]
    rng = random.Random(42)
    rng.shuffle(cand_indices)
    chosen = cand_indices[:n_translate]

    print(f"[v12-data] Translating {len(chosen)} open-world expressions into PT, ES, ZH, JA using {model_dir}...", flush=True)
    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    tok = proc.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda").eval()

    langs = [
        ("pt", "Portuguese"),
        ("zh", "Simplified Chinese"),
        ("es", "Spanish"),
        ("ja", "Japanese"),
    ]
    batch_size = 64
    for lang_code, lang_name in langs:
        # 600 unique expressions per language (2,400 total multilingual open-world pairs!)
        sub = chosen[: n_translate // len(langs)]
        chosen = chosen[n_translate // len(langs) :]
        for b0 in range(0, len(sub), batch_size):
            batch_idx = sub[b0 : b0 + batch_size]
            prompts = []
            for ri in batch_idx:
                en_expr = records[ri]["expressions"][0]
                msgs = [
                    {
                        "role": "user",
                        "content": f"Translate this image region description into natural {lang_name}. Output ONLY the translation, nothing else:\n{en_expr}",
                    }
                ]
                prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=48,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            in_len = enc["input_ids"].shape[1]
            for j, ri in enumerate(batch_idx):
                out_txt = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip().split("\n")[0].strip(' "\'')
                if 1 <= len(out_txt) <= 180:
                    records[ri].setdefault("ml_expressions", {})[lang_code] = out_txt
        print(f"  -> Translated {len(sub)} expressions to {lang_name} ({lang_code})", flush=True)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    print(f"[v12-data] Updated {json_path} with multilingual translations!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="/workspace/LatentFlow/workspace/datasets/supersam_v12_openworld")
    ap.add_argument("--model_dir", type=str, default="allenai/Molmo3-4B")
    ap.add_argument("--translate_n", type=int, default=2400)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    max_per_split = {
        ("lmms-lab/RefCOCOplus", "val"): 2500,
        ("lmms-lab/RefCOCOplus", "testA"): 2000,
        ("lmms-lab/RefCOCOplus", "testB"): 2000,
        ("lmms-lab/RefCOCOg", "val"): 2500,
        ("lmms-lab/RefCOCOg", "test"): 2500,
        ("lmms-lab/RefCOCO", "val"): 1500,
        ("lmms-lab/RefCOCO", "testA"): 1000,
        ("lmms-lab/RefCOCO", "testB"): 1000,
    }
    json_path = build_base_dataset(out_dir, max_per_split)
    if args.translate_n > 0:
        translate_subset_with_molmo(json_path, args.model_dir, args.translate_n)


if __name__ == "__main__":
    main()
