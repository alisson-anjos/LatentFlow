"""Portable Spatial Grounding + Ref-ID Instance Bridge trainer for Plato's Key (VLM L28 -> SAM 3 / SAM 3.1).

Zero hardcoded local paths, zero hardcoded video names, zero workspace script imports.
Works on any user-supplied folder of videos/images or pre-built pairs JSON via LatentFlow's Dataset Loader.
"""

from __future__ import annotations

from collections import OrderedDict
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from safetensors import safe_open
from safetensors.torch import load_file, save_file

LOW_RES_TOKEN_ID = 151942

LORA_PATTERN = (
    r"(att_proj|attn_out|ff_proj|ff_out"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj)"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
)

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

DEFAULT_MINING_CONCEPTS = ["person", "bottle", "cup", "car", "bag", "watch", "glasses", "hat", "phone", "chair", "can", "box"]


class _TrainableLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = float(alpha) / float(max(1, rank))
        self.lora_down = nn.Parameter(torch.empty((rank, base.in_features), dtype=torch.float32))
        self.lora_up = nn.Parameter(torch.zeros((base.out_features, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_down), self.lora_up) * self.scale
        return out + delta.to(dtype=out.dtype)


class Molmo3InstanceBridge(nn.Module):
    """Pure internal-state spatial instance bridge: VLM L28 (14x14 ref/tgt grids) -> attention + SAM3 geo_feats."""

    def __init__(self, donor_dim: int = 2560, sam_dim: int = 256, mid_dim: int = 256):
        super().__init__()
        self.tgt_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.ref_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.prompt_proj = nn.Sequential(nn.LayerNorm(donor_dim), nn.Linear(donor_dim, mid_dim), nn.GELU())
        self.spatial_net = nn.Sequential(
            nn.Conv2d(mid_dim * 2 + 1, mid_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim // 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, mid_dim // 2),
            nn.GELU(),
            nn.Conv2d(mid_dim // 2, 1, kernel_size=1),
        )
        self.box_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2),
            nn.LayerNorm(sam_dim * 2),
            nn.GELU(),
            nn.Linear(sam_dim * 2, sam_dim),
        )
        self.cls_token_head = nn.Sequential(
            nn.Linear(sam_dim * 2 + mid_dim * 2, sam_dim * 2),
            nn.LayerNorm(sam_dim * 2),
            nn.GELU(),
            nn.Linear(sam_dim * 2, sam_dim),
        )

    def forward(
        self,
        h_ref: torch.Tensor,
        h_tgt: torch.Tensor,
        h_prompt: torch.Tensor,
        sam_img_feat: torch.Tensor,
        sam_pos_emb: torch.Tensor,
        sam_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        H, W = sam_hw
        t_feat = self.tgt_proj(h_tgt.float())
        r_feat = self.ref_proj(h_ref.float())
        p_feat = self.prompt_proj(h_prompt.float()).mean(0)
        sim_map = (F.normalize(t_feat, dim=-1) @ F.normalize(r_feat, dim=-1).T).max(dim=-1).values
        r_global = r_feat.mean(dim=0) + p_feat
        t_2d = t_feat.transpose(0, 1).view(1, -1, 14, 14)
        r_2d = r_global.view(1, -1, 1, 1).expand(1, -1, 14, 14)
        sim_2d = sim_map.view(1, 1, 14, 14)
        attn_logits_14 = self.spatial_net(torch.cat([t_2d, r_2d, sim_2d], dim=1))
        attn_w_14 = F.softmax(attn_logits_14.flatten(2), dim=-1)
        attn_hw = F.interpolate(attn_logits_14, size=(H, W), mode="bilinear", align_corners=False)
        attn_w_hw = F.softmax(attn_hw.flatten(2), dim=-1).squeeze(0)
        pooled_sam_f = (attn_w_hw @ sam_img_feat[:, 0, :].float()).squeeze(0)
        pooled_sam_p = (attn_w_hw @ sam_pos_emb[:, 0, :].float()).squeeze(0)
        pooled_molmo = (attn_w_14.squeeze(0) @ t_feat).squeeze(0)
        fused = torch.cat([pooled_sam_f, pooled_sam_p, pooled_molmo, r_global], dim=-1)
        pred_geo = torch.stack([self.box_token_head(fused), self.cls_token_head(fused)], dim=0).unsqueeze(1)
        return pred_geo, attn_logits_14


class MultiLayerFusion(nn.Module):
    """Learnable scale-matched multi-layer fusion over donor VLM hidden states (e.g. L16 + L22 + L28).

    Uses separate gates for spatial grounding (Molmo3InstanceBridge) vs language/concept projection
    (Plato's Key R) so warm-starting from a single-layer key starts at zero language drift while
    immediately unlocking mid-layer spatial sharpness and fine-grained visual identity.
    """

    def __init__(self, num_layers: int, hidden_dim: int):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim, elementwise_affine=True) for _ in range(num_layers)])
        self.spatial_logits = nn.Parameter(torch.linspace(-0.5, 0.5, num_layers))
        self.spatial_mix = nn.Parameter(torch.tensor(-1.1))  # sigmoid(-1.1) ~= 0.25 initial multi-layer spatial blend
        init_lang = torch.full((num_layers,), -4.0)
        init_lang[-1] = 4.0
        self.lang_logits = nn.Parameter(init_lang)
        self.lang_mix = nn.Parameter(torch.tensor(0.0))  # tanh(0.0) = 0.0 exact top-layer warm-start

    def fuse_spatial(self, states: list[torch.Tensor]) -> torch.Tensor:
        if len(states) == 1:
            return states[0]
        top = states[-1]
        w = torch.softmax(self.spatial_logits, dim=0)
        top_rms = top.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
        blended = sum(w[i] * self.layer_norms[i](states[i]) for i in range(len(states)))
        alpha = torch.sigmoid(self.spatial_mix)
        return (1.0 - alpha) * top + alpha * (blended * top_rms)

    def fuse_lang(self, states: list[torch.Tensor]) -> torch.Tensor:
        if len(states) == 1:
            return states[0]
        top = states[-1]
        w = torch.softmax(self.lang_logits, dim=0)
        top_rms = top.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
        blended = sum(w[i] * self.layer_norms[i](states[i]) for i in range(len(states)))
        alpha = torch.tanh(self.lang_mix)
        return top + alpha * (blended * top_rms)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = logits.sigmoid()
    inter = (probs * target).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def augment_ref(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    if w > 48 and h > 48:
        dx = int(w * rng.uniform(0.0, 0.08))
        dy = int(h * rng.uniform(0.0, 0.08))
        img = img.crop((dx, dy, w - dx, h - dy))
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.80, 1.20))
    if rng.random() < 0.4:
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.85, 1.15))
    if max(img.size) > 384:
        sc = 384.0 / max(img.size)
        img = img.resize((int(img.width * sc), int(img.height * sc)), Image.LANCZOS)
    return img


def _ensure_sam3_importable() -> None:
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

    try:
        import sam3_lib  # noqa: F401
        return
    except ImportError:
        pass

    # Search optional SAM3_LIB_PATH env var or sibling ComfyUI custom_nodes
    env_path = os.environ.get("SAM3_LIB_PATH", "").strip()
    candidates = [Path(env_path)] if env_path else []
    for base in (Path.cwd(), Path.home() / "tools" / "ComfyUI", Path.home() / "ComfyUI"):
        c = base / "custom_nodes" / "comfyui-sam3"
        if c.is_dir():
            candidates.extend([c, c / "nodes"])
    for cand in candidates:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def load_sam3_teacher(sam3_checkpoint: Path, device: torch.device):
    _ensure_sam3_importable()
    from sam3_lib.model.sam3_image_processor import Sam3Processor
    from sam3_lib.model_builder import build_sam3_image_model

    sam3 = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device="cpu")
    raw_sd = load_file(str(sam3_checkpoint), device="cpu")
    det_sd = {k[len("detector."):]: v for k, v in raw_sd.items() if k.startswith("detector.")}
    sam3.load_state_dict(det_sd if det_sd else raw_sd, strict=False)
    sam3 = sam3.to(device).eval()
    for p in sam3.parameters():
        p.requires_grad_(False)
    sam3_proc = Sam3Processor(sam3, device=str(device), confidence_threshold=0.30)
    return sam3, sam3_proc


def load_donor_vlm_with_key(
    donor_model_path: str,
    base_key_path: Path,
    device: torch.device,
    adapter_blocks: int = 8,
    rank: int = 32,
    donor_layers: list[int] | None = None,
):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    with safe_open(str(base_key_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        R = f.get_tensor("R").float()
        scale_val = float(f.get_tensor("scale").float().item()) if "scale" in f.keys() else 1.0
        donor_mean = f.get_tensor("donor_mean").float().to(device)
        target_mean = f.get_tensor("target_mean").float().to(device)
        lora_tensors = {k: f.get_tensor(k) for k in f.keys() if k.startswith("te_lora.")}
        bridge_sd = {k[len("instance_bridge."):]: f.get_tensor(k) for k in f.keys() if k.startswith("instance_bridge.")}
        fusion_sd = {k[len("layer_fusion."):]: f.get_tensor(k) for k in f.keys() if k.startswith("layer_fusion.")}

    if donor_layers:
        layers = sorted(set(int(x) for x in donor_layers))
    else:
        layers = sorted(set(int(x) for x in json.loads(meta.get("donor_layers", "[28]"))))
    proj = nn.Parameter((R * scale_val).to(device))
    t_mean = nn.Parameter(target_mean.clone())

    molmo_proc = AutoProcessor.from_pretrained(donor_model_path, trust_remote_code=True)
    molmo_model = AutoModelForImageTextToText.from_pretrained(
        donor_model_path,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device).eval()
    for p in molmo_model.parameters():
        p.requires_grad_(False)

    if hasattr(molmo_model, "model") and hasattr(molmo_model.model, "transformer") and hasattr(molmo_model.model.transformer, "blocks"):
        blocks, attr_name = molmo_model.model.transformer.blocks, "blocks"
    elif hasattr(molmo_model, "model") and hasattr(molmo_model.model, "layers"):
        blocks, attr_name = molmo_model.model.layers, "layers"
    else:
        raise RuntimeError("Could not locate transformer blocks on donor VLM.")

    n_blocks = len(blocks)
    top_layer = min(n_blocks, max(layers))
    # Preserve exact LoRA block indices from the warm-start key when present; otherwise target the blocks leading into top_layer.
    saved_block_ids = sorted({
        int(m.group(1))
        for k in lora_tensors.keys()
        if (m := re.match(rf"^te_lora\.{re.escape(attr_name)}\.(\d+)\.", k)) is not None
    })
    block_ids = saved_block_ids if saved_block_ids else list(range(max(0, top_layer - adapter_blocks), top_layer))
    alpha = float(meta.get("lora_alpha", rank))
    adapters: list[tuple[str, _TrainableLoRALinear]] = []
    lora_params: list[nn.Parameter] = []

    for b_idx in block_ids:
        block = blocks[b_idx]
        for mname, mod in list(block.named_modules()):
            if isinstance(mod, nn.Linear) and re.search(LORA_PATTERN, mname):
                wrapped = _TrainableLoRALinear(mod, rank, alpha).to(device)
                prefix = f"te_lora.{attr_name}.{b_idx}.{mname}"
                if f"{prefix}.lora_A" in lora_tensors and f"{prefix}.lora_B" in lora_tensors:
                    with torch.no_grad():
                        wrapped.lora_down.copy_(lora_tensors[f"{prefix}.lora_A"].to(device, dtype=torch.float32))
                        wrapped.lora_up.copy_(lora_tensors[f"{prefix}.lora_B"].to(device, dtype=torch.float32))
                parent = block
                parts = mname.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], wrapped)
                adapters.append((f"{attr_name}.{b_idx}.{mname}", wrapped))
                lora_params.extend([wrapped.lora_down, wrapped.lora_up])

    bridge = Molmo3InstanceBridge(donor_dim=int(proj.shape[0]), sam_dim=int(proj.shape[1]), mid_dim=256).to(device)
    if bridge_sd:
        bridge.load_state_dict(bridge_sd, strict=True)

    layer_fusion = MultiLayerFusion(num_layers=len(layers), hidden_dim=int(proj.shape[0])).to(device)
    if fusion_sd and len(layers) == int(fusion_sd.get("spatial_logits", torch.empty(0)).shape[0]):
        layer_fusion.load_state_dict(fusion_sd, strict=True)

    return molmo_model, molmo_proc, blocks, layers, adapters, lora_params, proj, donor_mean, t_mean, bridge, layer_fusion, scale_val, meta


def extract_ref_and_tgt_multilayer(
    molmo_model,
    blocks,
    molmo_proc,
    ref_img: Image.Image,
    tgt_img: Image.Image,
    prompt_text: str,
    donor_layers: list[int],
    layer_fusion: MultiLayerFusion,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tok = molmo_proc.tokenizer
    prompt_str = " " + prompt_text.strip()
    n_p = max(1, len(tok.encode(prompt_str, add_special_tokens=False)))
    eos_id = getattr(tok, "eos_token_id", 151645)

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt_str}]}]
    text = molmo_proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = molmo_proc(images=[ref_img, tgt_img], text=text, return_tensors="pt")
    inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    input_ids = inputs["input_ids"][0]
    low_pos = (input_ids == LOW_RES_TOKEN_ID).nonzero(as_tuple=False).squeeze(-1)
    eos_pos = (input_ids == eos_id).nonzero(as_tuple=False)
    eos_idx = int(eos_pos[-1].item()) if eos_pos.numel() > 0 else int(input_ids.shape[0] - 1)

    captured: dict[int, torch.Tensor] = {}
    handles = []

    for l_idx in donor_layers:
        def _make_hook(layer_key: int):
            def _hook(_mod, _inp, out):
                captured[layer_key] = out[0] if isinstance(out, tuple) else out
            return _hook

        handles.append(blocks[l_idx - 1].register_forward_hook(_make_hook(l_idx)))

    try:
        molmo_model(**inputs, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    ref_states, tgt_states, prompt_states = [], [], []
    p_start = max(0, eos_idx - n_p)
    for l_idx in donor_layers:
        h_all = captured[l_idx][0].float()
        ref_states.append(h_all.index_select(0, low_pos[:196]))
        tgt_states.append(h_all.index_select(0, low_pos[196:392]))
        prompt_states.append(h_all[p_start : eos_idx + 1])

    h_ref_sp = layer_fusion.fuse_spatial(ref_states)
    h_tgt_sp = layer_fusion.fuse_spatial(tgt_states)
    h_prompt_sp = layer_fusion.fuse_spatial(prompt_states)
    h_prompt_lang = layer_fusion.fuse_lang(prompt_states)
    return h_ref_sp, h_tgt_sp, h_prompt_sp, h_prompt_lang


def sam3_forward_with_geo_feats(sam3_model, backbone_out: dict, find_input, pred_geo_feats: torch.Tensor):
    txt_ids = find_input.text_ids
    txt_feats = backbone_out["language_features"][:, txt_ids]
    txt_masks = backbone_out["language_mask"][txt_ids]
    geo_feats = pred_geo_feats.to(dtype=txt_feats.dtype)
    geo_masks = torch.zeros((txt_masks.shape[0], geo_feats.shape[0]), dtype=torch.bool, device=txt_masks.device)
    prompt = torch.cat([txt_feats, geo_feats], dim=0)
    prompt_mask = torch.cat([txt_masks, geo_masks], dim=1)
    backbone_out_enc, encoder_out, _ = sam3_model._run_encoder(backbone_out, find_input, prompt, prompt_mask)
    out = {
        "encoder_hidden_states": encoder_out["encoder_hidden_states"],
        "prev_encoder_out": {"encoder_out": encoder_out, "backbone_out": backbone_out_enc},
    }
    out, hs = sam3_model._run_decoder(
        memory=out["encoder_hidden_states"],
        pos_embed=encoder_out["pos_embed"],
        src_mask=encoder_out["padding_mask"],
        out=out,
        prompt=prompt,
        prompt_mask=prompt_mask,
        encoder_out=encoder_out,
    )
    sam3_model._run_segmentation_heads(
        out=out,
        backbone_out=backbone_out_enc,
        img_ids=find_input.img_ids,
        vis_feat_sizes=encoder_out["vis_feat_sizes"],
        encoder_hidden_states=out["encoder_hidden_states"],
        prompt=prompt,
        prompt_mask=prompt_mask,
        hs=hs,
    )
    return out


def _extract_video_frame(video_path: Path, out_jpg: Path, ts_sec: float = 1.0, max_side: int = 640) -> bool:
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


def build_spatial_grounding_dataset(
    dataset_source: Path,
    sam3_proc,
    *,
    max_pairs: int = 1000,
    absence_ratio: float = 0.35,
    on_status: Callable[[str, str, float, str], None],
) -> list[dict[str, Any]]:
    """Load a pre-built pairs JSON or automatically mine positive + absence hard-negative pairs from any local media folder."""
    if dataset_source.is_file() and dataset_source.suffix.lower() == ".json":
        data = json.loads(dataset_source.read_text(encoding="utf-8"))
        on_status("loading", f"Loaded {len(data)} spatial grounding pairs from {dataset_source.name}", 14.0, "json")
        return data

    if not dataset_source.is_dir():
        raise FileNotFoundError(f"Spatial grounding dataset source not found: {dataset_source}")

    cache_file = dataset_source / ".spatial_grounding_pairs_cache.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if len(data) >= 16:
            on_status("loading", f"Loaded {len(data)} cached spatial grounding pairs", 14.0, cache_file.name)
            return data

    rng = random.Random(2026)
    frames_dir = dataset_source / ".mined_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    video_files = sorted(
        p for p in dataset_source.rglob("*")
        if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm") and not p.name.startswith(".")
    )
    image_files = sorted(
        p for p in dataset_source.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        and ".mined_frames" not in p.parts and not p.name.startswith(".")
    )
    rng.shuffle(video_files)
    rng.shuffle(image_files)

    target_pos = max(16, int(max_pairs * (1.0 - absence_ratio)))
    positives: list[dict[str, Any]] = []

    def _mine_pair(ref_path: Path, tgt_path: Path, concept: str) -> bool:
        try:
            im_ref = Image.open(ref_path).convert("RGB")
            im_tgt = Image.open(tgt_path).convert("RGB")
        except Exception:
            return False
        with torch.inference_mode():
            st_r = sam3_proc.set_image(im_ref)
            st_r = sam3_proc.set_text_prompt(concept, st_r)
            brs, srs = st_r.get("boxes"), st_r.get("scores")
            if brs is None or len(brs) == 0 or float(srs.max().item()) < 0.45:
                return False
            br = brs[int(srs.argmax().item())].float().cpu().tolist()
            rw, rh = im_ref.size
            x0, y0, x1, y1 = int(max(0, br[0])), int(max(0, br[1])), int(min(rw, br[2])), int(min(rh, br[3]))
            if (x1 - x0) < 20 or (y1 - y0) < 20:
                return False

            st_t = sam3_proc.set_image(im_tgt)
            st_t = sam3_proc.set_text_prompt(concept, st_t)
            bts, sts = st_t.get("boxes"), st_t.get("scores")
            if bts is None or len(bts) == 0 or float(sts.max().item()) < 0.40:
                return False
            bt = bts[int(sts.argmax().item())].float().cpu().tolist()
            tw, th = im_tgt.size
            cx = ((bt[0] + bt[2]) * 0.5) / max(1, tw)
            cy = ((bt[1] + bt[3]) * 0.5) / max(1, th)
            bw = (bt[2] - bt[0]) / max(1, tw)
            bh = (bt[3] - bt[1]) / max(1, th)
            if bw < 0.02 or bh < 0.02:
                return False

        positives.append(
            {
                "ref_image": str(ref_path),
                "crop_box": [x0, y0, x1, y1],
                "target_image": str(tgt_path),
                "gt_box_cxcywh": [cx, cy, bw, bh],
                "en_concept": concept,
                "variants": CONCEPTS_7LANG.get(concept, [concept]),
                "is_absent": False,
            }
        )
        return True

    on_status("loading", f"Mining Ref-ID pairs from {len(video_files)} videos & {len(image_files)} images...", 6.0, dataset_source.name)

    for vi, vp in enumerate(video_files):
        if len(positives) >= target_pos:
            break
        fa = frames_dir / f"v_{vi:04d}_a.jpg"
        fb = frames_dir / f"v_{vi:04d}_b.jpg"
        if not _extract_video_frame(vp, fa, 0.8):
            continue
        tgt = fb if _extract_video_frame(vp, fb, 2.2) else fa
        for concept in ("person", rng.choice(DEFAULT_MINING_CONCEPTS[1:])):
            if len(positives) < target_pos:
                _mine_pair(fa, tgt, concept)

    for im_p in image_files:
        if len(positives) >= target_pos:
            break
        for concept in ("person", rng.choice(DEFAULT_MINING_CONCEPTS[1:])):
            if len(positives) < target_pos and _mine_pair(im_p, im_p, concept):
                break

    if len(positives) < 8:
        raise RuntimeError(
            f"Could not mine enough Ref-ID pairs from '{dataset_source}' (found {len(positives)}). "
            "Provide a folder with videos/images or a pre-built pairs .json file."
        )

    # Synthesize absence hard negatives by cross-pairing different source media
    target_neg = int(len(positives) * (absence_ratio / max(0.05, 1.0 - absence_ratio)))
    negatives: list[dict[str, Any]] = []
    attempts = 0
    while len(negatives) < target_neg and attempts < target_neg * 5:
        attempts += 1
        a, b = rng.choice(positives), rng.choice(positives)
        if Path(a["ref_image"]).stem[:12] == Path(b["target_image"]).stem[:12]:
            continue
        negatives.append(
            {
                "ref_image": a["ref_image"],
                "crop_box": a["crop_box"],
                "target_image": b["target_image"],
                "gt_box_cxcywh": [0.5, 0.5, 0.0, 0.0],
                "en_concept": a["en_concept"],
                "variants": a["variants"],
                "is_absent": True,
            }
        )

    all_pairs = positives + negatives
    cache_file.write_text(json.dumps(all_pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    on_status("loading", f"Dataset ready: {len(positives)} positives + {len(negatives)} absence negatives", 14.0, "7 languages")
    return all_pairs


def train_spatial_grounding_bridge(
    *,
    donor_model_path: str,
    sam3_checkpoint: Path,
    base_key_path: Path,
    dataset_source: Path,
    out_path: Path,
    steps: int = 800,
    lr_bridge: float = 1.2e-4,
    lr_lora: float = 1.5e-5,
    adapter_blocks: int = 8,
    rank: int = 32,
    grad_accum: int = 4,
    validate_every: int = 50,
    max_pairs: int = 1000,
    donor_layers: list[int] | None = None,
    device: torch.device,
    should_stop: Callable[[], bool],
    on_step: Callable[[int, float, float, float, float, float], None],
    on_val: Callable[[int, dict[str, float]], None],
    on_status: Callable[[str, str, float, str], None],
) -> dict[str, float]:
    on_status("loading", f"Loading SAM 3.1 teacher ({sam3_checkpoint.name})...", 2.0, str(device))
    sam3_model, sam3_proc = load_sam3_teacher(sam3_checkpoint, device)
    pairs = build_spatial_grounding_dataset(dataset_source, sam3_proc, max_pairs=max_pairs, on_status=on_status)

    rng = random.Random(2026)
    pos_all = [p for p in pairs if not p.get("is_absent", False)]
    neg_all = [p for p in pairs if p.get("is_absent", False)]
    rng.shuffle(pos_all)
    rng.shuffle(neg_all)

    val_pos_n = min(32, max(4, len(pos_all) // 10))
    val_neg_n = min(24, max(4, len(neg_all) // 10)) if neg_all else 0

    # Stratified validation split (round-robin across concepts) so rare classes & Align scatter are balanced.
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in pos_all:
        buckets.setdefault(str(item.get("en_concept", "person")), []).append(item)
    concept_keys = sorted(buckets.keys())
    val_pos: list[dict[str, Any]] = []
    val_ids: set[int] = set()
    # Keep at least 1 sample in train for singleton concepts; pull up to 2-3 per concept into val.
    cursor = {k: 0 for k in concept_keys}
    while len(val_pos) < val_pos_n:
        progressed = False
        for k in concept_keys:
            if len(val_pos) >= val_pos_n:
                break
            b = buckets[k]
            # Leave at least 1 item for train if possible
            limit = len(b) - 1 if len(b) > 1 else 0
            if cursor[k] < limit:
                sample_item = b[cursor[k]]
                cursor[k] += 1
                val_pos.append(sample_item)
                val_ids.add(id(sample_item))
                progressed = True
        if not progressed:
            break
    train_pos = [p for p in pos_all if id(p) not in val_ids]
    train_pos_by_concept: dict[str, list[dict[str, Any]]] = {}
    for p in train_pos:
        train_pos_by_concept.setdefault(str(p.get("en_concept", "person")), []).append(p)
    train_concepts = sorted(train_pos_by_concept.keys())
    val_neg, train_neg = neg_all[:val_neg_n], neg_all[val_neg_n:]

    with torch.no_grad():
        vis_txt = {k: v.detach().clone() for k, v in sam3_model.backbone.forward_text(["visual"], device=str(device)).items()}
        en_clip_cache = {}
        for en in CONCEPTS_7LANG.keys():
            out = sam3_model.backbone.forward_text([en], device=str(device))
            lf = out["language_features"][:, 0, :].float().detach().cpu().clone()
            lm = out["language_mask"][0].detach().cpu().clone()
            en_clip_cache[en] = {"valid_states": lf[~lm], "full_out": {k: v.detach().cpu().clone() for k, v in out.items()}}
        sam3_bos = en_clip_cache["person"]["valid_states"][0:1].to(device)
        ndtype = vis_txt["language_features"].dtype

    on_status("loading", f"Loading donor VLM & warm-starting {base_key_path.name}...", 20.0, f"blocks={adapter_blocks} r={rank}")
    molmo_model, molmo_proc, blocks, active_layers, adapters, lora_params, proj, d_mean, t_mean, bridge, layer_fusion, scale_val, base_meta = (
        load_donor_vlm_with_key(
            donor_model_path,
            base_key_path,
            device,
            adapter_blocks=adapter_blocks,
            rank=rank,
            donor_layers=donor_layers,
        )
    )
    proj_init = proj.detach().clone()
    t_mean_init = t_mean.detach().clone()
    freeze_translator = lr_lora <= 0.0
    if freeze_translator:
        for p in lora_params:
            p.requires_grad_(False)
        proj.requires_grad_(False)
        t_mean.requires_grad_(False)
        layer_fusion.lang_logits.requires_grad_(False)
        layer_fusion.lang_mix.requires_grad_(False)
        fusion_trainable = [p for p in layer_fusion.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [{"params": list(bridge.parameters()) + fusion_trainable, "lr": lr_bridge, "weight_decay": 0.01}]
        )
        all_trainable = list(bridge.parameters()) + fusion_trainable
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": list(bridge.parameters()) + list(layer_fusion.parameters()), "lr": lr_bridge, "weight_decay": 0.01},
                {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
                {"params": [proj, t_mean], "lr": 5e-6, "weight_decay": 0.0},
            ]
        )
        all_trainable = list(bridge.parameters()) + list(layer_fusion.parameters()) + list(lora_params) + [proj, t_mean]
    warmup = max(12, steps // 15)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        p = float(s - warmup) / float(max(1, steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # Bounded LRU caches keep host RAM flat (~3-4 GB) even on 1000+ unique images.
    max_backbone_cache = 24
    max_pil_cache = 128
    img_backbone_cache: OrderedDict[str, dict] = OrderedDict()
    img_pil_cache: OrderedDict[str, Image.Image] = OrderedDict()

    def _to_cpu_compact(v):
        if torch.is_tensor(v):
            return v.detach().cpu()
        if isinstance(v, list):
            return [_to_cpu_compact(x) for x in v]
        if isinstance(v, tuple):
            return tuple(_to_cpu_compact(x) for x in v)
        if isinstance(v, dict):
            return {dk: _to_cpu_compact(dv) for dk, dv in v.items()}
        return v

    def _to_device_clone(v):
        if torch.is_tensor(v):
            return v.to(device=device).clone()
        if isinstance(v, list):
            return [_to_device_clone(x) for x in v]
        if isinstance(v, tuple):
            return tuple(_to_device_clone(x) for x in v)
        if isinstance(v, dict):
            return {dk: _to_device_clone(dv) for dk, dv in v.items()}
        return v

    def get_target_img_and_bb(img_path: str):
        if img_path in img_pil_cache:
            img_pil_cache.move_to_end(img_path)
        else:
            im = Image.open(img_path).convert("RGB")
            if max(im.size) > 640:
                sc = 640.0 / max(im.size)
                im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
            img_pil_cache[img_path] = im
            while len(img_pil_cache) > max_pil_cache:
                img_pil_cache.popitem(last=False)

        if img_path in img_backbone_cache:
            img_backbone_cache.move_to_end(img_path)
        else:
            with torch.inference_mode():
                st = sam3_proc.set_image(img_pil_cache[img_path])
                img_backbone_cache[img_path] = {
                    k: _to_cpu_compact(v)
                    for k, v in st["backbone_out"].items()
                    if not k.startswith("language_")
                }
            while len(img_backbone_cache) > max_backbone_cache:
                img_backbone_cache.popitem(last=False)

        bb_gpu = {k: _to_device_clone(v) for k, v in img_backbone_cache[img_path].items()}
        return img_pil_cache[img_path], bb_gpu

    def run_sample(sample: dict[str, Any], prompt_text: str, augment: bool = True):
        tgt_img, bb_gpu = get_target_img_and_bb(sample["target_image"])
        raw_ref = Image.open(sample["ref_image"]).convert("RGB")
        ref_img = raw_ref.crop(tuple(sample["crop_box"])) if sample.get("crop_box") is not None else raw_ref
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
                t_probs = t_logits.sigmoid() * (t_pres.sigmoid().unsqueeze(1) if t_pres is not None else 1.0)
                best_t_q = int(t_probs.squeeze(-1)[0].argmax().item())
                gt_mask_14 = F.interpolate(
                    t_masks[0:1, best_t_q : best_t_q + 1].sigmoid(), size=(14, 14), mode="bilinear", align_corners=False
                ).detach()
                gt_mask_full = (t_masks[0, best_t_q].sigmoid() > 0.5).float().detach()
            else:
                target_geo_feats = None
                gt_mask_14 = torch.zeros((1, 1, 14, 14), dtype=torch.float32, device=device)
                gt_mask_full = None

        tgt_molmo_img = tgt_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.6))) if (augment and rng.random() < 0.25) else tgt_img
        if freeze_translator:
            # Molmo-3 + LoRA are frozen -> run backbone under no_grad for 2x speed, lower VRAM, and zero language drift!
            with torch.no_grad():
                tok = molmo_proc.tokenizer
                prompt_str = " " + prompt_text.strip()
                n_p = max(1, len(tok.encode(prompt_str, add_special_tokens=False)))
                eos_id = getattr(tok, "eos_token_id", 151645)
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt_str}]}]
                text = molmo_proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                inputs = molmo_proc(images=[ref_img, tgt_molmo_img], text=text, return_tensors="pt")
                inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
                input_ids = inputs["input_ids"][0]
                low_pos = (input_ids == LOW_RES_TOKEN_ID).nonzero(as_tuple=False).squeeze(-1)
                eos_pos = (input_ids == eos_id).nonzero(as_tuple=False)
                eos_idx = int(eos_pos[-1].item()) if eos_pos.numel() > 0 else int(input_ids.shape[0] - 1)
                p_start = max(0, eos_idx - n_p)
                captured_raw: dict[int, torch.Tensor] = {}
                handles = []
                for l_idx in active_layers:
                    def _mk(lk: int):
                        def _hk(_m, _i, o):
                            captured_raw[lk] = o[0] if isinstance(o, tuple) else o
                        return _hk
                    handles.append(blocks[l_idx - 1].register_forward_hook(_mk(l_idx)))
                try:
                    molmo_model(**inputs, use_cache=False)
                finally:
                    for hh in handles:
                        hh.remove()
                ref_raw = [captured_raw[l][0].float().index_select(0, low_pos[:196]).detach() for l in active_layers]
                tgt_raw = [captured_raw[l][0].float().index_select(0, low_pos[196:392]).detach() for l in active_layers]
                pr_raw = [captured_raw[l][0].float()[p_start : eos_idx + 1].detach() for l in active_layers]
            h_ref = layer_fusion.fuse_spatial(ref_raw)
            h_tgt = layer_fusion.fuse_spatial(tgt_raw)
            h_prompt_sp = layer_fusion.fuse_spatial(pr_raw)
            h_prompt_lang = layer_fusion.fuse_lang(pr_raw)
        else:
            h_ref, h_tgt, h_prompt_sp, h_prompt_lang = extract_ref_and_tgt_multilayer(
                molmo_model, blocks, molmo_proc, ref_img, tgt_molmo_img, prompt_text, active_layers, layer_fusion, device
            )
        pred_geo_feats, attn_logits_14 = bridge(h_ref, h_tgt, h_prompt_sp, sam_img_feat, sam_pos_emb, sam_hw)

        # Only compute language loss & anchor when translator (LoRA / R) is trainable.
        with torch.no_grad() if freeze_translator else torch.enable_grad():
            use_ref_only_lang = (not freeze_translator) and (not is_absent) and (en_c != "person") and augment and (rng.random() < 0.25)
            h_lang_in = h_ref.mean(dim=0, keepdim=True) if use_ref_only_lang else h_prompt_lang
            y_lang = (h_lang_in - d_mean) @ proj + t_mean
            seq_lang = torch.cat([sam3_bos, y_lang], dim=0).unsqueeze(1).to(dtype=ndtype)
            s_lang_bb = dict(bb_gpu)
            s_lang_bb["language_features"] = seq_lang
            s_lang_bb["language_mask"] = torch.zeros((1, seq_lang.shape[0]), dtype=torch.bool, device=device)
            s_lang_bb["language_embeds"] = seq_lang
            s_lang_out = sam3_model.forward_grounding(
                backbone_out=s_lang_bb,
                find_input=sam3_proc.find_stage,
                geometric_prompt=sam3_model._get_dummy_prompt(),
                find_target=None,
            )
            if freeze_translator:
                loss_lang = torch.tensor(0.0, device=device)
                loss_anchor = torch.tensor(0.0, device=device)
            else:
                loss_lang = F.mse_loss(s_lang_out["pred_logits"].float(), c_logits)
                if c_pres is not None and "presence_logit_dec" in s_lang_out:
                    loss_lang = loss_lang + 0.5 * F.mse_loss(s_lang_out["presence_logit_dec"].float(), c_pres)
                loss_anchor = 0.5 * F.mse_loss(proj.float(), proj_init) + 0.5 * F.mse_loss(t_mean.float(), t_mean_init)

        if is_absent:
            probs_14 = attn_logits_14.sigmoid()
            total_loss = (
                2.0 * F.binary_cross_entropy_with_logits(attn_logits_14, gt_mask_14)
                + 3.0 * probs_14.max()
                + 1.8 * probs_14.flatten().topk(4).values.mean()
                + 0.15 * loss_lang
                + loss_anchor
            )
            return total_loss, {"is_absent": True, "heat_peak": float(probs_14.max().item())}

        total_loss = (
            1.5 * F.binary_cross_entropy_with_logits(attn_logits_14, gt_mask_14)
            + 1.5 * dice_loss(attn_logits_14, gt_mask_14)
            + 0.4 * F.mse_loss(pred_geo_feats.float(), target_geo_feats)
            + 0.25 * loss_lang
            + loss_anchor
        )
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
                best_q = int(keep[(0.20 * s_probs[keep] + 0.80 * l28_f1).argmax()].item())
                pred_m = (s_masks[best_q] > 0.5).float()
                mask_iou = float(((pred_m * gt_mask_full).sum() / (pred_m + gt_mask_full).clamp(max=1.0).sum().clamp(min=1.0)).item())
        return total_loss, {
            "is_absent": False,
            "mask_iou": mask_iou,
            "heat_iou": heat_iou,
            "heat_peak": float(heat_t.max().item()),
            "donor_vec": h_prompt_lang.detach().float().mean(dim=0).cpu(),
            "pred_vec": y_lang.detach().float().mean(dim=0).cpu(),
            "target_vec": en_clip_cache[en_c]["valid_states"][1:].float().mean(dim=0).cpu()
            if en_clip_cache[en_c]["valid_states"].shape[0] > 1
            else en_clip_cache[en_c]["valid_states"][0].float().cpu(),
            "label": prompt_text,
        }

    def run_validation() -> tuple[dict[str, float], list[dict[str, Any]]]:
        from latentflow.engine.platos_key_engine import _compute_2d_alignment_scatter

        bridge.eval()
        layer_fusion.eval()
        pos_ious, pos_heats, neg_peaks, neg_fps = [], [], [], []
        xd_list, pred_list, xt_list, labels = [], [], [], []
        with torch.no_grad():
            for v_idx, sp in enumerate(val_pos):
                variants = sp.get("variants") or [sp.get("en_concept", "person")]
                pr = variants[v_idx % len(variants)]
                _, info = run_sample(sp, pr, augment=False)
                pos_ious.append(info["mask_iou"])
                pos_heats.append(info["heat_iou"])
                xd_list.append(info["donor_vec"])
                pred_list.append(info["pred_vec"])
                xt_list.append(info["target_vec"])
                labels.append(f"{sp.get('en_concept', 'obj')} · {pr}" if pr != sp.get("en_concept") else pr)
            for sn in val_neg:
                _, info = run_sample(sn, sn["variants"][0], augment=False)
                neg_peaks.append(info["heat_peak"])
                neg_fps.append(1.0 if info["heat_peak"] >= 0.45 else 0.0)
        bridge.train()
        layer_fusion.train()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        align_pts: list[dict[str, Any]] = []
        if len(xd_list) >= 3:
            align_pts = _compute_2d_alignment_scatter(
                torch.stack(xd_list, dim=0),
                torch.stack(pred_list, dim=0),
                torch.stack(xt_list, dim=0),
                labels,
            )
        pos_iou = float(sum(pos_ious) / max(1, len(pos_ious)))
        pos_heat = float(sum(pos_heats) / max(1, len(pos_heats)))
        neg_peak = float(sum(neg_peaks) / max(1, len(neg_peaks))) if neg_peaks else 0.0
        neg_fp = float(sum(neg_fps) / max(1, len(neg_fps))) if neg_fps else 0.0
        metrics = {
            "pos_mask_iou": pos_iou,
            "pos_heat_iou": pos_heat,
            "neg_max_peak": neg_peak,
            "neg_fp_rate": neg_fp,
            "composite_score": pos_iou - 0.50 * neg_fp - 0.15 * neg_peak,
        }
        return metrics, align_pts

    def save_checkpoint(vm: dict[str, float], step_idx: int) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "R": (proj.detach().float().cpu() / max(1e-8, scale_val)).to(torch.float32),
            "scale": torch.tensor(scale_val, dtype=torch.float32),
            "donor_mean": d_mean.detach().float().cpu(),
            "target_mean": t_mean.detach().float().cpu(),
        }
        for name, mod in adapters:
            tensors[f"te_lora.{name}.lora_A"] = mod.lora_down.detach().float().cpu()
            tensors[f"te_lora.{name}.lora_B"] = mod.lora_up.detach().float().cpu()
        for k, v in bridge.state_dict().items():
            tensors[f"instance_bridge.{k}"] = v.detach().float().cpu()
        if len(active_layers) > 1:
            for k, v in layer_fusion.state_dict().items():
                tensors[f"layer_fusion.{k}"] = v.detach().float().cpu()
        meta = dict(base_meta)
        meta.update(
            {
                "variant": "spatial_grounding_sam3",
                "donor_layers": json.dumps(active_layers),
                "has_multi_layer_fusion": "true" if len(active_layers) > 1 else "false",
                "best_step": str(step_idx),
                "val_pos_mask_iou": f"{vm['pos_mask_iou']:.4f}",
                "val_pos_heat_iou": f"{vm['pos_heat_iou']:.4f}",
                "val_neg_max_peak": f"{vm['neg_max_peak']:.4f}",
                "val_neg_fp_rate": f"{vm['neg_fp_rate']:.4f}",
                "has_instance_bridge": "true",
                "has_absence_negatives": "true",
                "languages": "en,pt,es,fr,de,ja,zh",
            }
        )
        save_file(tensors, str(out_path), metadata=meta)

    on_status("loading", "Running baseline validation...", 24.0, "step 0")
    base_val, base_align = run_validation()
    on_val(0, base_val, base_align)
    best_score = base_val["composite_score"]
    best_metrics = dict(base_val)
    save_checkpoint(base_val, 0)

    bridge.train()
    layer_fusion.train()
    optimizer.zero_grad(set_to_none=True)
    ema_loss = None

    for step in range(1, steps + 1):
        if should_stop():
            break
        t0 = time.perf_counter()
        step_loss_val = 0.0
        for _ in range(grad_accum):
            if train_neg and rng.random() < 0.35:
                sample = rng.choice(train_neg)
            elif train_concepts and rng.random() < 0.65:
                # Class-balanced positive sampling prevents dominant classes (e.g. person) from drowning out rare objects.
                sample = rng.choice(train_pos_by_concept[rng.choice(train_concepts)])
            else:
                sample = rng.choice(train_pos)
            loss, _ = run_sample(sample, rng.choice(sample["variants"]), augment=True)
            (loss / float(grad_accum)).backward()
            step_loss_val += float(loss.item()) / float(grad_accum)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step_ms = (time.perf_counter() - t0) * 1000.0
        ema_loss = step_loss_val if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss_val)
        on_step(step, step_loss_val, ema_loss, float(optimizer.param_groups[0]["lr"]), grad_norm, step_ms)

        if step % validate_every == 0 or step == steps:
            vm, align_pts = run_validation()
            on_val(step, vm, align_pts)
            if vm["composite_score"] > best_score:
                best_score = vm["composite_score"]
                best_metrics = dict(vm)
                save_checkpoint(vm, step)

    return best_metrics
