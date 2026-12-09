"""SAM 3.1 detector driven by prompt tokens and a dense prior instead of text.

The detector's prompt normally holds its text encoder's tokens and geometry tokens. Here the
prompt is a sequence of 256-d tokens produced by the fusion module from Molmo3's internal states,
and an optional dense map is added to the last image-feature level before SAM's prompt-image
encoder runs. Everything after that is SAM's own trained encoder, DETR decoder, presence head and
mask head, unchanged.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SAM_RESOLUTION = 1008


def load(checkpoint: str | Path, device: torch.device):
    """SAM 3.1 image detector (frozen) and its single-image find stage."""
    from latentflow.training.platos_spatial_grounding import load_sam3_teacher

    sam, proc = load_sam3_teacher(Path(checkpoint), device)
    return sam, proc.find_stage


def _autocast(device: torch.device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def image_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    """SAM's preprocessing: square resize to 1008 and [-1, 1] normalisation."""
    im = image.convert("RGB").resize((SAM_RESOLUTION, SAM_RESOLUTION), Image.Resampling.BILINEAR)
    t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    return ((t - 0.5) / 0.5).to(device)


@torch.no_grad()
def encode_image(sam, image: Image.Image, device: torch.device) -> dict:
    """Backbone output for one image; computed without gradients and reusable across prompts."""
    with _autocast(device):
        return sam.backbone.forward_image(image_tensor(image, device))


def last_level(backbone_out: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """``[1, C, H, W]`` features and positional encodings of the level SAM's encoder reads."""
    return backbone_out["backbone_fpn"][-1], backbone_out["vision_pos_enc"][-1]


@torch.no_grad()
def text_token_rms(sam, device: torch.device) -> float:
    """Typical RMS of SAM's own language tokens, used to scale the fusion's output tokens."""
    with _autocast(device):
        feats = sam.backbone.forward_text(["the person on the left"], device=str(device))["language_features"]
    return float(feats.float().pow(2).mean().sqrt().item())


def ground(sam, backbone_out: dict, find_input, prompt: torch.Tensor, dense_add: torch.Tensor | None = None) -> dict:
    """Run SAM's prompt-image encoder, decoder and heads on ``prompt`` (``[S, 1, 256]``).

    Gradients flow into ``prompt`` and ``dense_add``; SAM's weights stay frozen.
    """
    device = prompt.device
    bb = dict(backbone_out)
    if dense_add is not None:
        fpn = list(bb["backbone_fpn"])
        fpn[-1] = fpn[-1] + dense_add.to(fpn[-1].dtype)
        bb["backbone_fpn"] = fpn
    prompt_mask = torch.zeros((1, prompt.shape[0]), dtype=torch.bool, device=device)
    with _autocast(device):
        bb_enc, encoder_out, _ = sam._run_encoder(bb, find_input, prompt, prompt_mask)
        out = {
            "encoder_hidden_states": encoder_out["encoder_hidden_states"],
            "prev_encoder_out": {"encoder_out": encoder_out, "backbone_out": bb_enc},
        }
        out, hs = sam._run_decoder(
            memory=out["encoder_hidden_states"],
            pos_embed=encoder_out["pos_embed"],
            src_mask=encoder_out["padding_mask"],
            out=out,
            prompt=prompt,
            prompt_mask=prompt_mask,
            encoder_out=encoder_out,
        )
        sam._run_segmentation_heads(
            out=out,
            backbone_out=bb_enc,
            img_ids=find_input.img_ids,
            vis_feat_sizes=encoder_out["vis_feat_sizes"],
            encoder_hidden_states=out["encoder_hidden_states"],
            prompt=prompt,
            prompt_mask=prompt_mask,
            hs=hs,
        )
    return out


def query_outputs(out: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(logits [Q], mask_logits [Q, h, w], presence_logit or None)`` for the single image."""
    logits = out["pred_logits"][0, :, 0].float()
    masks = out["pred_masks"][0].float()
    presence = out.get("presence_logit_dec")
    if presence is not None:
        presence = presence.reshape(-1)[0].float()
    return logits, masks, presence
