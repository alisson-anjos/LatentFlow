"""Molmo3 native grounding readout through its own pointing and segmentation heads.

Molmo3 segments by emitting ``<|POINT_PATCH|><|SEG_MASK|>`` per instance: the patch token picks an
anchor through the pointing head and the mask token's hidden state scores every image location
through ``mask_q``. This module drives exactly that mechanism without generating any text: one
prefill with the answer prefix already in the prompt, then two one-token steps per instance.

What comes out is internal state only: each instance's hidden state at ``<|SEG_MASK|>`` (the
model's own query for that mask), its hidden state at ``<|POINT_PATCH|>``, the soft native mask
and the presence probability the pointing head assigns. No coordinates are produced or parsed.

``transformers`` is used only to run the frozen VLM (see AGENTS.md); training code imports this
module lazily and never imports ``transformers`` itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn.functional as F
from PIL import Image

SEG_PREFIX = '<seg coords="'
POINT_PATCH = "<|POINT_PATCH|>"
DEFAULT_TEMPLATE = "Segment {prompt}."
DEFAULT_REFERENCE_TEMPLATE = (
    "The first {n} image(s) show a reference subject. Segment that same subject in the last image. {prompt}"
)


@dataclass
class NativeInstance:
    """One instance Molmo3 grounded in the target image."""

    query: torch.Tensor  # [d_model] hidden state (x_norm) at <|SEG_MASK|>
    point_query: torch.Tensor  # [d_model] hidden state (x_norm) at the <|POINT_PATCH|> that chose the anchor
    anchor: int  # visual token the pointing head chose
    score_map: torch.Tensor  # [h, w] soft mask probability on the target image's native grid
    presence: float  # probability mass on real patches at this pointing step


@dataclass
class NativeReadout:
    instances: list[NativeInstance] = field(default_factory=list)
    presence: float = 0.0  # 1 - P(end-of-points) at the first pointing step
    image_size: tuple[int, int] = (0, 0)  # target image (width, height)
    prefill_ms: float = 0.0
    total_ms: float = 0.0


def build_prompt_text(prompt: str, n_references: int, template: str = "", reference_template: str = "") -> str:
    """The user turn's text: any language, optionally about reference images placed before the target."""
    prompt = (prompt or "").strip()
    if n_references > 0:
        tpl = reference_template or DEFAULT_REFERENCE_TEMPLATE
        return tpl.format(n=n_references, prompt=prompt).strip()
    tpl = template or DEFAULT_TEMPLATE
    return tpl.format(prompt=prompt.rstrip(".")).strip()


def scores_to_map(scores: torch.Tensor, meta: dict, token_offset: int, pooling: int = 2, locs: int = 4) -> torch.Tensor:
    """``[P, S, n_locs]`` mask probabilities -> a soft ``[h, w]`` map on one image's native grid.

    Mirrors ``Molmo3Processor._decode_mask`` but keeps probabilities instead of thresholding and
    does not resize to pixels (callers resize to whatever grid they need).
    """
    ph, pw = meta["mapping_shape"]
    gh, gw = -(-ph // pooling), -(-pw // pooling)
    lo = token_offset + int(meta["n_global_tokens"])
    score = scores[lo : lo + gh * gw, : pooling * pooling].float().clamp(min=0.0)
    score = score.reshape(gh, gw, pooling, pooling, locs, locs).permute(0, 2, 4, 1, 3, 5)
    return score.reshape(gh * pooling * locs, gw * pooling * locs)[: ph * locs, : pw * locs]


class Molmo3GroundingReader:
    """Frozen Molmo3 that returns native grounding states for a target image."""

    def __init__(self, source: str, device: torch.device, dtype: torch.dtype = torch.bfloat16, max_crops: int | None = None):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)
        if max_crops:
            self.processor.max_crops = int(max_crops)
        self.model = AutoModelForImageTextToText.from_pretrained(source, dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.core = self.model.model
        self.cfg = self.model.config
        self.hidden_size = int(self.cfg.text_config.hidden_size)
        state_cls = type(self.model).__module__
        import sys

        self._state_cls = getattr(sys.modules[state_cls], "Molmo3GroundingState")
        self._pooling = 2

    def _step(self, input_ids: torch.Tensor, state, past, **extra):
        hidden, past = self.core(input_ids, past_key_values=past, grounding_state=state, use_cache=True, **extra)
        h_last = self.core.x_norm(hidden[:, -1])
        logits = self.model.lm_head(self.core.transformer.ln_f(hidden[:, -1:]))
        return h_last, logits, past

    def _resolve(self, token: torch.Tensor, h: torch.Tensor, logits: torch.Tensor, state) -> None:
        self.model.resolve_grounding(token, h, logits, state)
        state.prev_token = token

    @torch.inference_mode()
    def read(
        self,
        image: Image.Image,
        prompt: str,
        references: Sequence[Image.Image] = (),
        max_instances: int = 4,
        template: str = "",
        reference_template: str = "",
        single_forward: bool = True,
    ) -> NativeReadout:
        """Native grounding states for ``image``.

        ``single_forward=True`` (default): one prefill, one instance, no decoding at all.
        ``single_forward=False``: the model's own point-then-mask sequence, two one-token steps per
        instance (several instances, slightly better native masks).
        """
        t0 = time.perf_counter()
        refs = [r.convert("RGB") for r in references]
        target = image.convert("RGB")
        images = refs + [target]
        text = build_prompt_text(prompt, len(refs), template, reference_template)
        messages = [{"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]}]
        chat = self.processor.apply_chat_template(messages, tokenize=False) + SEG_PREFIX + POINT_PATCH
        inputs = self.processor(chat, images=images, return_tensors="pt")
        inputs = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        meta = self.processor._mm_metadata(images, None)
        offsets, acc = [], 0
        for m in meta:
            offsets.append(acc)
            acc += len(m["token_pooling"])
        target_offset = offsets[-1]

        state = self._state_cls()
        input_ids = inputs.pop("input_ids")
        h, logits, past = self._step(input_ids, state, None, **inputs)
        # Only the target image can be pointed at; references inform the query but are never selected.
        if target_offset > 0:
            state.cache.patch_k_mask[:, :target_offset] = False
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        readout = NativeReadout(image_size=target.size, prefill_ms=prefill_ms)
        if single_forward:
            # One forward, no decoding: the hidden state at <|POINT_PATCH|> is both the pointing
            # query (presence, anchor) and, through mask_q, the mask query.
            patch_logits = self.core.patch_logits(h[0], 0, state).float()
            probs = torch.softmax(patch_logits, -1)
            readout.presence = 1.0 - float(probs[-1])
            anchor = int(patch_logits[:-1].argmax())
            state.patch[0] = anchor
            scores = self.core.mask_scores(h[0], 0, state)
            readout.instances.append(
                NativeInstance(
                    query=h[0].float(),
                    point_query=h[0].float(),
                    anchor=anchor,
                    score_map=scores_to_map(scores, meta[-1], target_offset, self._pooling).to(self.device),
                    presence=readout.presence,
                )
            )
            readout.total_ms = (time.perf_counter() - t0) * 1000.0
            return readout
        point_tok = torch.tensor([self.cfg.point_patch_id], device=self.device)
        seg_tok = torch.tensor([[self.cfg.seg_mask_id]], device=self.device)
        threshold = self.cfg.presence_threshold
        self.cfg.presence_threshold = -1.0  # always read the first instance; its presence is kept as a feature
        try:
            self._resolve(point_tok, h, logits, state)
        finally:
            self.cfg.presence_threshold = threshold
        readout.presence = 1.0 - float(state.first_no_point[0] or 0.0)
        for _ in range(max(1, int(max_instances))):
            if not bool(state.patch_resolved[0]):
                break
            point_query = h[0].float()
            anchor = int(state.patch[0])
            presence = readout.presence if not readout.instances else 1.0
            h, logits, past = self._step(seg_tok, state, past)
            self._resolve(seg_tok[:, 0], h, logits, state)
            scores = state.mask_scores[0][-1]
            readout.instances.append(
                NativeInstance(
                    query=h[0].float(),
                    point_query=point_query,
                    anchor=anchor,
                    score_map=scores_to_map(scores, meta[-1], target_offset, self._pooling).to(self.device),
                    presence=presence,
                )
            )
            if len(readout.instances) >= max_instances:
                break
            h, logits, past = self._step(point_tok[:, None], state, past)
            self._resolve(point_tok, h, logits, state)
        readout.total_ms = (time.perf_counter() - t0) * 1000.0
        return readout


def resize_map(score_map: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinear resize of a ``[h, w]`` map to ``size=(H, W)``."""
    return F.interpolate(score_map[None, None].float(), size=size, mode="bilinear", align_corners=False)[0, 0]
