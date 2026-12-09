"""One image through a grounded segmentation graph: VLM grounding readout -> prompt adapter -> segmenter.

Shared by the trainer (with gradients into the fusion) and by evaluation / inference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from latentflow.models.segmentation import sam3 as sam_coupling
from latentflow.models.common.grounding_prompt_adapter import GroundingPromptAdapter


@dataclass
class Prepared:
    readout: object  # vlm.molmo3_grounding.NativeReadout
    backbone_out: dict
    instances: list[dict]
    image_size: tuple[int, int]  # (width, height)
    feat_hw: tuple[int, int]


class GroundedSegmentationPipeline:
    def __init__(
        self,
        reader,
        sam,
        find_stage,
        fusion: GroundingPromptAdapter,
        device: torch.device,
        max_instances: int = 4,
        single_forward: bool = True,
        segmenter=sam_coupling,
    ):
        self.reader, self.sam, self.find_stage, self.fusion = reader, sam, find_stage, fusion
        self.device, self.max_instances, self.single_forward = device, max_instances, single_forward
        self.seg = segmenter
        #: called with a stage name right before each part runs (UI node pulses); no-op by default
        self.on_stage = lambda stage: None

    def prepare(self, image: Image.Image, prompt: str, references: Sequence[Image.Image] = ()) -> Prepared:
        """Frozen parts: Molmo3 native readout and SAM image encoding (no gradients)."""
        self.on_stage("encode_text")
        readout = self.reader.read(image, prompt, references, max_instances=self.max_instances, single_forward=self.single_forward)
        self.on_stage("encode_image")
        backbone_out = self.seg.encode_image(self.sam, image, self.device)
        feat, _ = self.seg.last_level(backbone_out)
        hw = tuple(feat.shape[-2:])
        instances = [
            {
                "query": inst.query.to(self.device),
                "point_query": inst.point_query.to(self.device),
                "prior": F.interpolate(inst.score_map[None, None].float(), size=hw, mode="bilinear", align_corners=False)[0, 0],
                "presence": torch.tensor(float(inst.presence), device=self.device),
                "native_map": inst.score_map,
            }
            for inst in readout.instances
        ]
        return Prepared(readout, backbone_out, instances, image.size, hw)

    def ground(self, prep: Prepared) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Trainable part: fusion -> SAM grounding. Returns query logits, mask logits, presence logit."""
        feat, pos = self.seg.last_level(prep.backbone_out)
        if not prep.instances:
            # Molmo3 found nothing to point at: SAM still runs on a learned null prompt so absent
            # referents are trained and scored through the same path.
            null = {
                "query": torch.zeros(self.fusion.d_molmo, device=self.device),
                "point_query": torch.zeros(self.fusion.d_molmo, device=self.device),
                "prior": torch.full(prep.feat_hw, 1e-3, device=self.device),
                "presence": torch.tensor(1e-3, device=self.device),
            }
            instances = [null]
        else:
            instances = prep.instances
        self.on_stage("adapt")
        prompt, dense = self.fusion(instances, feat, pos)
        self.on_stage("forward")
        out = self.seg.ground(self.sam, prep.backbone_out, self.find_stage, prompt, dense)
        return self.seg.query_outputs(out)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        prompt: str,
        references: Sequence[Image.Image] = (),
        threshold: float = 0.4,
        top1: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Boolean mask at the image's size, its score and the latency in ms."""
        t0 = time.perf_counter()
        prep = self.prepare(image, prompt, references)
        logits, masks, presence = self.ground(prep)
        probs = logits.sigmoid()
        w, h = prep.image_size
        if top1:
            keep = probs.argmax()[None]
        else:
            keep = (probs >= threshold).nonzero().flatten()
        if keep.numel() == 0:
            return np.zeros((h, w), dtype=bool), float(probs.max()), (time.perf_counter() - t0) * 1000.0
        up = F.interpolate(masks[keep][None].float(), size=(h, w), mode="bilinear", align_corners=False)[0]
        mask = (up.sigmoid() > 0.5).any(0).cpu().numpy()
        return mask, float(probs[keep].max()), (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def native_mask(prep: Prepared, threshold: float = 0.5) -> np.ndarray:
        """Molmo3's own mask (first instance), thresholded at the image's size: the native baseline."""
        w, h = prep.image_size
        if not prep.instances:
            return np.zeros((h, w), dtype=bool)
        m = prep.instances[0]["native_map"]
        up = F.interpolate(m[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        return (up > threshold).cpu().numpy()
