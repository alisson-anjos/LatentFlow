"""Face landmark and expression alignment between the decoded prediction and the decoded target."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from latentflow.core.types import GraphNode
from latentflow.models.common.downloads import fetch_file
from latentflow.models.face import mesh
from latentflow.models.face.blendshapes import load_blendshapes
from latentflow.models.face.crops import crop_box
from latentflow.models.face.detector import load_detector
from latentflow.models.face.regions import REGIONS
from latentflow.training.aux_losses.base import AuxLoss, StepView

#: below this the landmark network does not think the crop is a face
_PRESENT = 0.5


class FaceMeshLoss(AuxLoss):
    """The face is located on the target; both pictures are cut at the same place, so a face that moves,
    changes shape or changes expression is penalised. Samples without a face contribute nothing."""

    color = "#fb923c"
    label = "Face mesh alignment"

    def __init__(self, node: GraphNode) -> None:
        super().__init__(node)
        region = str(self.params.get("focus_regions", "eyes_mouth_brows"))
        if region not in REGIONS:
            raise RuntimeError(f"Unknown facial focus region '{region}'.")
        self.indices = list(REGIONS[region])
        self.use_blendshapes = bool(self.params.get("expression_blendshapes", True))
        self.mesh = self.detector = self.blendshapes = None
        self.faceless = 0

    def load(self, device: torch.device, dtype: torch.dtype) -> None:
        # small networks, kept in float32
        self.detector = load_detector(fetch_file("py-feat/retinaface", "mobilenet0.25_Final.pth"), device)
        self.mesh = mesh.load_face_mesh(fetch_file("py-feat/mp_facemesh_v2", "face_landmarks_detector.pt"), device)
        if self.use_blendshapes:
            self.blendshapes = load_blendshapes(fetch_file("py-feat/mp_blendshapes", "face_blendshapes.pth"), device)

    def landmarks(self, picture: Tensor, box: Tensor) -> tuple[Tensor, Tensor]:
        return self.mesh(crop_box(picture, box, mesh.SIZE).clamp(0, 1))

    def compare(self, view: StepView) -> Tensor:
        predicted, target = (x.float() * 0.5 + 0.5 for x in (view.predicted_pixels(), view.target_pixels()))
        total = predicted.sum() * 0.0
        found = 0
        for index in range(target.shape[0]):
            wanted_picture = target[index : index + 1].clamp(0, 1)
            face = self.detector.best_face(wanted_picture)
            if face is None:
                continue
            with torch.autocast(target.device.type, enabled=False):
                with torch.no_grad():
                    wanted, present = self.landmarks(wanted_picture, face[0])
                if float(present[0]) < _PRESENT:
                    continue
                guess, _ = self.landmarks(predicted[index : index + 1], face[0])
                # in units of the crop size
                value = F.l1_loss(guess[:, self.indices] / mesh.SIZE, wanted[:, self.indices] / mesh.SIZE)
                if self.blendshapes is not None:
                    value = value + F.l1_loss(self.blendshapes(guess), self.blendshapes(wanted).detach())
            total = total + value
            found += 1
        if not found:
            self.faceless += 1
        return total / max(1, found)
