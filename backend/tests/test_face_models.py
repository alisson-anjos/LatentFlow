from __future__ import annotations

import torch

from latentflow.models.face.blendshapes import Blendshapes
from latentflow.models.face.crops import crop_box
from latentflow.models.face.detector import RetinaFace, priors
from latentflow.models.face.mesh import FaceMesh
from latentflow.models.face.regions import BLENDSHAPE_INPUT, REGIONS


def test_shapes_of_the_face_networks() -> None:
    points, present = FaceMesh()(torch.rand(2, 3, 256, 256))
    assert points.shape == (2, 478, 3) and present.shape == (2,)
    assert len(FaceMesh().convolutions()) == 106 and len(FaceMesh().activations()) == 69
    assert Blendshapes()(torch.rand(2, 478, 3) * 256).shape == (2, 52)
    boxes, scores, five = RetinaFace().eval()(torch.rand(1, 3, 96, 128))
    anchors = priors(96, 128, torch.device("cpu"))
    assert boxes.shape == (1, len(anchors), 4) and scores.shape == (1, len(anchors)) and five.shape[-1] == 10


def test_crops_pass_gradients_back_to_the_picture() -> None:
    picture = torch.rand(1, 3, 64, 64, requires_grad=True)
    crop = crop_box(picture, torch.tensor([16.0, 16.0, 48.0, 48.0]), 32, margin=1.0)
    crop.sum().backward()
    assert picture.grad[:, :, 20:44, 20:44].abs().min() > 0 and picture.grad[:, :, :8].abs().sum() == 0


def test_focus_regions_are_valid_landmark_indices() -> None:
    assert len(BLENDSHAPE_INPUT) == 146
    for name, indices in REGIONS.items():
        assert indices and max(indices) < 478 and len(set(indices)) == len(indices), name
