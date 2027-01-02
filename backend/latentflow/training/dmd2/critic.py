"""Video-only critic GAN head and teacher/real trajectory pair loader for F1-style MAGI-2 distillation.

Follows the ``gc558/MAGI-2-preview-F1-Distill-RL-LoRAs`` design:
- The discriminator head taps pooled middle-layer **video** features from the critic forward pass (zero extra forward
  passes and strictly zero adversarial gradient on audio: ``adv_vjp_norm_a = 0.0``).
- Teacher/real pairs (``pair_*.safetensors``, folder or ``.tar``) supply both ODE Warm-Start trajectories (with
  optional intermediate knots) and ``real_x0`` samples for the video-only critic GAN.
"""

from __future__ import annotations

import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


class VideoCriticHead(nn.Module):
    """Lightweight video-only discriminator head on pooled middle-layer transformer features."""

    def __init__(self, in_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Start near zero logits (disc_loss ~= ln(2) = 0.693) for calm initial training.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, video_feat: Tensor) -> Tensor:
        """``video_feat``: ``[D]`` or ``[B, D]`` -> scalar/1D real-vs-fake logit."""
        x = video_feat.float()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return self.net(x).squeeze(-1)


@dataclass
class TeacherPair:
    """Lazy handle to one coupled teacher trajectory (``x0``, ``x1``, ``text``, and optional ODE ``knots``)."""

    name: str
    source: Path
    member: str | None = None
    _cache: tuple[dict[str, Tensor], dict[str, str]] | None = None

    def load(self) -> tuple[dict[str, Tensor], dict[str, str]]:
        if self._cache is not None:
            return self._cache
        from safetensors.torch import load as load_bytes

        if self.member is not None:
            with tarfile.open(self.source) as archive:
                raw = archive.extractfile(self.member).read()
        else:
            raw = self.source.read_bytes()
        hdr_len = int.from_bytes(raw[:8], "little")
        meta = json.loads(raw[8 : 8 + hdr_len]).get("__metadata__") or {}
        tensors = load_bytes(raw)
        return tensors, meta


def video_shape(pair: TeacherPair) -> tuple[int, ...]:
    """Shape of the clip's video latents, [C, T, H, W]. A file is not read whole for it."""
    if pair.member is None:
        from safetensors import safe_open

        with safe_open(str(pair.source), framework="pt") as f:
            shape = tuple(f.get_slice("x0_video" if "x0_video" in f.keys() else "video").get_shape())
    else:
        tensors, _ = pair.load()
        shape = tuple(tensors["x0_video" if "x0_video" in tensors else "video"].shape)
    return shape[-4:]


def read_teacher_pairs(path: Path, limit: int = 0) -> list[TeacherPair]:
    """Index ``pair_*.safetensors`` from a folder, single file, or ``.tar`` archive."""
    if not path.exists():
        raise FileNotFoundError(f"Real/Teacher latents not found: '{path}'")
    cap = limit if limit and limit > 0 else None
    pairs: list[TeacherPair] = []
    if path.is_file() and path.suffix.lower() == ".tar":
        with tarfile.open(path) as archive:
            members = sorted(
                (m for m in archive if m.isfile() and m.name.endswith(".safetensors")),
                key=lambda m: m.name,
            )
            for m in members[:cap]:
                pairs.append(TeacherPair(Path(m.name).stem, path, member=m.name))
    elif path.is_dir():
        files = sorted(path.glob("*.safetensors"))
        for f in files[:cap]:
            pairs.append(TeacherPair(f.stem, f))
    elif path.suffix.lower() == ".safetensors":
        pairs.append(TeacherPair(path.stem, path))
    if not pairs:
        raise ValueError(f"No .safetensors pair files found in '{path}'.")
    return pairs


def extract_pair_tensors(
    pair: TeacherPair,
    device: torch.device,
) -> dict[str, Any]:
    """Load one pair onto ``device`` normalizing key variants (``x0_video``/``video``, ``text``/``embeds``, knots)."""
    tensors, meta = pair.load()
    x0_v = tensors.get("x0_video")
    if x0_v is None:
        x0_v = tensors.get("video")
    if x0_v is None:
        raise ValueError(f"Teacher pair '{pair.name}' has no 'x0_video' tensor.")
    x0_v = x0_v.to(device).float()
    if x0_v.ndim == 5:
        x0_v = x0_v[0]

    x0_a = tensors.get("x0_audio")
    if x0_a is None:
        x0_a = tensors.get("audio")
    x0_a = x0_a.to(device).float() if x0_a is not None else torch.zeros(0, 64, device=device)
    if x0_a.ndim == 3:
        x0_a = x0_a[0]

    x1_v = tensors.get("x1_video")
    x1_v = x1_v.to(device).float() if x1_v is not None else torch.randn_like(x0_v)
    if x1_v.ndim == 5:
        x1_v = x1_v[0]

    x1_a = tensors.get("x1_audio")
    x1_a = x1_a.to(device).float() if x1_a is not None else torch.randn_like(x0_a)
    if x1_a.ndim == 3:
        x1_a = x1_a[0]

    txt = tensors.get("text")
    if txt is None:
        txt = tensors.get("embeds")
    if txt is None:
        raise ValueError(f"Teacher pair '{pair.name}' has no 'text' or 'embeds' tensor.")
    txt = txt.to(device)
    if txt.ndim == 3:
        txt = txt[0]

    knots_v = tensors.get("knots_video")
    knots_a = tensors.get("knots_audio")
    knots_t = tensors.get("knots_t")
    if knots_v is not None:
        knots_v = knots_v.to(device).float()
    if knots_a is not None:
        knots_a = knots_a.to(device).float()
    if knots_t is not None:
        knots_t = knots_t.to(device).float()

    fps = float(meta.get("fps", 12.5))
    return {
        "x0_v": x0_v,
        "x0_a": x0_a,
        "x1_v": x1_v,
        "x1_a": x1_a,
        "text": txt,
        "knots_v": knots_v,
        "knots_a": knots_a,
        "knots_t": knots_t,
        "fps": fps,
        "prompt": meta.get("prompt", pair.name),
    }
