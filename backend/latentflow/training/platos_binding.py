"""Experimental H3 self-distillation on corresponding prompt roles. No edits to visual tokens."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import torch

ROLES = ("old", "new", "end")
FORMAT = "latentflow_h3_binding_v1"


def pairs(path: Path, limit: int):
    rows = []
    videos = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") not in {"fit", "validation"}:
            raise ValueError("Each pair needs a fit or validation split")
        if not all(row.get(k, "").strip() for k in ("old", "new")) or row["old"].casefold() == row["new"].casefold():
            raise ValueError("Specify different source and replacement descriptions")
        if "independent_reference" in row:
            picture = row["independent_reference"]
            if not isinstance(picture, str) or not picture.strip():
                raise ValueError("An independent object picture is required for this row")
            row["reference"] = picture
        for key in ("video", "reference"):
            file = (path.parent / row[key]).resolve()
            if not file.is_file():
                raise FileNotFoundError(file)
            if videos.setdefault(file, row["split"]) != row["split"]:
                raise ValueError("A video crosses the fit/validation split")
            row[key] = file
        if "independent_reference" in row:
            if row["reference"] == row["video"] or row["reference"].suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                raise ValueError("Expected an independent still image")
            row["independent_reference"] = row["reference"]
        rows.append(row)
    if len(rows) > limit:
        raise ValueError(f"Increase Max Prompts to at least {len(rows)} to preserve all video groups")
    for group in ("fit", "validation"):
        if len({r["video"] for r in rows if r["split"] == group}) < 2:
            raise ValueError("Need at least two distinct source videos per split")
    return rows


def prompts(row):
    old, new = row["old"], row["new"]
    target = row.get("teacher") or (
        "object_swap:\nsubject_definitions:\n<Video 1> is the source video: the action, the scene and the camera come from <Video 1>.\n"
        f"<Subject 1> is the {new} in <Picture 1>.\n<Subject 1> replaces every {old} of <Video 1>. "
        f"No {old} is left in any shot.\n\nsummary:\n[video editing + object replacement] "
        f"Replace every {old} in <Video 1> with <Subject 1>, the {new} from <Picture 1>. "
        "Everything else stays exactly as in <Video 1>.")
    variants = [
        f"In <Video 1>, swap the {old} for the {new} shown in <Picture 1>.",
        f"Replace the {old} in the video with the {new} from the picture. Keep everything else unchanged.",
        f"Use the {new} from <Picture 1> instead of the {old} in <Video 1>.",
        f"Put the pictured {new} where the {old} appears in the video.",
    ]
    first = row.get("instruction") or variants[0]
    second = random.Random(str(row["video"].name)).choice(variants[1:])
    return [first.strip().rstrip(".")+".", second], target


def anchors(tokenizer, text, old, new):
    # Token positions are negative offsets from the end of the final H3 text segment.
    ids = tokenizer.encode(text)
    if not ids or len(ids) > 4096:
        raise ValueError("Empty or truncated H3 instruction")
    indices = []
    for name in (old, new):
        match = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I)
        if not match:
            raise ValueError(f"Missing role {name!r} in instruction")
        prefix = tokenizer.encode(text[:match.end()])
        if not prefix or ids[:len(prefix)] != prefix:
            raise ValueError("Role crosses a token boundary")
        indices.append(len(prefix)-1-len(ids))
    indices.append(-1)
    if len(set(indices)) != len(ROLES):
        raise ValueError("Ambiguous prompt roles. End the instruction with punctuation.")
    return indices


def solve(x, y, ridge):
    """Independent residual keys on the final token of each noun span and the sentence end."""
    if ridge <= 0 or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Invalid features or regularization")
    result = {}
    for i, role in enumerate(ROLES):
        a, b = x[:, i].double(), y[:, i].double()
        center, shift = a.mean(0), (b-a).mean(0)
        z = a-center
        gram = z @ z.T
        penalty = ridge * gram.diagonal().mean().clamp_min(1e-10)
        gram.diagonal().add_(penalty)
        dual = torch.linalg.solve(gram, b-a-shift)
        for key, tensor in dict(center=center, shift=shift, basis=z, dual=dual).items():
            result[f"{role}.{key}"] = tensor.float().contiguous()
    return result


def project(x, key, *, mean_only=False):
    out = []
    for i, role in enumerate(ROLES):
        a = x[..., i, :].float()
        b = a + key[role+".shift"]
        if not mean_only:
            b = b + ((a-key[role+".center"]) @ key[role+".basis"].T) @ key[role+".dual"]
        out.append(b)
    return torch.stack(out, dim=-2)


def apply_binding(states, tokenizer, text, old, new, key):
    """Apply a CPU key to the three prompt anchors, preserving the visual prefix exactly."""
    ids = anchors(tokenizer, text, old, new)
    result = states.clone()
    result[..., ids, :] = project(states[..., ids, :].cpu(), key).to(states)
    return result


def evaluate(x, y, key):
    estimates = {"identity": x, "mean": project(x, key, mean_only=True), "key": project(x, key)}
    return {name: {"mse": (pred-y).square().mean().item(),
                   "cosine": torch.nn.functional.cosine_similarity(pred, y, dim=-1).mean().item(),
                   "role_mse": dict(zip(ROLES, (pred-y).square().mean((0, 2)).tolist()))}
            for name, pred in estimates.items()}
