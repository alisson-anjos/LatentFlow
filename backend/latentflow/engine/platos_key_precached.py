"""Pre-computed target states for Plato's Key: a Hugging Face dataset holds a target model's token states for many
prompts, so a key is calibrated without loading the target model. Layout, under ``<folder>/``: ``text_<set>.jsonl``
(one ``{"prompt", "token_start", "token_end"}`` per line) and ``text_<set>.safetensors`` (``prompt_embeds``, every
prompt's token states one after another), the tokens being those of the target's tokenizer without special tokens.
Donor tokens are matched to the target's by character overlap, which works across tokenizers.

The default is MiniMax-H3's: Qwen3-VL-32B layer-50 states (5120 wide) of prompts in 25 languages plus Ref2VA ones."""

from __future__ import annotations

import gc
import json
from typing import List, Optional, Sequence, Tuple

import torch

DATASET = "Alissonerdx/PlatosKey-H3-Calibration-Dataset"  # MiniMax-H3 (Qwen3-VL-32B layer 50)
FOLDER = "precached_h3_32b"
TARGET_TOKENIZER = "Qwen/Qwen3-VL-32B-Instruct"  # tokenizer.json only: the targets came from its tokens
LANGUAGES = ("en", "zh", "es", "pt", "fr", "de", "ja", "ko", "ru", "ar", "hi", "it", "tr", "pl", "vi", "th", "id",
             "nl", "uk", "sv", "fa", "he", "cs", "ro", "ms")
EXTRA_SETS = ("ref2va",)  # real Ref2VA instruction prompts
_SINK_RMS = 80.0  # a fixed attention-sink first token (H3's has rms about 224) is not fitted


def language_codes(spec: str) -> List[str]:
    """Set names separated by commas; ``all`` stands for the 25 languages of the default dataset."""
    codes: List[str] = []
    for part in (p.strip().lower() for p in str(spec or "").replace(";", ",").split(",")):
        if not part:
            continue
        for code in (LANGUAGES if part == "all" else (part,)):
            if code not in codes:
                codes.append(code)
    return codes or ["en"]


def load_selected_targets(spec: str, max_prompts: int, repo: str, folder: str):
    """Optional group quotas, for example all:250,ref2va:250."""
    if ":" not in spec:
        return load_targets(language_codes(spec), max_prompts, repo, folder)
    groups = []
    seen = set()
    for item in spec.split(","):
        name, sep, count = item.strip().partition(":")
        if not name or not sep or not count.isdecimal() or int(count) < 1:
            raise ValueError(f"Invalid calibration group quota: {item!r}. Expected set:count.")
        codes = language_codes(name)
        if seen.intersection(codes):
            raise ValueError(f"Calibration group {name!r} overlaps a previous group.")
        seen.update(codes)
        groups.append((codes, int(count)))
    if sum(count for _, count in groups) > max_prompts:
        raise ValueError("Calibration group quotas exceed Max Calibration Prompts.")
    loaded = [load_targets(codes, count, repo, folder) for codes, count in groups]
    prompts, targets = [], []
    for index in range(max(len(p) for p, _ in loaded)):
        for group_prompts, group_targets in loaded:
            if index < len(group_prompts):
                prompts.append(group_prompts[index])
                targets.append(group_targets[index])
    return prompts, targets


def load_targets(codes: Sequence[str], max_prompts: int, repo: str = DATASET, folder: str = FOLDER,
                 log=lambda message: None) -> Tuple[List[str], List[torch.Tensor]]:
    """Prompts and their [tokens, 5120] targets, taken in turn from each language up to ``max_prompts``."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    per_code = max(1, -(-int(max_prompts) // len(codes)))
    lists: List[List[Tuple[str, torch.Tensor]]] = []
    for code in codes:
        records = hf_hub_download(repo, f"{folder}/text_{code}.jsonl", repo_type="dataset")
        tensors = hf_hub_download(repo, f"{folder}/text_{code}.safetensors", repo_type="dataset")
        embeds = load_file(tensors)["prompt_embeds"]
        items: List[Tuple[str, torch.Tensor]] = []
        with open(records, encoding="utf-8") as handle:
            for line in handle:
                if len(items) >= per_code:
                    break
                record = json.loads(line)
                prompt = (record.get("prompt") or "").strip()
                start, end = int(record["token_start"]), int(record["token_end"])
                if prompt and end > start:
                    items.append((prompt, embeds[start:end].to(torch.float16).clone()))
        del embeds
        gc.collect()
        log(f"[Plato's Key] Pre-computed H3 targets '{code}': {len(items)} prompts")
        lists.append(items)
    prompts: List[str] = []
    targets: List[torch.Tensor] = []
    for index in range(max(len(items) for items in lists)):  # interleaved: every language in fit and held-out rows
        for items in lists:
            if index < len(items) and len(prompts) < max_prompts:
                prompts.append(items[index][0])
                targets.append(items[index][1])
    return prompts, targets


def target_offsets(prompts: Sequence[str], tokenizer_repo: str = TARGET_TOKENIZER) -> List[Optional[List[Tuple[int, int]]]]:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(hf_hub_download(tokenizer_repo, "tokenizer.json"))
    return [[(int(s), int(e)) for s, e in tokenizer.encode(prompt, add_special_tokens=False).offsets]
            for prompt in prompts]


def overlap_matrix(target: Sequence[Tuple[int, int]], donor: Sequence[Tuple[int, int]]) -> torch.Tensor:
    """[target tokens, donor tokens]: each target token is the mean of the donor tokens sharing its characters,
    weighted by how many characters they share (the nearest donor token when none does)."""
    rows, cols = len(target), len(donor)
    if not rows or not cols:
        return torch.zeros(rows, cols)
    starts, ends = torch.tensor(target, dtype=torch.int64).T
    donor_starts, donor_ends = torch.tensor(donor, dtype=torch.int64).T
    overlap = torch.minimum(ends[:, None], donor_ends) - torch.maximum(starts[:, None], donor_starts)
    matrix = overlap.clamp_min(0).float()
    totals = matrix.sum(dim=1, keepdim=True)
    matrix /= totals.clamp_min(1)
    missing = (totals[:, 0] == 0).nonzero(as_tuple=True)[0]
    if missing.numel():
        # Compare doubled centres to preserve half-character positions exactly.
        distances = ((starts[missing] + ends[missing])[:, None] - (donor_starts + donor_ends)).abs()
        matrix[missing, distances.argmin(dim=1)] = 1.0
    return matrix


def pair_rows(donor_states: Sequence[torch.Tensor], donor_offsets: Sequence[Sequence[Tuple[int, int]]],
              targets: Sequence[torch.Tensor], offsets: Sequence[Optional[Sequence[Tuple[int, int]]]]
              ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Per prompt (donor rows, target rows) of equal length: donor tokens resampled onto the target's tokens."""
    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    for states, d_offsets, target, t_offsets in zip(donor_states, donor_offsets, targets, offsets):
        target = target.float()
        states = states.float()
        if t_offsets is not None and len(t_offsets) == target.shape[0] and len(d_offsets) == states.shape[0]:
            x = overlap_matrix(t_offsets, d_offsets).to(states.device) @ states
        else:  # token counts that do not match their offsets: stretch the donor sequence
            x = torch.nn.functional.interpolate(states.T.unsqueeze(0), size=target.shape[0], mode="linear",
                                                align_corners=False).squeeze(0).T
        if target.shape[0] > 2 and float(target[0].pow(2).mean().sqrt()) > _SINK_RMS:
            x, target = x[1:], target[1:]
        xs.append(x)
        ys.append(target)
    return xs, ys
