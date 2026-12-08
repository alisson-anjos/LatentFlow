"""Refine a frozen token-level Plato's Key with LoRA on a Transformers donor."""

import json
import random
import re
from pathlib import Path

import torch
from safetensors import safe_open

from latentflow.engine.platos_key_engine import PlatosKeyResult
from latentflow.engine.platos_key_precached import pair_rows
from latentflow.models.common.lora import LoRALinear, inject_lora
from latentflow.models.common.platos_bundle import save_bundle
from latentflow.vlm.features import TransformersFeatures, _decoder_layers


REFERENCE_MARKER = re.compile(r"<(Picture|Subject)\s+(\d+)>", re.IGNORECASE)
SPEECH_QUOTE = re.compile(r'"([^"]+)"|“([^”]+)”|「([^」]+)」|«([^»]+)»')


def _eos_token_id(tokenizer) -> int:
    eid = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eid, int) and eid >= 0:
        return eid
    toks = tokenizer.encode(".", add_special_tokens=False)
    return toks[0] if toks else 0


def _forced_qwen_encode(tokenizer, prompt: str, target_offsets, max_tokens: int):
    """UTF-8-safe forced segmentation matching each target token span sequentially through the donor tokenizer.

    Supports cross-lingual pairs formatted as ``"donor_text ||| target_text"`` and dedicated trailing EOS
    alignment when the target ends with a ``(0, 0)`` special EOS token (e.g. CLIP / SAM 3.1).
    """
    has_trailing_eos = (
        len(target_offsets) >= 3
        and target_offsets[-1][0] == 0
        and target_offsets[-1][1] == 0
    )
    space_tok = tokenizer.encode(" ", add_special_tokens=False) or [0]
    eos_id = _eos_token_id(tokenizer)

    if " ||| " in prompt:
        donor_text = prompt.split(" ||| ", 1)[0].strip()
        d_toks = tokenizer.encode(donor_text, add_special_tokens=False)[: max(1, max_tokens - 2)]
        if not d_toks:
            d_toks = space_tok[:1]
        ids = space_tok[:1] + d_toks + ([eos_id] if has_trailing_eos else [])
        n_d = len(d_toks)
        content_positions = [idx for idx, (s, e) in enumerate(target_offsets) if e > s]
        n_c = max(1, len(content_positions))
        q_last: list[int] = []
        split_counts: list[int] = []
        c_rank = 0
        for idx, (s, e) in enumerate(target_offsets):
            if idx == 0 and s == 0 and e == 0:
                q_last.append(0)
                split_counts.append(1)
            elif has_trailing_eos and idx == len(target_offsets) - 1:
                q_last.append(len(ids) - 1)
                split_counts.append(1)
            elif e > s:
                mapped = 1 + min(n_d - 1, int((c_rank + 1) * n_d / n_c) - 1)
                mapped = max(1, mapped)
                q_last.append(mapped)
                split_counts.append(max(1, n_d // n_c))
                c_rank += 1
            else:
                q_last.append(max(0, len(ids) - 1))
                split_counts.append(1)
        return ids, q_last, split_counts

    ids: list[int] = []
    q_last = []
    split_counts = []
    buf = ""
    pending = 0
    n_off = len(target_offsets)
    for j, (start, end) in enumerate(target_offsets):
        seg = prompt[start:end] if end > start else ""
        if not seg:
            if has_trailing_eos and j == n_off - 1 and len(ids) < max_tokens:
                ids.append(eos_id)
                q_last.append(len(ids) - 1)
                split_counts.append(1)
                continue
            if not ids:
                ids.extend(space_tok[:1])
            q_last.append(len(ids) - 1)
            split_counts.append(1)
            continue
        buf += seg
        pending += 1
        # Wait if buf ends on a replacement character or incomplete surrogate sequence
        if buf.endswith("\ufffd"):
            continue
        toks = tokenizer.encode(buf, add_special_tokens=False)
        if not toks:
            toks = space_tok[:1]
        reserve = 1 if has_trailing_eos else 0
        if len(ids) + len(toks) > max_tokens - reserve:
            break
        ids.extend(toks)
        last_idx = len(ids) - 1
        per_split = max(1, len(toks) // pending)
        for _ in range(pending):
            q_last.append(last_idx)
            split_counts.append(per_split)
        buf = ""
        pending = 0
    if buf and pending and len(ids) < max_tokens:
        toks = tokenizer.encode(buf, add_special_tokens=False) or space_tok[:1]
        toks = toks[: max(1, max_tokens - len(ids))]
        ids.extend(toks)
        last_idx = len(ids) - 1
        for _ in range(pending):
            q_last.append(last_idx)
            split_counts.append(max(1, len(toks)))
    if not ids:
        ids = tokenizer.encode(prompt, add_special_tokens=False)[:max_tokens] or [0]
        q_last = [0]
        split_counts = [1]
    return ids, q_last, split_counts


def speech_token_mask(prompt, target_offsets, donor_offsets, *, device):
    """Locate covered target tokens that fall inside quoted speech spans in any language."""
    donor_end = max((end for start, end in donor_offsets if end > start), default=0)
    starts = torch.tensor([start for start, _ in target_offsets], device=device)
    ends = torch.tensor([end for _, end in target_offsets], device=device)
    covered = (ends > starts) & (ends <= donor_end)
    mask = torch.zeros_like(covered)
    for match in SPEECH_QUOTE.finditer(prompt):
        if match.end() > donor_end:
            continue
        left, right = match.span(0)
        mask = mask | (covered & (starts < right) & (ends > left))
    return mask


def reference_token_masks(prompt, target_offsets, donor_offsets, *, device, numbers_only=False):
    """Keep covered target rows and locate the tokens of each complete reference marker."""
    donor_end = max((end for start, end in donor_offsets if end > start), default=0)
    starts = torch.tensor([start for start, _ in target_offsets], device=device)
    ends = torch.tensor([end for _, end in target_offsets], device=device)
    covered = (ends > starts) & (ends <= donor_end)
    markers = {}
    for match in REFERENCE_MARKER.finditer(prompt):
        if match.end() > donor_end:
            continue
        label = f"{match.group(1).lower()}_{match.group(2)}"
        left, right = match.span(2 if numbers_only else 0)
        overlap = covered & (starts < right) & (ends > left)
        markers[label] = markers[label] | overlap if label in markers else overlap
    return covered, markers


def reference_margins(prediction, target, number_masks):
    """Contrast each marker's number against the other numbers of its own kind in the prompt."""
    examples = {}
    for label, mask in number_masks.items():
        if mask.any():
            predicted = torch.nn.functional.normalize(prediction[mask].mean(dim=0), dim=0)
            expected = torch.nn.functional.normalize(target[mask].mean(dim=0), dim=0)
            examples[label] = predicted, expected
    margins = []
    for label, (predicted, expected) in examples.items():
        kind = label.partition("_")[0]
        negatives = [predicted @ other_target for other, (_, other_target) in examples.items()
                     if other != label and other.partition("_")[0] == kind]
        if negatives:
            margins.append((predicted @ expected) - torch.stack(negatives).max())
    return torch.stack(margins) if margins else prediction.new_empty(0)


def train_quantized_text_adapter(
    source, key_file, output, prompts, targets, offsets, *, device, steps, rank, lr,
    max_tokens=512, on_step=lambda step, loss: None, validation_count=None, reference_weight=1.0,
    validate_every=0, on_validation=lambda step, mse, refs: None, warm_start=None,
    contrastive_weight=0.0, contrastive_margin=0.08,
    adapter_blocks=1, speech_weight=1.0, cosine_weight=0.0,
    rl_alignment=False, rl_temperature=1.0, reward_fn=None,
    joint_projection=False, proj_lr=0.0005, grad_accum=1, max_target_norm=0.0,
    should_stop=lambda: False, on_alignment=None, on_status=None,
):
    """Train one or more deepest usable attention blocks, optionally jointly optimizing R and target_mean."""
    if steps < 1 or rank < 1 or lr <= 0:
        raise ValueError("Text adapter training requires positive steps, rank and learning rate.")
    if grad_accum < 1:
        raise ValueError("grad_accum must be at least 1.")
    if joint_projection and proj_lr <= 0:
        raise ValueError("proj_lr must be positive when joint_projection is enabled.")
    if not 0.0 <= max_target_norm < float("inf"):
        raise ValueError("max_target_norm must be finite and nonnegative.")
    if not 1.0 <= reference_weight < float("inf"):
        raise ValueError("Reference token weight must be finite and at least 1.")
    if not 1.0 <= speech_weight < float("inf"):
        raise ValueError("Speech token weight must be finite and at least 1.")
    if not 0.0 <= cosine_weight < float("inf"):
        raise ValueError("Cosine loss weight must be finite and nonnegative.")
    if adapter_blocks < 1:
        raise ValueError("adapter_blocks must be at least 1.")
    if not 0 <= contrastive_weight < float("inf") or not 0 < contrastive_margin < 2:
        raise ValueError("Invalid reference contrastive loss weight or cosine margin.")
    if Path(key_file).resolve() == Path(output).resolve():
        raise ValueError("Text adapter export needs a separate output file.")
    preserved_vision: dict[str, torch.Tensor] = {}
    base_has_te_lora = False
    with safe_open(str(key_file), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        alignment = meta.get("alignment") or meta.get("alignment_mode") or ""
        if meta.get("format") != "platos_key_v1" or alignment not in ("char_overlap_qwen", "forced_qwen_seg", "sentence"):
            raise ValueError("Expected a Plato's Key v1 (char_overlap_qwen, forced_qwen_seg, or sentence).")
        for tname in handle.keys():
            if tname.startswith(("vis_lora.", "vision_")):
                preserved_vision[tname] = handle.get_tensor(tname)
            elif tname.startswith("te_lora."):
                base_has_te_lora = True
        key = PlatosKeyResult(*(handle.get_tensor(k) for k in ("R", "scale", "donor_mean", "target_mean")), meta)
    if base_has_te_lora and warm_start is None:
        warm_start = key_file
    use_forced_seg = alignment in ("forced_qwen_seg", "sentence")
    indices = [int(x) for x in json.loads(meta["donor_layers"])]
    if not indices or min(indices) < 0:
        raise ValueError("Use explicit nonnegative donor layer indices for quantized text refinement.")
    if len(prompts) != len(targets) or len(prompts) != len(offsets) or len(prompts) < 4:
        raise ValueError("At least four prompts with target states and tokenizer offsets are required.")
    if on_status:
        on_status("loading", "Loading donor checkpoint & quantized hooks", 15, Path(str(source)).name)
    encoder = TransformersFeatures(source, "bf16", device, indices)
    if on_status:
        on_status("loading", "Donor loaded — injecting LoRA adapters", 25, f"{len(indices)} feature taps")
    decoder_layers = _decoder_layers(encoder.model)
    if decoder_layers is None:
        raise ValueError("This Transformers donor does not expose a transformer block list.")
    decoder, name = decoder_layers
    blocks = getattr(decoder, name)
    names = (
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
        r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
        r"|mlp\.(gate_proj|up_proj|down_proj)"
        r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
    )
    usable_blocks = [
        i for i in range(min(len(blocks), max(indices)) - 1, -1, -1)
        if any(
            isinstance(mod, torch.nn.Linear) and re.search(names, mname)
            for mname, mod in blocks[i].named_modules()
        )
    ]
    if not usable_blocks:
        raise ValueError("No compatible attention projections were found before the deepest feature tap.")
    selected_blocks = sorted(usable_blocks[:int(adapter_blocks)])
    block_index = selected_blocks[-1]
    parameters = []
    adapters = []
    for b_idx in selected_blocks:
        parameters.extend(inject_lora(blocks[b_idx], [names], rank, rank, device=device))
        for module_name, module in blocks[b_idx].named_modules():
            if isinstance(module, LoRALinear):
                adapters.append((b_idx, module_name, module))
    if warm_start:
        with safe_open(str(warm_start), framework="pt", device="cpu") as handle, torch.no_grad():
            saved_meta = handle.metadata() or {}
            if any(saved_meta.get(k) != meta.get(k) for k in ("donor_model", "target_model", "donor_layers")):
                raise ValueError("Warm start and linear key use different encoders or feature taps.")
            if int(saved_meta.get("lora_rank", 0)) != rank:
                raise ValueError("Warm start requires the same adapter rank.")
            saved_keys = set(handle.keys())
            for b_idx, module_name, module in adapters:
                prefix = f"te_lora.{name}.{b_idx}.{module_name}"
                if f"{prefix}.lora_A" in saved_keys and f"{prefix}.lora_B" in saved_keys:
                    module.lora_down.copy_(handle.get_tensor(f"{prefix}.lora_A"))
                    module.lora_up.copy_(handle.get_tensor(f"{prefix}.lora_B"))
    donor_mean = key.donor_mean.float().to(device)
    if joint_projection:
        projection = torch.nn.Parameter((key.R.float() * key.scale.float()).to(device))
        target_mean = torch.nn.Parameter(key.target_mean.float().to(device))
        opt_params = [
            {"params": parameters, "lr": lr},
            {"params": [projection, target_mean], "lr": float(proj_lr)},
        ]
        all_trainable = list(parameters) + [projection, target_mean]
        optimizer = torch.optim.AdamW(opt_params)
    else:
        projection = (key.R.float() * key.scale.float()).to(device)
        target_mean = key.target_mean.float().to(device)
        all_trainable = list(parameters)
        optimizer = torch.optim.AdamW(parameters, lr=lr)
    # Cosine LR schedule with short warmup (smooth convergence without late-stage oscillation)
    warmup = max(1, min(50, steps // 20))
    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup:
            return float(cur_step + 1) / float(warmup)
        progress = float(cur_step - warmup) / float(max(1, steps - warmup))
        import math
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = random.Random(42)
    validation_count = validation_count or max(2, min(24, len(prompts) // 5))
    if not 1 <= validation_count < len(prompts):
        raise ValueError("Invalid text adapter validation split.")
    fit_count = len(prompts) - validation_count

    def errors_at(i):
        if use_forced_seg:
            ids, q_last, split_counts = _forced_qwen_encode(encoder.tokenizer, prompts[i], offsets[i], max_tokens)
            states = encoder.batch_states_grad([ids], indices)
            hidden = torch.cat([layer[0].float() for layer in states], dim=-1)
            if hidden.shape[-1] != projection.shape[0]:
                raise RuntimeError("The donor states do not match the key's projection width.")
            n_y = min(len(q_last), len(targets[i]), len(offsets[i]))
            sel = torch.tensor(q_last[:n_y], dtype=torch.long, device=device)
            x_aligned = hidden.index_select(0, sel)
            expected = targets[i][:n_y].to(device).float()
            prediction = (x_aligned - donor_mean) @ projection + target_mean
            token_error = (prediction - expected).square().mean(dim=-1)
            used_offsets = offsets[i][:n_y]
            ref_prompt = prompts[i].split(" ||| ", 1)[1].strip() if " ||| " in prompts[i] else prompts[i]
            covered, markers = reference_token_masks(ref_prompt, used_offsets, used_offsets, device=device)
            # Explicitly supervise trailing CLIP/SAM3 EOS token (offset (0, 0) at final position)
            has_eos = n_y >= 3 and used_offsets[-1] == (0, 0)
            eos_mask = torch.zeros(n_y, dtype=torch.bool, device=device)
            if has_eos:
                covered = covered.clone()
                covered[-1] = True
                eos_mask[-1] = True
            split_mask = torch.tensor([c >= 2 for c in split_counts[:n_y]], dtype=torch.bool, device=device)
            if max_target_norm and max_target_norm > 0.0:
                non_sink = expected.norm(dim=-1) < float(max_target_norm)
                if (covered & non_sink).any():
                    covered = covered & non_sink
                    markers = {k: (m & non_sink) for k, m in markers.items()}
            if not covered.any():
                covered = torch.ones(n_y, dtype=torch.bool, device=device)
            speech_mask = speech_token_mask(ref_prompt, used_offsets, used_offsets, device=device) & covered
            margins = prediction.new_empty(0)
            if contrastive_weight:
                _, numbers = reference_token_masks(ref_prompt, used_offsets, used_offsets,
                                                   device=device, numbers_only=True)
                margins = reference_margins(prediction, expected, numbers)
            return token_error, covered, markers, speech_mask, split_mask & covered, eos_mask & covered, margins, prediction, expected, x_aligned

        ids, spans = encoder.tokenize(prompts[i], max_tokens)
        states = encoder.batch_states_grad([ids], indices)
        hidden = torch.cat([layer[0].float() for layer in states], dim=-1)
        if hidden.shape[-1] != projection.shape[0]:
            raise RuntimeError("The donor states do not match the key's projection width.")
        xs, ys = pair_rows([hidden], [spans], [targets[i]], [offsets[i]])
        prediction = (xs[0] - donor_mean) @ projection + target_mean
        expected = ys[0].to(device)
        token_error = (prediction - expected).square().mean(dim=-1)
        if len(offsets[i]) != len(targets[i]) or len(spans) != len(hidden):
            raise RuntimeError("Cannot verify reference alignment because feature rows and tokenizer offsets differ.")
        removed = len(targets[i]) - len(token_error)
        covered, markers = reference_token_masks(prompts[i], offsets[i][removed:], spans, device=device)
        if max_target_norm and max_target_norm > 0.0:
            non_sink = expected.norm(dim=-1) < float(max_target_norm)
            if (covered & non_sink).any():
                covered = covered & non_sink
                markers = {k: (m & non_sink) for k, m in markers.items()}
        if not covered.any():
            raise RuntimeError("No target token remains within the donor's untruncated text.")
        speech_mask = speech_token_mask(prompts[i], offsets[i][removed:], spans, device=device) & covered
        split_mask = torch.zeros_like(covered)
        eos_mask = torch.zeros_like(covered)
        margins = prediction.new_empty(0)
        if contrastive_weight:
            _, numbers = reference_token_masks(prompts[i], offsets[i][removed:], spans,
                                               device=device, numbers_only=True)
            margins = reference_margins(prediction, expected, numbers)
        return token_error, covered, markers, speech_mask, split_mask, eos_mask, margins, prediction, expected, xs[0]

    def measure():
        errors, reference_totals, counts = [], {}, {}
        margin_values = []
        speech_err_sum, speech_cos_sum, speech_tok_count = 0.0, 0.0, 0
        all_cos_sum, all_tok_count = 0.0, 0
        eos_cos_sum, eos_norm_err_sum, eos_count = 0.0, 0.0, 0
        scatter_raw, scatter_projected, scatter_target, scatter_labels = [], [], [], []
        total_val = max(1, len(prompts) - fit_count)
        with torch.no_grad():
            for v_idx, i in enumerate(range(fit_count, len(prompts)), start=1):
                if should_stop():
                    raise RuntimeError("Text adapter stopped by the user.")
                if on_status and (v_idx == 1 or v_idx % 8 == 0 or v_idx == total_val):
                    on_status("validating", f"Validating token alignment ({v_idx}/{total_val})",
                              int(25 + 15 * (v_idx / total_val)), f"{v_idx}/{total_val} prompts")
                token_error, covered, markers, speech_mask, _split_mask, eos_mask, margins, projected, expected, raw = errors_at(i)
                errors.append(float(token_error[covered].mean()))
                cos_tok = torch.nn.functional.cosine_similarity(projected, expected, dim=-1)
                all_cos_sum += float(cos_tok[covered].sum())
                all_tok_count += int(covered.sum())
                if eos_mask.any():
                    eos_cos_sum += float(cos_tok[eos_mask].mean())
                    eos_norm_err_sum += float((projected[eos_mask][0].norm() - expected[eos_mask][0].norm()).abs())
                    eos_count += 1
                if speech_mask.any():
                    speech_err_sum += float(token_error[speech_mask].sum())
                    speech_cos_sum += float(cos_tok[speech_mask].sum())
                    speech_tok_count += int(speech_mask.sum())
                margin_values.extend(margins.tolist())
                for label, mask in markers.items():
                    reference_totals[label] = reference_totals.get(label, 0.) + float(token_error[mask].sum())
                    counts[label] = counts.get(label, 0) + int(mask.sum())
                    if on_alignment and mask.any() and len(scatter_labels) < 160:
                        scatter_raw.append(raw[mask].mean(dim=0).float().cpu())
                        scatter_projected.append(projected[mask].mean(dim=0).float().cpu())
                        scatter_target.append(expected[mask].mean(dim=0).float().cpu())
                        scatter_labels.append(label)
                if not markers and on_alignment and covered.any() and len(scatter_labels) < 160:
                    scatter_raw.append(raw[covered].mean(dim=0).float().cpu())
                    scatter_projected.append(projected[covered].mean(dim=0).float().cpu())
                    scatter_target.append(expected[covered].mean(dim=0).float().cpu())
                    lbl = prompts[i].strip()
                    if " ||| " in lbl:
                        a, b = [s.strip() for s in lbl.split(" ||| ", 1)]
                        lbl = f"{a[:12]}→{b[:12]}"
                    scatter_labels.append(lbl[:24])
        references = {label: {"mse": reference_totals[label] / n, "tokens": n}
                      for label, n in counts.items() if n}
        if speech_tok_count > 0:
            references["speech"] = {
                "mse": speech_err_sum / speech_tok_count,
                "cosine": speech_cos_sum / speech_tok_count,
                "tokens": speech_tok_count,
            }
        if all_tok_count > 0:
            references["cosine"] = {"mean": all_cos_sum / all_tok_count, "tokens": all_tok_count}
        if eos_count > 0:
            references["eos"] = {
                "cosine": eos_cos_sum / eos_count,
                "norm_err": eos_norm_err_sum / eos_count,
                "tokens": eos_count,
            }
        if len(scatter_projected) >= 4:
            p_mat = torch.nn.functional.normalize(torch.stack(scatter_projected), dim=-1)
            t_mat = torch.nn.functional.normalize(torch.stack(scatter_target), dim=-1)
            sim = p_mat @ t_mat.T
            nn_idx = sim.argmax(dim=-1)
            n_val_m = int(sim.shape[0])
            n_top1 = int((nn_idx == torch.arange(n_val_m)).sum().item())
            references["match"] = {"top1": n_top1 / max(1, n_val_m), "matched": n_top1, "total": n_val_m}
        if contrastive_weight:
            if not margin_values:
                raise RuntimeError("Contrastive validation needs prompts containing different reference numbers.")
            references["contrastive"] = {"pairs": len(margin_values),
                                          "accuracy": sum(m > 0 for m in margin_values) / len(margin_values),
                                          "mean_margin": sum(margin_values) / len(margin_values)}
        points = []
        if len(scatter_labels) >= 2:
            from latentflow.engine.platos_key_engine import _compute_2d_alignment_scatter

            points = _compute_2d_alignment_scatter(torch.stack(scatter_raw), torch.stack(scatter_projected),
                                                   torch.stack(scatter_target), scatter_labels)
        return sum(errors) / len(errors), references, points

    before, references_before, points = measure()
    on_validation(0, before, references_before)
    if on_alignment:
        on_alignment(0, before, points)

    def reference_score(references):
        if contrastive_weight:
            stats = references["contrastive"]
            speech_mse = references["speech"]["mse"] if "speech" in references else 0.0
            return -stats["accuracy"], -stats["mean_margin"], speech_mse
        if "speech" in references and speech_weight > 1.0:
            return (
                references["speech"]["mse"],
                -references["speech"]["cosine"],
                -references.get("cosine", {}).get("mean", 0.0),
            )
        if "speech" in references:
            return (references["speech"]["mse"], sum(r["mse"] for k, r in references.items() if k != "speech" and "mse" in r))
        return (sum(r["mse"] for r in references.values() if "mse" in r),)

    # RL-style per-prompt advantage / hard-example tracker
    prompt_rewards = [0.0] * fit_count
    prompt_seen = [False] * fit_count

    def pick_fit_index():
        if not rl_alignment or not any(prompt_seen):
            return rng.randrange(fit_count)
        seen_vals = [r for r, s in zip(prompt_rewards, prompt_seen) if s]
        mean_r = sum(seen_vals) / len(seen_vals)
        # Higher sampling weight for prompts with lower reward (harder speech / alignment examples)
        temp = max(0.05, float(rl_temperature))
        scores = [-(r - mean_r) / temp if s else 0.5 for r, s in zip(prompt_rewards, prompt_seen)]
        max_s = max(scores)
        probs = [float(torch.exp(torch.tensor(s - max_s))) for s in scores]
        return rng.choices(range(fit_count), weights=probs, k=1)[0]

    best = None
    best_reference_score = reference_score(references_before)
    best_mse = before
    best_match_score = (-references_before.get("match", {}).get("top1", 0.0), before)
    completed = 0
    # Compact queues of recent normalized target vectors for InfoNCE match-maximization (MoCo-style, <128 KB VRAM)
    target_queue: list[torch.Tensor] = []
    eos_queue: list[torch.Tensor] = []
    queue_cap = 64
    for step in range(1, steps + 1):
        if should_stop():
            raise RuntimeError("Text adapter stopped by the user.")
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        accum = int(grad_accum)
        for _ in range(accum):
            idx = pick_fit_index()
            # Keep the expanded tensors that backward needs even after the packing hooks clear live parameters.
            with torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor.detach(), lambda tensor: tensor):
                token_error, covered, markers, speech_mask, split_mask, eos_mask, margins, prediction, expected, _ = errors_at(idx)
                weights = covered.float()
                if markers and reference_weight > 1.0:
                    weights = weights + torch.stack(list(markers.values())).any(dim=0).float() * (reference_weight - 1.0)
                if speech_mask.any() and speech_weight > 1.0:
                    weights = weights + speech_mask.float() * (speech_weight - 1.0)
                if split_mask.any():
                    # Upweight tokens where the donor tokenizer splits a target token into >=2 subwords
                    weights = weights + split_mask.float() * 1.0
                if eos_mask.any():
                    # Give trailing CLIP/SAM3 EOS token 2.5x weight so presence_head fires sharply without drowning content tokens
                    weights = weights + eos_mask.float() * 1.5
                if rl_alignment:
                    # Group-normalized per-token advantage weighting (GRPO-style focus on hardest tokens)
                    with torch.no_grad():
                        cos_t = torch.nn.functional.cosine_similarity(prediction, expected, dim=-1)
                        focus = speech_mask if speech_mask.any() else covered
                        r_val = float(cos_t[focus].mean())
                        if reward_fn is not None:
                            ext = reward_fn(step, prompts[idx], prediction.detach())
                            if ext is not None:
                                r_val = float(ext)
                        prompt_rewards[idx] = r_val if not prompt_seen[idx] else (0.7 * prompt_rewards[idx] + 0.3 * r_val)
                        prompt_seen[idx] = True
                        # Upweight tokens with below-average cosine reward inside this prompt
                        adv = (cos_t[covered].mean() - cos_t).clamp(min=0.0)
                        adv_scale = 1.0 + (adv / (adv.std().clamp(min=1e-4) + 1e-4)).clamp(max=3.0)
                    weights = weights * adv_scale
                loss = (token_error * weights).sum() / weights.sum()
                if cosine_weight > 0.0:
                    cos_loss = (1.0 - torch.nn.functional.cosine_similarity(prediction, expected, dim=-1))
                    loss = loss + cosine_weight * ((cos_loss * weights).sum() / weights.sum())
                    # In-batch / queue InfoNCE loss to directly maximize Top-1 Match separation
                    p_vec = torch.nn.functional.normalize((prediction * weights.unsqueeze(-1)).sum(dim=0) / weights.sum(), dim=-1)
                    t_vec = torch.nn.functional.normalize((expected * weights.unsqueeze(-1)).sum(dim=0) / weights.sum(), dim=-1)
                    if len(target_queue) >= 8:
                        neg_bank = torch.stack(target_queue, dim=0).to(device)
                        bank = torch.cat([t_vec.detach().unsqueeze(0), neg_bank], dim=0)  # [1 + Q, D]
                        logits = (p_vec.unsqueeze(0) @ bank.T) / 0.15
                        # Ignore near-identical targets in queue (cos > 0.98) so duplicates don't fight
                        dup_mask = (t_vec.detach().unsqueeze(0) @ neg_bank.T).squeeze(0) > 0.98
                        if dup_mask.any():
                            logits[0, 1:][dup_mask] = -1e4
                        infonce = torch.nn.functional.cross_entropy(logits, torch.zeros(1, dtype=torch.long, device=device))
                        loss = loss + 0.04 * infonce
                    target_queue.append(t_vec.detach().cpu())
                    if len(target_queue) > queue_cap:
                        target_queue.pop(0)
                if eos_mask.any():
                    pred_eos = prediction[eos_mask][0]
                    targ_eos = expected[eos_mask][0]
                    # Gentle EOS L2-norm matching for SAM 3.1 presence_head calibration (scaled to match mean-dim MSE)
                    loss = loss + 0.02 * (pred_eos.norm() - targ_eos.norm()).square()
                    if cosine_weight > 0.0:
                        p_eos = torch.nn.functional.normalize(pred_eos, dim=-1)
                        t_eos = torch.nn.functional.normalize(targ_eos, dim=-1)
                        if len(eos_queue) >= 8:
                            neg_eos = torch.stack(eos_queue, dim=0).to(device)
                            ebank = torch.cat([t_eos.detach().unsqueeze(0), neg_eos], dim=0)
                            elogits = (p_eos.unsqueeze(0) @ ebank.T) / 0.15
                            edup = (t_eos.detach().unsqueeze(0) @ neg_eos.T).squeeze(0) > 0.98
                            if edup.any():
                                elogits[0, 1:][edup] = -1e4
                            loss = loss + 0.04 * torch.nn.functional.cross_entropy(
                                elogits, torch.zeros(1, dtype=torch.long, device=device)
                            )
                        eos_queue.append(t_eos.detach().cpu())
                        if len(eos_queue) > queue_cap:
                            eos_queue.pop(0)
                if margins.numel():
                    loss = loss + contrastive_weight * (contrastive_margin - margins).relu().mean()
                micro_loss = loss / accum
            if not torch.isfinite(micro_loss):
                raise RuntimeError("Text adapter loss became non-finite.")
            micro_loss.backward()
            step_loss += float(micro_loss.detach())
        if step == 1 and not any(p.grad is not None and p.grad.abs().max().item() > 0 for p in parameters):
            raise RuntimeError("The packed donor did not propagate a gradient to the text adapter.")
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        completed = step
        on_step(step, step_loss)
        if validate_every and (step % validate_every == 0 or step == steps):
            mse, references, points = measure()
            on_validation(step, mse, references)
            if on_alignment:
                on_alignment(step, mse, points)
            score = reference_score(references)
            has_ref_keys = any(k not in ("speech", "cosine", "match", "eos") for k in references_before)
            if contrastive_weight > 0.0 and has_ref_keys:
                improved = (
                    references.keys() == references_before.keys()
                    and mse <= before * 1.01 and score < best_reference_score
                    and all(references[k]["mse"] <= baseline["mse"] * 1.05
                            for k, baseline in references_before.items() if "mse" in baseline)
                )
            elif "speech" in references and speech_weight > 1.0:
                sp_mse = references["speech"]["mse"]
                sp_cos = references["speech"]["cosine"]
                all_cos = references.get("cosine", {}).get("mean", 0.0)
                speech_score = (sp_mse, -sp_cos, -all_cos)
                improved = speech_score < best_reference_score
                score = speech_score
            else:
                # Prefer higher Top-1 Match rate when MSE is also improving or within 3% of best
                match_top1 = references.get("match", {}).get("top1", 0.0)
                cur_match_score = (-match_top1, mse)
                improved = (
                    (cur_match_score < best_match_score and mse <= best_mse * 1.03)
                    or mse < best_mse * 0.98
                )
                if improved:
                    best_match_score = min(best_match_score, cur_match_score)
            if improved:
                best_reference_score = score
                best_mse = mse
                best = (step, mse, references, [p.detach().cpu().clone() for p in all_trainable])
    if validate_every:
        if best is None:
            raise RuntimeError("No checkpoint improved alignment within the validation gate.")
        selected_step, after, references_after, best_weights = best
        with torch.no_grad():
            for parameter, saved in zip(all_trainable, best_weights, strict=True):
                parameter.copy_(saved)
    else:
        selected_step = completed
        after, references_after, points = measure()
        on_validation(completed, after, references_after)
        if on_alignment:
            on_alignment(completed, after, points)
    key.metadata.update(variant="pk_lora_token", text_adapter_steps=str(selected_step),
                        text_validation_baseline="warm_start" if warm_start else "linear",
                        text_adapter_steps_run=str(completed), text_adapter_block=str(block_index),
                        text_adapter_blocks=json.dumps(selected_blocks),
                        text_validation_prompts=str(validation_count), text_validation_mse_baseline=str(before),
                        text_validation_mse_adapter=str(after), text_max_tokens=str(max_tokens),
                        text_reference_weight=str(reference_weight),
                        text_speech_weight=str(speech_weight),
                        text_cosine_weight=str(cosine_weight),
                        text_rl_alignment=str(bool(rl_alignment)).lower(),
                        text_joint_projection=str(bool(joint_projection)).lower(),
                        text_grad_accum=str(int(grad_accum)),
                        text_max_target_norm=str(float(max_target_norm)),
                        text_reference_contrastive_weight=str(contrastive_weight),
                        text_reference_contrastive_margin=str(contrastive_margin),
                        text_reference_validation_baseline=json.dumps(references_before, sort_keys=True),
                        text_reference_validation_adapter=json.dumps(references_after, sort_keys=True))
    if joint_projection:
        key.R = projection.detach().cpu().to(dtype=key.R.dtype).contiguous()
        key.scale = torch.tensor([1.0], dtype=key.scale.dtype)
        key.target_mean = target_mean.detach().cpu().to(dtype=key.target_mean.dtype).contiguous()
        key.metadata["solver"] = "ridge_joint_lora"
    if not warm_start:
        key.metadata["text_validation_mse_linear"] = str(before)
    pairs = {f"{name}.{b_idx}.{module_name}": (module.lora_down.detach().cpu(), module.lora_up.detach().cpu())
             for b_idx, module_name, module in adapters}
    save_bundle(key, Path(output), text_pairs=pairs, text_rank=rank, text_alpha=rank,
                extra_tensors=preserved_vision or None)
    return key.metadata
