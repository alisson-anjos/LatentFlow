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
    should_stop=lambda: False, on_alignment=None,
):
    """Train the deepest usable attention block, keeping the key and donor weights frozen."""
    if steps < 1 or rank < 1 or lr <= 0:
        raise ValueError("Text adapter training requires positive steps, rank and learning rate.")
    if not 1.0 <= reference_weight < float("inf"):
        raise ValueError("Reference token weight must be finite and at least 1.")
    if not 0 <= contrastive_weight < float("inf") or not 0 < contrastive_margin < 2:
        raise ValueError("Invalid reference contrastive loss weight or cosine margin.")
    if Path(key_file).resolve() == Path(output).resolve():
        raise ValueError("Text adapter export needs a separate output file.")
    with safe_open(str(key_file), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        if meta.get("format") != "platos_key_v1" or meta.get("alignment") != "char_overlap_qwen":
            raise ValueError("Expected a token-aligned linear Plato's Key.")
        if any(name.startswith(("te_lora.", "vis_lora.")) for name in handle.keys()):
            raise ValueError("Text refinement expects a linear key without bundled adapters.")
        key = PlatosKeyResult(*(handle.get_tensor(k) for k in ("R", "scale", "donor_mean", "target_mean")), meta)
    indices = [int(x) for x in json.loads(meta["donor_layers"])]
    if not indices or min(indices) < 0:
        raise ValueError("Use explicit nonnegative donor layer indices for quantized text refinement.")
    if len(prompts) != len(targets) or len(prompts) != len(offsets) or len(prompts) < 4:
        raise ValueError("At least four prompts with target states and tokenizer offsets are required.")
    encoder = TransformersFeatures(source, "bf16", device, indices)
    decoder_layers = _decoder_layers(encoder.model)
    if decoder_layers is None:
        raise ValueError("This Transformers donor does not expose a transformer block list.")
    decoder, name = decoder_layers
    blocks = getattr(decoder, name)
    names = r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
    block_index = next((i for i in range(min(len(blocks), max(indices)) - 1, -1, -1)
                        if any(isinstance(getattr(getattr(blocks[i], "self_attn", None), attr, None), torch.nn.Linear)
                               for attr in ("q_proj", "k_proj", "v_proj", "o_proj"))), None)
    if block_index is None:
        raise ValueError("No compatible attention projections were found before the deepest feature tap.")
    parameters = inject_lora(blocks[block_index], [names], rank, rank, device=device)
    adapters = [(n, m) for n, m in blocks[block_index].named_modules() if isinstance(m, LoRALinear)]
    if warm_start:
        with safe_open(str(warm_start), framework="pt", device="cpu") as handle, torch.no_grad():
            saved_meta = handle.metadata() or {}
            if any(saved_meta.get(k) != meta.get(k) for k in ("donor_model", "target_model", "donor_layers")):
                raise ValueError("Warm start and linear key use different encoders or feature taps.")
            if int(saved_meta.get("lora_rank", 0)) != rank:
                raise ValueError("Warm start requires the same adapter rank.")
            for module_name, module in adapters:
                prefix = f"te_lora.{name}.{block_index}.{module_name}"
                module.lora_down.copy_(handle.get_tensor(f"{prefix}.lora_A"))
                module.lora_up.copy_(handle.get_tensor(f"{prefix}.lora_B"))
    projection = (key.R.float() * key.scale.float()).to(device)
    donor_mean, target_mean = key.donor_mean.float().to(device), key.target_mean.float().to(device)
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    rng = random.Random(42)
    validation_count = validation_count or max(2, min(24, len(prompts) // 5))
    if not 1 <= validation_count < len(prompts):
        raise ValueError("Invalid text adapter validation split.")
    fit_count = len(prompts) - validation_count

    def errors_at(i):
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
        if not covered.any():
            raise RuntimeError("No target token remains within the donor's untruncated text.")
        margins = prediction.new_empty(0)
        if contrastive_weight:
            _, numbers = reference_token_masks(prompts[i], offsets[i][removed:], spans,
                                               device=device, numbers_only=True)
            margins = reference_margins(prediction, expected, numbers)
        return token_error, covered, markers, margins, prediction, expected, xs[0]

    def measure():
        errors, reference_totals, counts = [], {}, {}
        margin_values = []
        scatter_raw, scatter_projected, scatter_target, scatter_labels = [], [], [], []
        with torch.no_grad():
            for i in range(fit_count, len(prompts)):
                if should_stop():
                    raise RuntimeError("Text adapter stopped by the user.")
                token_error, covered, markers, margins, projected, expected, raw = errors_at(i)
                errors.append(float(token_error[covered].mean()))
                margin_values.extend(margins.tolist())
                for label, mask in markers.items():
                    reference_totals[label] = reference_totals.get(label, 0.) + float(token_error[mask].sum())
                    counts[label] = counts.get(label, 0) + int(mask.sum())
                    if on_alignment and mask.any() and len(scatter_labels) < 160:
                        scatter_raw.append(raw[mask].mean(dim=0).float().cpu())
                        scatter_projected.append(projected[mask].mean(dim=0).float().cpu())
                        scatter_target.append(expected[mask].mean(dim=0).float().cpu())
                        scatter_labels.append(label)
        references = {label: {"mse": reference_totals[label] / n, "tokens": n}
                      for label, n in counts.items() if n}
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
            return -stats["accuracy"], -stats["mean_margin"]
        return (sum(r["mse"] for r in references.values()),)

    best = None
    best_reference_score = reference_score(references_before)
    completed = 0
    for step in range(1, steps + 1):
        if should_stop():
            raise RuntimeError("Text adapter stopped by the user.")
        optimizer.zero_grad(set_to_none=True)
        # Keep the expanded tensors that backward needs even after the packing hooks clear live parameters.
        with torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor.detach(), lambda tensor: tensor):
            token_error, covered, markers, margins, *_ = errors_at(rng.randrange(fit_count))
            weights = covered.float()
            if markers and reference_weight > 1.0:
                weights = weights + torch.stack(list(markers.values())).any(dim=0).float() * (reference_weight - 1.0)
            loss = (token_error * weights).sum() / weights.sum()
            if margins.numel():
                loss = loss + contrastive_weight * (contrastive_margin - margins).relu().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Text adapter loss became non-finite.")
        loss.backward()
        if step == 1 and not any(p.grad is not None and p.grad.abs().max().item() > 0 for p in parameters):
            raise RuntimeError("The packed donor did not propagate a gradient to the text adapter.")
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        completed = step
        on_step(step, float(loss.detach()))
        if validate_every and (step % validate_every == 0 or step == steps):
            mse, references, points = measure()
            on_validation(step, mse, references)
            if on_alignment:
                on_alignment(step, mse, points)
            score = reference_score(references)
            if (references and references.keys() == references_before.keys()
                    and mse <= before * 1.01 and score < best_reference_score
                    and all(references[k]["mse"] <= baseline["mse"] * 1.05
                            for k, baseline in references_before.items() if "mse" in baseline)):
                best_reference_score = score
                best = (step, mse, references, [p.detach().cpu().clone() for p in parameters])
    if validate_every:
        if best is None:
            raise RuntimeError("No checkpoint improved reference alignment within the general-error gate.")
        selected_step, after, references_after, best_weights = best
        with torch.no_grad():
            for parameter, saved in zip(parameters, best_weights, strict=True):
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
                        text_validation_prompts=str(validation_count), text_validation_mse_baseline=str(before),
                        text_validation_mse_adapter=str(after), text_max_tokens=str(max_tokens),
                        text_reference_weight=str(reference_weight),
                        text_reference_contrastive_weight=str(contrastive_weight),
                        text_reference_contrastive_margin=str(contrastive_margin),
                        text_reference_validation_baseline=json.dumps(references_before, sort_keys=True),
                        text_reference_validation_adapter=json.dumps(references_after, sort_keys=True))
    if not warm_start:
        key.metadata["text_validation_mse_linear"] = str(before)
    pairs = {f"{name}.{block_index}.{module_name}": (module.lora_down.detach().cpu(), module.lora_up.detach().cpu())
             for module_name, module in adapters}
    save_bundle(key, Path(output), text_pairs=pairs, text_rank=rank, text_alpha=rank)
    return key.metadata
