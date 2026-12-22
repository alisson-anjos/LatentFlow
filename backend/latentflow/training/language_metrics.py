"""Language evaluation shared by scratch and adapter workflows."""
import hashlib
import json
import math
import time

import torch
import torch.nn.functional as F


def compare(a, b):
    if a.get("evaluation_key") != b.get("evaluation_key"):
        raise ValueError("Compare the same evaluation inputs")
    values = {}
    for key in sorted(a.keys() & b.keys()):
        if all(type(x) in (float, int) and math.isfinite(x) for x in (a[key], b[key])):
            values[key] = b[key] - a[key]
    if not values:
        raise ValueError("Connect two results with shared numeric metrics")
    return values


@torch.no_grad()
def evaluate_windows(net, windows, prompt, count, stop):
    windows.check(net)
    tok = windows.tokenizer
    device = next(net.parameters()).device
    net.eval()
    total = correct = 0
    nll = 0.
    started = time.perf_counter()
    for window in windows:
        if stop():
            raise InterruptedError("Evaluation stopped")
        ids = torch.tensor(window.tolist(), device=device)
        logits = net(ids[None, :-1])[0].float()
        targets = ids[1:].to(logits.device)
        nll += F.cross_entropy(logits, targets, reduction="sum").item()
        correct += (logits.argmax(-1) == targets).sum().item()
        total += len(targets)
    elapsed = time.perf_counter() - started
    prefix = tok.encode(prompt).ids
    answer = []
    if prefix:
        for _ in range(count):
            if stop():
                raise InterruptedError("Generation stopped")
            context = (prefix + answer)[-net.blueprint.stem.max_seq_len:]
            logits = net(torch.tensor([context], device=device))[0, -1, :tok.get_vocab_size()]
            token = logits.argmax().item()
            if token == tok.token_to_id("<|endoftext|>"):
                break
            answer.append(token)
    return dict(perplexity=math.exp(nll / total), accuracy=correct / total, tokens=total,
                tokens_per_second=total / max(elapsed, 1e-9), parameters=sum(p.numel() for p in net.parameters()),
                evaluation_key=f"{windows.key}:{windows.length}", sample=tok.decode(answer))


@torch.no_grad()
def benchmark(model, rows, stop):
    """Mean continuation log probability for text choices or ARC-style labeled choices."""
    if not rows:
        raise ValueError("Provide at least one question")
    scratch = hasattr(model, "blueprint")
    net = model.eval() if scratch else model.load()
    tok = getattr(model, "tokenizer", None)
    if tok is None:
        raise ValueError("Train with token windows before scoring multiple-choice questions")
    device = next(net.parameters()).device

    def encode(text):
        result = tok.encode(text, add_special_tokens=False)
        return result.ids if scratch else result

    hits = 0
    for row in rows:
        if stop():
            raise InterruptedError("Benchmark stopped")
        choices = row["choices"]
        answer = row.get("answer", row.get("answerKey"))
        if isinstance(choices, dict):
            answer = choices["label"].index(answer)
            choices = choices["text"]
        prefix = encode(row["question"].rstrip())
        if not prefix or len(choices) < 2 or not isinstance(answer, int) or not 0 <= answer < len(choices):
            raise ValueError("Expected question, choices and zero-based answer index")
        scores = []
        for option in choices:
            tail = encode(" " + option.strip())
            if not tail or not option.strip():
                raise ValueError("Empty option")
            ids = torch.tensor([prefix + tail], device=device)
            logits = net(ids[:, :-1]) if scratch else net(input_ids=ids[:, :-1]).logits
            scores.append(-F.cross_entropy(logits[0, -len(tail):].float(), ids[0, -len(tail):].to(logits.device)).item())
        hits += scores.index(max(scores)) == answer
    key = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return dict(accuracy=hits / len(rows), questions=len(rows), evaluation_key=key)
