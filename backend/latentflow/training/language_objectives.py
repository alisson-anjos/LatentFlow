"""Adapter objectives using the frozen backbone as a reference."""
import json

import torch
import torch.nn.functional as F

from latentflow.models.common.lora import lora_disabled


def verify(text, row, params):
    expected = str(row.get("expected", params["expected"]))
    if params["mode"] == "Exact":
        return text.strip() == expected.strip()
    if params["mode"] == "Regex":
        import regex
        return bool(regex.fullmatch(expected, text, timeout=.1))
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def kto(model, pair, other, beta):
    """Balanced desirable/undesirable KTO with mismatched responses for the KL estimate."""
    from latentflow.training.language import Sequence, score

    def mismatch(prompt, response):
        start = next(i for i, t in enumerate(prompt.labels) if t != -100)
        offset = next(i for i, t in enumerate(response.labels) if t != -100)
        ids = prompt.ids[:start] + response.ids[offset:]
        return Sequence(ids, [-100] * start + response.labels[offset:], [len(ids)], [])

    with torch.no_grad():
        swapped = [mismatch(x, y) for x, y in zip(pair, other)]
        ratios = torch.stack([score(model, x, False) for x in swapped])
        with lora_disabled(model):
            ratios -= torch.stack([score(model, x, False) for x in swapped])
            reference = torch.stack([score(model, x, False) for x in pair])
        baseline = ratios.mean().clamp_min(0)
    delta = torch.stack([score(model, x, False) for x in pair]) - reference - baseline
    return (torch.sigmoid(-beta * delta[0]) + torch.sigmoid(beta * delta[1])) / 2


def supervised(model, row, params):
    batch = row.batch(model.device, model.dtype)
    kl, router = params.get("kl", 0), params.get("moe", 0)
    if not kl and not router:
        return model(**batch, use_cache=False).loss
    labels = batch.pop("labels")[:, 1:]
    valid = labels != -100
    if kl:
        with torch.no_grad(), lora_disabled(model):
            teacher = model(**batch, use_cache=False).logits[:, :-1][valid].float().softmax(-1)
    if router:
        batch["output_router_logits"] = True
    output = model(**batch, use_cache=False)
    logits = output.logits[:, :-1][valid].float()
    loss = F.cross_entropy(logits, labels[valid])
    if kl:
        loss = loss + kl * F.kl_div(logits.log_softmax(-1), teacher, reduction="batchmean")
    if router:
        if getattr(output, "aux_loss", None) is None:
            raise ValueError("This model does not expose a router auxiliary loss")
        loss = loss + router * output.aux_loss
    return loss


def grpo(model, tokenizer, row, params, stop):
    """One on-policy update per fresh rollout group. The old policy is the detached current policy."""
    from latentflow.training.language import messages

    turns = messages(row)
    if turns and turns[-1]["role"] == "assistant":
        turns = turns[:-1]
    if not turns or row.get("image"):
        raise ValueError("GRPO requires a text prompt")
    prefix = tokenizer.apply_chat_template(turns, tokenize=True, add_generation_prompt=True, return_dict=False)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("GRPO requires an EOS token")
    with torch.no_grad():
        ids = torch.tensor([prefix], device=model.device)
        outputs = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                 temperature=1., top_k=0, top_p=1., repetition_penalty=1.,
                                 num_return_sequences=params["group"], max_new_tokens=params["new_tokens"],
                                 pad_token_id=eos, eos_token_id=eos)
    answers = []
    for output in outputs[:, len(prefix):].tolist():
        answers.append(output[:output.index(eos)+1] if eos in output else output)
    rewards = torch.tensor([verify(tokenizer.decode(a, skip_special_tokens=True), row, params)
                            for a in answers], dtype=torch.float32, device=model.device)
    advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)

    def logprobs(answer):
        tokens = torch.tensor([prefix + answer], device=model.device)
        logits = model(input_ids=tokens, use_cache=False).logits[0, len(prefix)-1:-1].float()
        return -F.cross_entropy(logits, tokens[0, len(prefix):], reduction="none")

    losses = []
    for answer, advantage in zip(answers, advantages):
        if stop():
            raise InterruptedError("Training stopped")
        with torch.no_grad(), lora_disabled(model):
            reference = logprobs(answer)
        policy = logprobs(answer)
        diff = reference - policy
        penalty = torch.expm1(diff) - diff
        ratio = (policy - policy.detach()).exp()
        losses.append((params["beta"] * penalty - ratio * advantage).mean())
    return torch.stack(losses).mean()
