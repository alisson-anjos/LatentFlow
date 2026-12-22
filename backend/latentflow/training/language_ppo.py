"""Pairwise reward learning and clipped, episodic PPO for causal text adapters."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from latentflow.models.common.lora import lora_disabled
from latentflow.training.language import messages


@dataclass
class RewardHead:
    backbone: str
    weight: torch.Tensor


@torch.no_grad()
def features(model, ids):
    # Use the same frozen representation during reward fitting and policy optimization.
    with lora_disabled(model):
        output = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        return F.normalize(output.hidden_states[-1][0, -1].float(), dim=0)


class PairwiseReward(nn.Module):
    """Only the tiny scoring head participates in optimization."""

    def __init__(self, model):
        super().__init__()
        if model.settings["vision"]:
            raise ValueError("Reward training requires ranked text pairs")
        self.base = model.load().requires_grad_(False)
        self.head = nn.Linear(self.base.config.hidden_size, 1, bias=False, device=self.base.device)
        nn.init.zeros_(self.head.weight)

    def forward(self, pair):
        chosen, rejected = pair
        if chosen.ids == rejected.ids:
            raise ValueError("Preference responses are identical after tokenization")
        difference = (features(self.base, torch.tensor([chosen.ids], device=self.base.device))
                      - features(self.base, torch.tensor([rejected.ids], device=self.base.device)))
        return F.softplus(-self.head(difference)).mean()


class PolicyUpdate:
    """Hold sampled actions and old log probabilities fixed between rollout updates."""

    def __init__(self, model, params):
        self.model = model
        self.params = params
        self.critic = nn.Linear(model.config.hidden_size, 1, device=model.device)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)
        self.reward = params["reward"].weight.to(model.device)

    def evaluate(self):
        out = self.model(input_ids=self.ids, output_hidden_states=True, use_cache=False)
        states = out.hidden_states[-1][0, self.start - 1:-1].float()
        logits = out.logits[0, self.start - 1:-1].float()
        logp = -F.cross_entropy(logits, self.ids[0, self.start:], reduction="none")
        return logp, self.critic(states.detach()).squeeze(-1)

    @torch.no_grad()
    def sample(self, row):
        tok = self.params["tokenizer"]
        turns = messages(row)
        if turns and turns[-1]["role"] == "assistant":
            turns = turns[:-1]
        if not turns or row.get("image") or tok.eos_token_id is None:
            raise ValueError("PPO requires text prompts and an EOS token")
        prompt = tok.apply_chat_template(turns, tokenize=True, add_generation_prompt=True, return_dict=False)
        self.start = len(prompt)
        ids = torch.tensor([prompt], device=self.model.device)
        self.ids = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                       top_k=0, top_p=1., temperature=1., repetition_penalty=1.,
                                       max_new_tokens=self.params["new_tokens"], pad_token_id=tok.eos_token_id,
                                       eos_token_id=tok.eos_token_id)
        self.old, baseline = self.evaluate()
        with lora_disabled(self.model):
            reference, _ = self.evaluate()
        # Undiscounted returns: a terminal preference reward plus per-token KL costs.
        terminal = F.linear(features(self.model, self.ids), self.reward).squeeze()
        costs = self.params["beta"] * (self.old - reference)
        self.returns = terminal - costs.flip(0).cumsum(0).flip(0)
        self.advantage = self.returns - baseline

    def loss(self):
        logp, values = self.evaluate()
        ratio = (logp - self.old).exp()
        clip = self.params["clip"]
        clipped = ratio.clamp(1 - clip, 1 + clip)
        policy = -torch.minimum(ratio * self.advantage, clipped * self.advantage).mean()
        return policy + .5 * F.mse_loss(values, self.returns)
