"""Optional frozen text feature extraction for Plato's Key calibration."""

from __future__ import annotations

import torch


class TransformersFeatures:
    def __init__(self, source: str, precision: str, device: torch.device) -> None:
        from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText, AutoTokenizer

        if precision not in ("bf16", "fp16", "fp32", "none", ""):
            raise RuntimeError("Transformers calibration supports bf16, fp16 or fp32; select native for native int8.")
        self.device = device
        config = AutoConfig.from_pretrained(source, trust_remote_code=False)
        factory = AutoModelForImageTextToText if getattr(config, "vision_config", None) is not None else AutoModel
        self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, use_fast=True)
        if not self.tokenizer.is_fast:
            raise RuntimeError("Plato's Key requires a fast tokenizer with character offsets.")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32) if device.type == "cuda" else torch.float32
        self.model = factory.from_pretrained(source, trust_remote_code=False, dtype=dtype).to(device).eval().requires_grad_(False)

    def tokenize(self, text: str, max_length: int):
        encoded = self.tokenizer(text, truncation=True, max_length=max_length, return_offsets_mapping=True)
        if not encoded["input_ids"]:
            raise RuntimeError("The tokenizer produced no tokens for a calibration prompt.")
        return encoded["input_ids"], encoded["offset_mapping"]

    @torch.inference_mode()
    def batch_states(self, batch, indices):
        # Separate forwards avoid relying on a model's padding convention, mask shape or pad token.
        kept = [[] for _ in indices]
        for ids in batch:
            tokens = torch.tensor([ids], device=self.device)
            output = self.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                output_hidden_states=True, return_dict=True, use_cache=False)
            states = getattr(output, "hidden_states", None)
            if not states:
                raise RuntimeError("This model does not expose text hidden states for calibration.")
            for dest, index in zip(kept, indices):
                if not -len(states) <= index < len(states):
                    raise RuntimeError(f"Layer {index} is outside this model's {len(states)} hidden states.")
                dest.append(states[index][0].detach().cpu())
        return kept
