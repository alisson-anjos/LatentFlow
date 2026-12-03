"""Optional language-model inference. Never used to construct a training backend."""

from __future__ import annotations

import gc


class TransformersModel:
    def __init__(self, source: str) -> None:
        import torch
        try:
            from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install LatentFlow's optional inference extra to use the transformers backend.") from exc

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        config = AutoConfig.from_pretrained(source, trust_remote_code=False)
        self.vision = getattr(config, "vision_config", None) is not None
        factory = AutoModelForImageTextToText if self.vision else AutoModelForCausalLM
        self.processor = (AutoProcessor if self.vision else AutoTokenizer).from_pretrained(source, trust_remote_code=False)
        self.model = factory.from_pretrained(
            source, trust_remote_code=False,
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
        ).to(self.device).eval()

    def generate(self, pictures, text: str, system: str = "", *, max_new_tokens: int = 320, max_pixels=None,
                 thinking: bool = False) -> str:
        import torch
        import math

        if pictures and not self.vision:
            raise RuntimeError("The selected language model does not accept images; choose a vision language model.")
        limit = max_pixels or 1280 * 32 * 32
        pictures = [picture.resize((max(1, int(picture.width * math.sqrt(limit / (picture.width * picture.height)))),
                                    max(1, int(picture.height * math.sqrt(limit / (picture.width * picture.height))))))
                    if picture.width * picture.height > limit else picture for picture in pictures]
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        content = ([{"type": "image", "image": picture} for picture in pictures] + [{"type": "text", "text": text}]
                   if self.vision else text)
        messages.append({"role": "user", "content": content})
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=thinking,
        ).to(self.device)
        # stop at the end of the model's own turn: chat models otherwise go on writing the next turns themselves
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        stops = [i for i in {getattr(tokenizer, "eos_token_id", None),
                             *(tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>")
                               if t in getattr(tokenizer, "get_vocab", lambda: {})())} if isinstance(i, int) and i >= 0]
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                         **({"eos_token_id": stops} if stops else {}))
        return self.processor.batch_decode(output[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0].strip()

    def close(self) -> None:
        import torch

        self.model = self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
