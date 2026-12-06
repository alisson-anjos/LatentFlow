"""Optional language-model inference. Never used to construct a training backend."""

from __future__ import annotations

import gc
from pathlib import Path

#: Named single-file quantized checkpoints that auto-download from Hugging Face Hub:
#: preset_name -> (hf_repo_id, filename_in_repo, base_config_repo_id)
SINGLE_FILE_PRESETS: dict[str, tuple[str, str, str]] = {
    "Qwen4-35B-A3B (W4A8)": (
        "Alissonerdx/TE-PK-Minimax-H3",
        "text_encoders/qwen4_35b_a3b_w4a8_gptq.safetensors",
        "Qwen/Qwen4-35B-A3B",
    ),
}
#: Minimum free VRAM to keep a packed 35B W4A8 checkpoint resident on GPU (~20 GB + 4 GB headroom)
_PACKED_GPU_MIN_FREE = 24 * 1024**3


def resolve_transformers_source(source: str) -> tuple[str, bool]:
    """Resolve a preset name, HF single-file spec, or local ``.safetensors`` into a transformers-loadable folder.

    Returns ``(resolved_source, is_quantized_single_file)``.
    """
    from huggingface_hub import hf_hub_download

    from latentflow.engine.model_tools.quantized_weights import is_quantized, single_file_folder

    cleaned = source.strip()
    if cleaned in SINGLE_FILE_PRESETS:
        repo_id, filename, base_repo = SINGLE_FILE_PRESETS[cleaned]
        local_file = Path(hf_hub_download(repo_id=repo_id, filename=filename))
        return str(single_file_folder(local_file, repo_id=base_repo)), True

    # Also accept direct HF URLs or repo/subpath.safetensors pointing at a single quantized file
    if cleaned.endswith(".safetensors"):
        path = Path(cleaned).expanduser()
        if path.is_file():
            return str(single_file_folder(path)), True
        stripped = cleaned.replace("https://huggingface.co/", "").replace("/blob/main/", "/").replace("/resolve/main/", "/")
        parts = stripped.split("/")
        if len(parts) >= 3:
            repo_id = "/".join(parts[:2])
            filename = "/".join(parts[2:])
            base_repo = "Qwen/Qwen4-35B-A3B" if "qwen4" in filename.lower() else None
            local_file = Path(hf_hub_download(repo_id=repo_id, filename=filename))
            return str(single_file_folder(local_file, repo_id=base_repo)), True

    folder = Path(cleaned).expanduser()
    if folder.is_dir() and is_quantized(folder):
        return str(folder), True
    return cleaned, False


class TransformersModel:
    def __init__(self, source: str, dynamic_vram: str = "auto") -> None:
        import torch
        try:
            from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install LatentFlow's optional inference extra to use the transformers backend.") from exc

        resolved, is_quant = resolve_transformers_source(source)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dynamic_vram = dynamic_vram
        config = AutoConfig.from_pretrained(resolved, trust_remote_code=False)
        self.vision = getattr(config, "vision_config", None) is not None
        factory = AutoModelForImageTextToText if self.vision else AutoModelForCausalLM
        self.processor = (AutoProcessor if self.vision else AutoTokenizer).from_pretrained(resolved, trust_remote_code=False)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if is_quant:
            from latentflow.engine.model_tools.calibration import from_pretrained as load_quantized

            packed_on = torch.device("cpu")
            if self.device.type == "cuda" and dynamic_vram != "full":
                free_bytes, _ = torch.cuda.mem_get_info(self.device)
                if dynamic_vram == "off" or free_bytes >= _PACKED_GPU_MIN_FREE:
                    packed_on = self.device
            self.model = load_quantized(factory, resolved, dtype, packed_on=packed_on).eval()
            if self.device.type == "cuda":
                # Keep packed quantized hooks & huge CPU tables where quantized_weights.hold placed them;
                # move only non-empty resident modules to CUDA
                for mod in self.model.modules():
                    for pname, param in mod._parameters.items():
                        if param is not None and param.numel() > 0 and param.device.type == "cpu":
                            if not (isinstance(mod, torch.nn.Embedding) and param.numel() * param.element_size() > 512 * 1024**2):
                                mod._parameters[pname] = torch.nn.Parameter(param.to(self.device), requires_grad=False)
        else:
            self.model = factory.from_pretrained(
                resolved, trust_remote_code=False,
                torch_dtype=dtype,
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
