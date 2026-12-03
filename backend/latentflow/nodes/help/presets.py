"""Encoder and VAE preset choices, described from the preset tables themselves."""

from latentflow.core.arch_specs import TEXT_ENCODER_SPECS, VAE_SPECS
from latentflow.training.backends import FAMILIES


def _status(family: str) -> str:
    return "" if family in FAMILIES else " No LatentFlow model of this family trains yet."


def _text(name: str, spec: dict) -> str:
    vision = " Reads reference pictures too." if spec.get("supports_vision_refs") else ""
    return (f"For {', '.join(spec.get('compatible_with') or [spec['family']])}: {spec.get('layers', '')}, "
            f"{spec.get('hidden_dim')} wide, up to {spec.get('max_tokens')} tokens.{vision}{_status(spec['family'])}")


def _vae(name: str, spec: dict) -> str:
    return (f"For {', '.join(spec.get('compatible_with') or [spec['family']])}: {spec.get('latent_channels')} latent channels, "
            f"{spec.get('spatial_compression')} smaller in space, {spec.get('temporal_compression')} in time.{_status(spec['family'])}")


_VAE = {name: _vae(name, spec) for name, spec in VAE_SPECS.items()}
HELP = {
    "text_encoder": {
        "params": {"encoder_arch": "Which text encoder this is. A training always uses its model's own encoder; "
                                   "a preset of another family is reported as a mismatch."},
        "options": {"encoder_arch": {name: _text(name, spec) for name, spec in TEXT_ENCODER_SPECS.items()},
                    "quantization": {"bf16": "Original precision.", "fp8": "Half the memory, tiny quality cost.",
                                     "nf4": "A quarter of the memory, small quality cost.", "fp16": "Half precision."}},
    },
    "vae_encoder": {"params": {"vae_type": "Which VAE turns pictures into latents; must be the model's own."},
                    "options": {"vae_type": _VAE}},
    "vae_decoder": {"params": {"vae_type": "Which VAE turns latents back into pictures; must be the model's own."},
                    "options": {"vae_type": _VAE}},
}
