"""MOSS-Image in plain PyTorch: Qwen3.5 hybrid text encoder, single stream transformer, sampler.

Architecture follows the released model and the Apache-2.0 implementation in modelscope/DiffSynth-Studio
(the text encoder math follows the published Qwen3.5 model); tensor names match the ``safetensors``.
The autoencoder is the FLUX.2 one with a narrower decoder.
"""
