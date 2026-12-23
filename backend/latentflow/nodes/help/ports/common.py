"""Port texts used by nodes of more than one area."""

from __future__ import annotations

CAPTIONS_IN = "The captions already travel with the media, so nothing is lost if this stays empty; connect it only to show the route."
CAPTIONS_OUT = "The captions of the items on the media output, in the same order. Connect to LLM / VLM / Text Encoder."
GUIDE_THROUGH_IN = "Reference pictures, handed on unchanged. References paired by the Dataset Loader already travel with the media."
GUIDE_THROUGH_OUT = "The reference pictures from the guide input, unchanged. Empty when nothing is connected there."
DEVICE_IN = "GPU and speed settings from GPU / Compute Target or Attention & Kernel Accelerator. Without it, the default GPU and attention are used."
SAMPLER_MODEL = "The model that makes the pictures, from Generative Backbone."
SAMPLER_VAE = "The VAE file that turns the result into a picture, from Model File. Required when the model is a local .safetensors file and no training runs."
