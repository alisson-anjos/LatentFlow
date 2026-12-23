"""What flows through each port of the encoders, models, adapters and model files."""

from __future__ import annotations

from latentflow.nodes.help.ports.common import DEVICE_IN, SAMPLER_MODEL, SAMPLER_VAE

BASE_FILE = "The original model, before it was tuned, as one .safetensors file from Model File."

PORTS: dict[str, dict[str, dict[str, str]]] = {
    "text_encoder": {
        "inputs": {
            "text": "The captions or prompts to encode, from Dataset Loader or Load Text / Prompt.",
            "guide": "Reference pictures, for models whose text encoder also looks at images. A training takes them from the pairs made by Dataset Loader.",
        },
        "outputs": {
            "conditioning": "The text as numbers the image or video model understands. Connect to Latent & Embed Cache or Generative Backbone, or to Plato's Key Calibrator as donor or target.",
        },
    },
    "vae_encoder": {
        "inputs": {
            "media": "The pictures or clips the model should learn to make, from Dataset Loader or the last dataset node. This cable decides what is trained on.",
            "guide": "Reference or control pictures, matched to the targets by file name. Without it, only references already paired with the targets are encoded.",
        },
        "outputs": {
            "latent": "The targets in the compressed form the model works on, with their references encoded too. Connect to Latent & Embed Cache, Generative Backbone and the loss.",
        },
    },
    "vae_decoder": {
        "inputs": {
            "prediction": "The model's prediction, to see it as a picture while training. Used only when the latent input is empty.",
            "latent": "The latents to turn back into pictures, from VAE Encoder or Sample From Scratch Model. Connect this or the prediction.",
        },
        "outputs": {
            "media": "The latents as normal pictures. Connect to Data Preview / Probe to look at them, or to Image Similarity & Quality to compare them with the originals.",
        },
    },
    "platos_key": {
        "inputs": {
            "donor_encoder": "The encoder you want to use in place of the original one. Its features are translated. Connect a LLM / VLM / Text Encoder node set to that model.",
            "target_encoder": "The encoder the image model was made for; the donor learns to speak like it. Leave it empty only for key types that use prepared targets or the donor itself.",
            "text": "The prompts both encoders read, so their features can be compared. Varied prompts give a more reliable key. Connect the captions of Dataset Loader.",
            "media": "Pictures for key types that also align vision or grounding, for example from Open-World Grounding Dataset. Text-only keys do not need it.",
            "lora": "Size and settings of the small adapter trained on top of the key, from LoRA / Adapter. Used only by the adapter key types; defaults apply without it.",
            "device": DEVICE_IN,
        },
        "outputs": {
            "conditioning": "The donor's features translated to look like the target's. The key itself is saved as a .safetensors file for use in other tools.",
            "metrics": "How closely the translated features match the target. Connect to Metrics & Tracking to follow it, or to Checkpoint Sync / Upload to upload the key.",
        },
    },
    "lora_adapter": {
        "outputs": {
            "lora": "The settings of the adapter to train. Connect to Generative Backbone: only this small part learns, and it is what gets saved.",
        },
    },
    "dit_model": {
        "inputs": {
            "latent": "The training pictures or clips as latents; training adds noise to them and the model learns to remove it. Not needed when this node only feeds Validation Sampler or Checkpoint Grid.",
            "guide_latent": "Encoded reference or control pictures. VAE Encoder already sends them together with its latent output, so this usually stays empty.",
            "text": "Raw captions, for models that read text by themselves. Leave it empty when encoded text is connected.",
            "conditioning": "The encoded captions, from LLM / VLM / Text Encoder or Latent & Embed Cache. They tell the model what each picture shows.",
            "lora": "The adapter to train, from LoRA / Adapter. Without it, a LoRA with default settings is trained.",
            "device": DEVICE_IN,
            "patch_plan": "MiniMax-H3 Video only. Makes the model work on fewer, larger tokens, which is faster. Without it, the native token size is used.",
            "merged_middle": "MiniMax-H3 Video only. Makes the middle blocks work on merged tokens to save time. Without it, every block keeps native tokens.",
        },
        "outputs": {
            "prediction": "What the model predicts for each noisy sample. Connect to Custom Loss, which measures how far it is from the target.",
            "model": "The model itself. Connect to Optimizer to train it, and to Validation Sampler to see pictures it makes.",
        },
    },
    "tensor_adapter": {
        "inputs": {
            "latent": "Latents whose channel count does not match the model. Connect only the kind of data you need to adapt.",
            "conditioning": "Encoded text whose width does not match the model, or the states of a vision language model to turn into prompt tokens.",
            "signal": "Any other tensor. It leaves this node unchanged.",
        },
        "outputs": {
            "latent": "The latents with the channel count set on this node. Connect to Generative Backbone or VAE Decoder. Empty without an input latent.",
            "conditioning": "The encoded text in the width set on this node, or prompt tokens. Connect to Generative Backbone, or to Segmentation Model as its prompt.",
            "signal": "The tensor from the Any Tensor input, unchanged.",
        },
    },
    "segmentation_model": {
        "inputs": {
            "media": "The pictures in which to find objects, from Dataset Loader set to referring annotations.",
            "prompt": "What to look for, as tokens instead of words. Connect Tensor Adapter / Projection: it is the part that learns, while the segmenter stays frozen.",
        },
        "outputs": {
            "prediction": "The masks found, each with a confidence score. Connect to Segmentation Loss.",
            "model": "The segmenter together with the adapter that feeds it. Connect to Optimizer, which updates only the adapter.",
        },
    },
    "patch_plan": {
        "outputs": {
            "patch_plan": "The token sizes chosen here. Connect to Generative Backbone with a MiniMax-H3 Video architecture.",
        },
    },
    "merged_middle": {
        "inputs": {
            "spatial_key": "The part that learns to restore detail, from Spatial Plato's Key. Without it, the detail lost by merging tokens is not recovered.",
        },
        "outputs": {
            "merged_middle": "Which blocks work on merged tokens, with the key if one is connected. Connect to Generative Backbone with a MiniMax-H3 Video architecture.",
        },
    },
    "spatial_key": {
        "outputs": {
            "spatial_key": "The settings of the key that learns the detail lost in merged tokens. Connect to Merged Middle.",
        },
    },
    "trainer_engine": {
        "inputs": {
            "loss": "What training tries to lower. Connect Custom Loss, or Loss Mixer / Combiner or Masked Loss when you use one.",
            "rl_loss": "Extra learning from a judge's scores, from RL Objective. Without it, the model learns only from the dataset.",
            "optimizer": "How the weights are changed at each step, from Optimizer.",
            "noise_schedule": "Which noise levels to practise more, from Noise & Timestep Scheduler. Without it, middle noise levels are drawn most often.",
            "device": DEVICE_IN,
        },
        "outputs": {
            "metrics": "The live numbers of the run: loss, learning rate, speed. Connect to Metrics & Tracking, or to alert, upload and guard nodes.",
        },
    },
    "sample_generator": {
        "inputs": {
            "model": SAMPLER_MODEL,
            "vae_weights": SAMPLER_VAE,
            "conditioning": "The sampler encodes the prompts written on this node by itself, so nothing is read from this cable.",
            "guide": "Reference pictures for prompts that do not list their own. During training, the references of the first dataset item are used.",
            "device": DEVICE_IN,
        },
        "outputs": {
            "media": "The generated pictures or clips, each with its prompt. Connect to Data Preview / Probe, Image Similarity & Quality or Save to Disk.",
        },
    },
    "model_file": {
        "outputs": {
            "file": "The chosen model file or folder. Connect to a node that converts, extracts, merges or resizes, or to the VAE input of Validation Sampler.",
        },
    },
    "model_quantize": {
        "inputs": {
            "file": "The model to make smaller or to convert to another number format, from Model File.",
        },
        "outputs": {
            "result": "The conversion, ready to run. Nothing is written until you connect Save Model.",
        },
    },
    "lora_extract": {
        "inputs": {
            "base": BASE_FILE,
            "tuned": "The same model after tuning. What differs from the base becomes the LoRA. Connect a second Model File.",
        },
        "outputs": {
            "result": "The LoRA to be extracted. Connect to Save Model, which does the work and writes the file.",
        },
    },
    "lora_merge": {
        "inputs": {
            "base": "The model that will receive the LoRA, as one .safetensors file from Model File. Use the model the LoRA was trained on.",
            "lora": "The LoRA file to write into the model, from a second Model File.",
        },
        "outputs": {
            "result": "The model with the LoRA built in. Connect to Save Model, which does the merge and writes the file.",
        },
    },
    "lora_resize": {
        "inputs": {
            "lora": "The LoRA file to make smaller, from Model File.",
        },
        "outputs": {
            "result": "The smaller LoRA. Connect to Save Model, which does the work and writes the file.",
        },
    },
    "model_save": {
        "inputs": {
            "model": "The work to carry out: connect Quantize / Convert Model, Extract LoRA, Merge LoRA into Model or Resize LoRA. A plain Model File is not accepted.",
        },
    },
}
