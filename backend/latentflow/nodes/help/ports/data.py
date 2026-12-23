"""What flows through each port of the dataset, saving and judging nodes."""

from __future__ import annotations

from latentflow.nodes.help.ports.common import CAPTIONS_IN, CAPTIONS_OUT, DEVICE_IN, GUIDE_THROUGH_IN, GUIDE_THROUGH_OUT

ONE_CAPTION = "The caption typed on this node or read from the .txt file beside the media. Connect to LLM / VLM / Text Encoder."

PORTS: dict[str, dict[str, dict[str, str]]] = {
    "dataset_loader": {
        "outputs": {
            "media": "The pictures or clips to learn from, each with its caption and paired references. Connect to VAE Encoder, or first to nodes that clean or edit the dataset.",
            "text": "The caption of every item. Connect to LLM / VLM / Text Encoder, so the model learns which words describe each picture.",
            "guide": "The reference or control pictures paired with each target by file name; empty when no guide folder is set. Connect to the guide input of VAE Encoder or LLM / VLM / Text Encoder.",
        },
    },
    "dataset_augment": {
        "inputs": {
            "media": "The pictures or clips to vary, usually from Dataset Loader.",
            "text": CAPTIONS_IN,
        },
        "outputs": {
            "media": "The same items with random crops, flips and colour changes, so the model does not memorise exact pictures. Connect to VAE Encoder.",
            "text": CAPTIONS_OUT,
        },
    },
    "dataset_filter": {
        "inputs": {
            "media": "The pictures or clips to check. Files that are too small or repeated are removed.",
            "text": CAPTIONS_IN,
            "reward": "The score VLM / LLM Critic gave each file; those below the minimum score are dropped. Without it, only size and repetition are checked.",
        },
        "outputs": {
            "media": "Only the files that passed the checks. Connect to VAE Encoder, or to Save to Disk to keep the clean dataset.",
            "text": CAPTIONS_OUT,
        },
    },
    "bucket_planner": {
        "inputs": {
            "media": "The pictures or clips to sort by size and length, usually from Dataset Loader.",
            "text": CAPTIONS_IN,
            "guide": GUIDE_THROUGH_IN,
        },
        "outputs": {
            "media": "The same items, each assigned a training size (and a frame count for video) close to its own shape. Connect to VAE Encoder.",
            "text": CAPTIONS_OUT,
            "guide": GUIDE_THROUGH_OUT,
        },
    },
    "video_frame_extractor": {
        "inputs": {
            "media": "The video clips to take still pictures from, usually from Dataset Loader or Load Video.",
            "text": CAPTIONS_IN,
        },
        "outputs": {
            "media": "The still pictures taken from the clips, ready to train an image model. Connect to VAE Encoder, or to VLM / LLM Critic to caption them.",
            "text": "The caption of each extracted picture, copied from the clip it came from. Connect to LLM / VLM / Text Encoder.",
        },
    },
    "save_to_disk": {
        "inputs": {
            "media": "The pictures or clips to write to the output folder, with every edit made before this node applied.",
            "text": "Captions to save with the files, matched by order. Without it, the captions that travel with the media are saved.",
            "data": "Another list of dataset items to save. It is used only when the media and text inputs are empty.",
        },
        "outputs": {
            "passthrough": "The items that came in, so the workflow can go on after saving. It can stay empty.",
        },
    },
    "latent_cache": {
        "inputs": {
            "latent": "The encoded pictures or clips to store on disk, from VAE Encoder.",
            "conditioning": "The encoded captions to store beside the latents, from LLM / VLM / Text Encoder.",
        },
        "outputs": {
            "latent": "The same latents, now saved so the next run skips encoding. Connect to Generative Backbone and to the loss as its target.",
            "conditioning": "The same encoded captions, now saved for the next run. Connect to Generative Backbone.",
        },
    },
    "load_image": {
        "outputs": {
            "media": "The picture with its caption, as a dataset of one item. Connect wherever a node expects media.",
            "guide": "The same picture as a reference. Use it when the model should follow this picture instead of learning to draw it.",
            "text": ONE_CAPTION,
        },
    },
    "load_video": {
        "outputs": {
            "media": "The clip with its caption, as a dataset of one item. Connect to Video Frame Extractor, VAE Encoder or a video node.",
            "guide": "The same clip as a reference, for models that follow a guide video.",
            "text": ONE_CAPTION,
        },
    },
    "load_text": {
        "outputs": {
            "text": "The text typed or loaded here, as a prompt. Connect to LLM / VLM / Text Encoder.",
        },
    },
    "openworld_grounding_dataset": {
        "inputs": {
            "vlm": "A LLM / VLM / Text Encoder node with the model that translates the phrases when the dataset is built here. Not used for a ready-made dataset.",
        },
        "outputs": {
            "media": "Pictures with phrases and the mask of what each phrase refers to. Connect only to the media input of Plato's Key Calibrator.",
        },
    },
    "vlm_critic": {
        "inputs": {
            "media": "The pictures or clips the vision model looks at, from Dataset Loader. Not needed in the reinforcement learning judge role.",
            "text": "Used as the list of files only when the media input is empty; otherwise the captions already travel with the media.",
            "prediction": "Shows which model the judge scores. The trainer generates the samples and sends them to the judge by itself, so nothing is read from this cable.",
            "device": DEVICE_IN,
        },
        "outputs": {
            "media": "The same files with their new caption or score. Files the vision model could not judge are left out. Connect to Dataset Filter or Save to Disk.",
            "text": "The captions written by the vision model, or the original ones when it only gives scores. Connect to LLM / VLM / Text Encoder or Save to Disk.",
            "reward": "One quality score per file. Connect to Dataset Filter to drop weak files, or to RL Objective when this node is the judge of a training.",
        },
    },
    "rl_objective": {
        "inputs": {
            "prediction": "The prediction of the model being trained, from Generative Backbone. The samples to judge are generated by the trainer, not read from this cable.",
            "reward": "The judge: a VLM / LLM Critic node in its reward judge role. Its scores decide which kind of sample the model learns to make more often.",
        },
        "outputs": {
            "loss": "The training signal made from the scores. Connect to the RL input of Trainer Engine.",
        },
    },
}
