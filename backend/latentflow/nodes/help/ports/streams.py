"""What flows through each port of the caption, dataset and video stream nodes."""

from __future__ import annotations

from latentflow.nodes.help.ports.common import CAPTIONS_OUT

ITEMS_IN = "The pictures or clips to work on, with their captions, from Dataset Loader or another dataset node."
CAPTIONED_IN = "The pictures or clips whose captions are used here. The captions travel with them, so no separate text cable is needed."
CLIPS_IN = "The video clips to work on, from Dataset Loader or Load Video. Still pictures are not accepted."

PORTS: dict[str, dict[str, dict[str, str]]] = {
    "caption_affix": {
        "inputs": {
            "media": CAPTIONED_IN,
        },
        "outputs": {
            "media": "The same items, with the trigger word, prefix or suffix in their captions.",
            "text": CAPTIONS_OUT,
        },
    },
    "caption_replace": {
        "inputs": {
            "media": CAPTIONED_IN,
        },
        "outputs": {
            "media": "The same items, with the words replaced in their captions.",
            "text": CAPTIONS_OUT,
        },
    },
    "caption_template": {
        "inputs": {
            "media": CAPTIONED_IN,
        },
        "outputs": {
            "media": "The same items, with captions rebuilt from the pattern.",
            "text": CAPTIONS_OUT,
        },
    },
    "caption_clean": {
        "inputs": {
            "media": CAPTIONED_IN,
        },
        "outputs": {
            "media": "The same items, with tidy and shorter captions.",
            "text": CAPTIONS_OUT,
        },
    },
    "caption_shuffle": {
        "inputs": {
            "media": CAPTIONED_IN,
        },
        "outputs": {
            "media": "The same items, with their tags in a new order and some left out.",
            "text": CAPTIONS_OUT,
        },
    },
    "caption_filter": {
        "inputs": {
            "media": CAPTIONED_IN,
        },
        "outputs": {
            "media": "Only the items whose caption passed the rule.",
            "text": CAPTIONS_OUT,
        },
    },
    "caption_combine": {
        "inputs": {
            "media": CAPTIONED_IN,
            "other": "A second set of captions for the same files, for example written by VLM / LLM Critic. They are added after the original ones.",
        },
        "outputs": {
            "media": "The items of the media input, each with both captions joined.",
            "text": CAPTIONS_OUT,
        },
    },
    "dataset_merge": {
        "inputs": {
            "media": "The first dataset. Its items come first.",
            "b": "The second dataset, added after the first.",
            "c": "One more dataset to add at the end.",
            "d": "One more dataset to add at the end.",
        },
        "outputs": {
            "media": "The items of all connected datasets as one. Connect to VAE Encoder or another dataset node.",
            "text": CAPTIONS_OUT,
        },
    },
    "dataset_repeat": {
        "inputs": {
            "media": ITEMS_IN,
        },
        "outputs": {
            "media": "The items repeated several times. Connect to Merge Datasets so a small dataset weighs more beside a large one.",
            "text": CAPTIONS_OUT,
        },
    },
    "dataset_sample": {
        "inputs": {
            "media": ITEMS_IN,
        },
        "outputs": {
            "media": "The chosen items, or all of them in a new order.",
            "text": CAPTIONS_OUT,
        },
    },
    "dataset_split": {
        "inputs": {
            "media": "The whole dataset to divide, from Dataset Loader.",
        },
        "outputs": {
            "media": "The items to train on. Connect to VAE Encoder.",
            "text": "The captions of the training items only. Connect to LLM / VLM / Text Encoder.",
            "validation": "Items the model never trains on, to check that it is really learning. Connect to Validation Evaluator.",
        },
    },
    "dataset_sort": {
        "inputs": {
            "media": ITEMS_IN,
        },
        "outputs": {
            "media": "The same items in the chosen order.",
            "text": CAPTIONS_OUT,
        },
    },
    "dataset_pair": {
        "inputs": {
            "media": "The results the model should learn to produce, from Dataset Loader.",
            "guide": "What the model is given to work from, such as an edge map or the picture before the edit. Each one is matched to a target.",
        },
        "outputs": {
            "media": "The targets, each now carrying its guide. Connect to VAE Encoder; this is the output that makes the training use the pairs.",
            "text": CAPTIONS_OUT,
            "guide": "The same pairs, for a guide input. Connect to Data Preview / Probe to check that targets and guides match.",
        },
    },
    "dataset_stats": {
        "inputs": {
            "media": ITEMS_IN,
        },
        "outputs": {
            "media": "The same items, unchanged. The report appears on the node itself.",
            "text": CAPTIONS_OUT,
        },
    },
    "create_image": {
        "outputs": {
            "media": "The new pictures, all with the caption typed here. Use them as a dataset, or join them to one with Merge Datasets.",
            "text": CAPTIONS_OUT,
        },
    },
    "sheet_split": {
        "inputs": {
            "media": "The pictures that hold several images in a grid.",
        },
        "outputs": {
            "media": "One picture per tile, each with the caption of its sheet.",
            "text": CAPTIONS_OUT,
        },
    },
    "sheet_merge": {
        "inputs": {
            "media": "The pictures to pack together, in the order they arrive.",
        },
        "outputs": {
            "media": "One sheet for each group of pictures, with the caption of the first one.",
            "text": CAPTIONS_OUT,
        },
    },
    "images_combine": {
        "inputs": {
            "media": "The first set of pictures. It sets the size and gives the captions.",
            "b": "The second set. The first picture here goes with the first of Stream A, and so on; extra ones are ignored.",
        },
        "outputs": {
            "media": "One combined picture per pair, with the caption from Stream A.",
            "text": CAPTIONS_OUT,
        },
    },
    "video_trim": {
        "inputs": {
            "media": "The video clips to shorten. Still pictures pass through unchanged.",
        },
        "outputs": {
            "media": "The chosen part of each clip at the new frame rate. Clips that are too short are left out.",
            "text": CAPTIONS_OUT,
        },
    },
    "video_drawing": {
        "inputs": {
            "media": CLIPS_IN,
        },
        "outputs": {
            "media": "The real clips, each with its drawing as the guide. Connect to VAE Encoder; the guides travel with the clips.",
            "text": CAPTIONS_OUT,
        },
    },
    "video_melt_detail": {
        "inputs": {
            "media": CLIPS_IN,
        },
        "outputs": {
            "media": "The sharp clips, each with its melted copy as the guide. Connect to VAE Encoder; the guides travel with the clips.",
            "text": CAPTIONS_OUT,
        },
    },
    "video_scene_split": {
        "inputs": {
            "media": CLIPS_IN,
        },
        "outputs": {
            "media": "One clip per scene, each with the caption of the original video.",
            "text": CAPTIONS_OUT,
        },
    },
    "video_motion_filter": {
        "inputs": {
            "media": CLIPS_IN,
        },
        "outputs": {
            "media": "Only the clips with enough motion and sharpness, without repeats.",
            "text": CAPTIONS_OUT,
        },
    },
    "video_temporal_augment": {
        "inputs": {
            "media": CLIPS_IN,
        },
        "outputs": {
            "media": "Shorter clips taken at random moments, with their sound in step.",
            "text": CAPTIONS_OUT,
        },
    },
    "video_audio_ops": {
        "inputs": {
            "media": CLIPS_IN,
        },
        "outputs": {
            "media": "The same clips with the new sound. Silent ones are marked so the model does not learn silence.",
            "text": CAPTIONS_OUT,
        },
    },
    "video_ref_builder": {
        "inputs": {
            "media": CLIPS_IN,
        },
        "outputs": {
            "media": "The same clips, each now carrying references taken from its own video. Connect to VAE Encoder for a model that uses references.",
            "text": CAPTIONS_OUT,
        },
    },
    "video_subject_track_crop": {
        "inputs": {
            "media": CLIPS_IN,
        },
        "outputs": {
            "media": "The clips cropped so that the face stays in the frame.",
            "text": CAPTIONS_OUT,
        },
    },
    "neural_control": {
        "inputs": {
            "media": "The pictures or clips to analyse, from Dataset Loader. Optical flow needs video.",
        },
        "outputs": {
            "media": "The depth, pose or motion maps, one per file. Pass them through Pair Builder to train with them as a control.",
            "text": CAPTIONS_OUT,
        },
    },
}
