"""What flows through each port of the Model Architect and world model nodes."""

from __future__ import annotations

PORTS: dict[str, dict[str, dict[str, str]]] = {
    "arch_clone": {
        "outputs": {
            "arch": "A copy of a known design, without its weights. Connect to Architecture Block Stack to change it, or straight to Compile & Inspect Model.",
        },
    },
    "arch_input_stem": {
        "outputs": {
            "arch": "The start of the network: how it reads its input. Connect to Architecture Block Stack to add layers.",
        },
    },
    "arch_block_stack": {
        "inputs": {
            "arch": "The design so far, from Architecture Input Stem, Clone Existing Architecture or another Architecture Block Stack.",
        },
        "outputs": {
            "arch": "The design with these layers added. Connect to another Architecture Block Stack, or to Architecture Output Head to finish it.",
        },
    },
    "arch_output_head": {
        "inputs": {
            "arch": "The design with all its layers, from the last Architecture Block Stack.",
        },
        "outputs": {
            "arch": "The complete design, including what the network predicts and how it is trained. Connect to Compile & Inspect Model.",
        },
    },
    "arch_compile": {
        "inputs": {
            "arch": "The design to build into a real model, from Architecture Output Head or Clone Existing Architecture. It needs at least one block stack.",
        },
        "outputs": {
            "model": "The real network, with weights that are new or loaded from a file. Connect to Train Model From Scratch, Sample From Scratch Model or Export Standalone Model.",
            "arch": "The same design, in case you want to build a variation of it. It can stay empty.",
        },
    },
    "arch_train_scratch": {
        "inputs": {
            "model": "The network to train, from Compile & Inspect Model.",
            "dataset": "Text windows from Tokenized Dataset Cache, or episodes from Episode Dataset, which a world model requires. With no data at all, other models train on made-up test batches.",
            "latent": "Pictures or clips already encoded by VAE Encoder. When connected, they are what the model trains on.",
            "conditioning": "The encoded captions of those latents, from LLM / VLM / Text Encoder, so the model learns to follow text.",
            "guide": "Encoded reference pictures, for designs with guide channels. Not needed when VAE Encoder already paired them with the latents.",
        },
        "outputs": {
            "model": "The trained network. Connect to Sample From Scratch Model to see what it makes, to Export Standalone Model to share it, or to a world model node.",
            "file": "The saved weights file of the trained network. It can stay empty: the file is written anyway.",
        },
    },
    "arch_sample": {
        "inputs": {
            "model": "The network that generates the sample, from Train Model From Scratch, or from Compile & Inspect Model to test an untrained one.",
            "conditioning": "Meant for encoded text, but sampling does not read it yet, so connecting it changes nothing.",
            "guide": "An encoded reference picture from VAE Encoder for the sample to follow. Without it, the network generates freely.",
        },
        "outputs": {
            "latent": "The generated sample in compressed form. Connect to VAE Decoder to turn it into a picture.",
            "prediction": "The same sample, for nodes that take a prediction instead of a latent.",
        },
    },
    "arch_export": {
        "inputs": {
            "model": "The network to save as a folder that works outside LatentFlow, from Train Model From Scratch or Compile & Inspect Model.",
        },
        "outputs": {
            "file": "The exported weights file. It can stay empty: the folder is written anyway.",
        },
    },
    "episode_dataset": {
        "outputs": {
            "dataset": "The recorded episodes, already split into training and validation. Connect to Train Model From Scratch or World Model Probe.",
        },
    },
    "world_model_probe": {
        "inputs": {
            "model": "The world model to examine, usually trained by Train Model From Scratch. Its weights are not changed.",
            "dataset": "The episodes used for the measurement, from Episode Dataset. They must include the quantities you want to probe.",
        },
        "outputs": {
            "metrics": "What the model perceives, remembers and expects, as scores. Connect to Data Preview / Probe or Metrics & Tracking.",
        },
    },
    "environment": {
        "outputs": {
            "environment": "The simulator, game or robot, ready to run. Connect to Run in Environment or Train Policy in Environment.",
        },
    },
    "environment_rollout": {
        "inputs": {
            "environment": "Where the model acts, from Environment.",
            "model": "The world model that acts, from Train Model From Scratch or Train Policy in Environment. It can stay empty only when the environment's expert drives.",
        },
        "outputs": {
            "metrics": "How well the run went: reward and the environment's own scores. Connect to Metrics & Tracking or Data Preview / Probe.",
        },
    },
    "train_policy_in_environment": {
        "inputs": {
            "model": "The world model whose way of acting will improve, from Train Model From Scratch or Compile & Inspect Model. What it learned about perception stays frozen.",
            "environment": "Where the model practises and earns its reward, from Environment.",
        },
        "outputs": {
            "model": "The world model with its improved policy. Connect to Run in Environment to test it.",
            "metrics": "The scores before and after training. Connect to Metrics & Tracking or Data Preview / Probe.",
        },
    },
}
