"""What each kind of port carries: the text of a port that has none of its own, such as one of a custom module."""

from __future__ import annotations

#: PortType value -> text
PORT_TYPE_HELP: dict[str, str] = {
    "DATASET": "A set of training records, such as text rows or recorded episodes.",
    "MEDIA_BATCH": "Pictures or video clips, each one carrying its caption and any paired references.",
    "TEXT_BATCH": "Captions or prompts, one per item.",
    "GUIDE_BATCH": "Reference or control pictures that the model should follow, such as a pose, a depth map or the picture to edit.",
    "LATENT": "Pictures or clips in the compressed form the model works on, made by a VAE.",
    "CONDITIONING": "Text turned into numbers by an encoder, so that the model can follow the prompt.",
    "MODEL": "A loaded model, with the weights that a training changes.",
    "ARCHITECTURE": "The plan of a neural network: its layers and sizes, still without weights.",
    "LORA": "The settings of a small trainable adapter added to a model.",
    "TOKENIZER": "The vocabulary that cuts text into tokens.",
    "REWARD_MODEL": "A small model that scores answers.",
    "PATCH_PLAN": "How many latent pixels each token of the generated video covers.",
    "MERGED_MIDDLE": "Which blocks of the model work on merged tokens.",
    "SPATIAL_KEY": "The small trainable part that restores detail lost in merged tokens.",
    "PREDICTION": "What the model answered for its input, before it is judged or decoded.",
    "REWARD": "Scores that say how good each sample is.",
    "LOSS": "A measure of how wrong the model is; training tries to lower it.",
    "OPTIMIZER": "The rule and the learning rate used to change the weights.",
    "SCHEDULER": "How the learning rate rises and falls during training.",
    "NOISE_SCHEDULE": "Which noise levels the training practises on, and how often.",
    "DEVICE": "The GPU and the speed settings to compute with.",
    "MODEL_FILE": "A model file on disk, or a conversion waiting to be saved.",
    "METRICS": "Measured numbers, such as the loss, the speed or a score.",
    "ENVIRONMENT": "A simulator, game or robot in which a model acts.",
    "TENSOR": "Any block of numbers: latents, encoded text, predictions, pictures or guides can be connected.",
    "ANY": "Anything: every kind of cable fits here.",
}
