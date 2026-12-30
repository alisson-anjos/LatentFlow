"""What flows through each port of the training, loss, control flow, monitoring and sampling nodes."""

from __future__ import annotations

from latentflow.nodes.help.ports.common import SAMPLER_MODEL, SAMPLER_VAE

AUX_PREDICTION = "What the model predicted, from Generative Backbone. The clean picture it implies is compared with the real one."
AUX_TARGET = "The real picture to compare with, as a latent from VAE Encoder or Latent & Embed Cache."
EXTRA_LOSS = "An extra loss, such as Perceptual / DINOv3 Loss or Face / Pose / Hand Loss, added with the weight set on this node."

PORTS: dict[str, dict[str, dict[str, str]]] = {
    "gpu_device": {
        "outputs": {
            "device": "The chosen GPU, checked against the ones this machine has. Connect to Generative Backbone or Trainer Engine, or through Attention & Kernel Accelerator.",
        },
    },
    "kernel_accelerator": {
        "inputs": {
            "device": "The GPU chosen in GPU / Compute Target. Without it, the default GPU is used.",
        },
        "outputs": {
            "device": "The GPU together with the fastest attention that works on it. Connect to Trainer Engine.",
        },
    },
    "merge_signals": {
        "inputs": {
            "a": "The first list. Its items come first in the result.",
            "b": "The second list, added after the first. Use the same kind of data as Input A.",
        },
        "outputs": {
            "items": "Both lists as one, for an input that takes only one cable.",
        },
    },
    "reroute": {
        "inputs": {
            "in": "Any cable. This node only helps to tidy up the canvas and changes nothing.",
        },
        "outputs": {
            "out": "The same signal that came in. It can feed several nodes at once.",
        },
    },
    "custom_loss": {
        "inputs": {
            "prediction": "What the model predicted, from Generative Backbone. It is called pred in the formula.",
            "target_latent": "The right answer to compare with, from VAE Encoder or Latent & Embed Cache. It is called target in the formula.",
        },
        "outputs": {
            "loss": "How wrong the prediction is: the main number training tries to lower. Connect to Trainer Engine, or to Loss Mixer / Combiner to add other losses.",
        },
    },
    "optimizer": {
        "inputs": {
            "model": "The model to train, from Generative Backbone. Only its trainable part, such as the LoRA, is changed.",
            "scheduler": "How the learning rate changes over the run, from LR Scheduler. Without it, a default curve with a short warmup is used.",
        },
        "outputs": {
            "optimizer": "How the weights are updated at each step, including the learning rate. Connect to Trainer Engine.",
        },
    },
    "lr_scheduler": {
        "outputs": {
            "scheduler": "The learning rate curve chosen here. Connect to Optimizer.",
        },
    },
    "noise_scheduler": {
        "outputs": {
            "schedule": "How often each noise level is practised. Connect to Trainer Engine, or to Noise Curriculum Switch to change it during the run.",
        },
    },
    "checkpoint_sync": {
        "inputs": {
            "metrics": "The training to follow, from Trainer Engine. Each checkpoint it saves is uploaded or copied.",
        },
    },
    "segmentation_loss": {
        "inputs": {
            "prediction": "The masks the model found, from Segmentation Model.",
            "target": "The correct masks, from the same Dataset Loader that feeds the model. Training reads them from that dataset.",
        },
        "outputs": {
            "loss": "How far the found masks are from the correct ones. Connect to Trainer Engine.",
        },
    },
    "perceptual_loss": {
        "inputs": {
            "prediction": AUX_PREDICTION,
            "target_latent": AUX_TARGET,
        },
        "outputs": {
            "loss": "How different the two pictures look to a vision model. Connect to Loss Mixer / Combiner beside the main loss, or to Conditional Loss Gate.",
        },
    },
    "facial_pose_loss": {
        "inputs": {
            "prediction": AUX_PREDICTION,
            "target_latent": AUX_TARGET,
        },
        "outputs": {
            "loss": "How different the faces are in shape and expression. Connect to Loss Mixer / Combiner beside the main loss, or to Conditional Loss Gate.",
        },
    },
    "loss_mixer": {
        "inputs": {
            "loss_1": "The main loss, normally Custom Loss. The others are added to it.",
            "loss_2": EXTRA_LOSS,
            "loss_3": EXTRA_LOSS,
            "loss_4": EXTRA_LOSS,
        },
        "outputs": {
            "loss": "All the losses added into one. Connect to Trainer Engine.",
        },
    },
    "masked_loss": {
        "inputs": {
            "loss": "The main loss to limit to the masks, from Custom Loss. The masks come from the Dataset Loader settings, not from a cable.",
        },
        "outputs": {
            "loss": "The loss counted mostly where the mask is white, so the rest is not learned. Connect to Trainer Engine.",
        },
    },
    "metrics_monitor": {
        "inputs": {
            "metrics": "The numbers to record and chart, from Trainer Engine or Plato's Key Calibrator.",
        },
    },
    "data_preview": {
        "inputs": {
            "data": "Whatever you want to look at: pictures, captions, latents or numbers.",
            "comparison": "A second signal to compare with Input A, for example before and after an edit.",
        },
        "outputs": {
            "passthrough": "What came in, so the preview can sit in the middle of a cable. With both inputs connected, the two lists are joined.",
        },
    },
    "image_metrics": {
        "inputs": {
            "reference": "The original pictures, for example from Dataset Loader. They are compared with the other input pair by pair, in order.",
            "generated": "The pictures to judge, for example from VAE Decoder or Validation Sampler.",
        },
        "outputs": {
            "metrics": "The average similarity and sharpness of the pairs. Connect to Metrics & Tracking or Data Preview / Probe.",
            "loss": "The difference as one number (1 minus SSIM; 0 means identical). It is a measurement to look at; training does not learn from it.",
        },
    },
    "trigger_alert": {
        "inputs": {
            "metrics": "The training to watch, from Trainer Engine. The alert fires when the condition set here is met.",
        },
    },
    "checkpoint_grid": {
        "inputs": {
            "model": SAMPLER_MODEL,
            "vae_weights": SAMPLER_VAE,
            "guide": "Reference pictures for prompts that do not list their own. Without it, those prompts use text only.",
        },
        "outputs": {
            "media": "One comparison sheet per prompt and seed: checkpoints in columns, strengths in rows. Connect to Data Preview / Probe or Save to Disk.",
        },
    },
    "dataset_switch": {
        "inputs": {
            "media": "The first dataset, used from the start of the training.",
            "b": "The second dataset. The rule on this node decides when, or how often, it is used instead of A.",
        },
        "outputs": {
            "media": "The items of both datasets, marked so the trainer knows which one to draw from. Connect to VAE Encoder.",
            "text": "The captions of both datasets, in the same order as the media. Connect to LLM / VLM / Text Encoder.",
            "guide": "The same items, carrying the references paired in their datasets. Connect to the guide input of VAE Encoder when you train with references.",
        },
    },
    "noise_schedule_switch": {
        "inputs": {
            "schedule_a": "The noise levels to practise at the start, from a Noise & Timestep Scheduler.",
            "schedule_b": "The noise levels to practise after the switch, from a second Noise & Timestep Scheduler.",
        },
        "outputs": {
            "schedule": "Both schedules with the rule that changes from one to the other. Connect to Trainer Engine.",
        },
    },
    "loss_gate": {
        "inputs": {
            "loss_true": "The loss used while the condition is met: an extra loss such as Perceptual / DINOv3 Loss, or a Custom Loss.",
            "loss_false": "The loss used while the condition is not met. Without it, the gate adds nothing during that time.",
        },
        "outputs": {
            "loss": "The loss that is active at each step. Connect to Loss Mixer / Combiner for an extra loss, or to Trainer Engine when it is the main one.",
        },
    },
    "training_guard": {
        "inputs": {
            "metrics": "The numbers to watch, from Trainer Engine, or from Validation Evaluator to decide by pictures the model never trained on.",
        },
    },
    "validation_evaluator": {
        "inputs": {
            "validation": "Items kept out of the training, from the validation output of Train / Validation Split. None of them may also be in the training set.",
            "metrics": "The training to evaluate, from Trainer Engine.",
        },
        "outputs": {
            "metrics": "The error on the held-out items. Connect to Training Guard, so it stops or keeps the best checkpoint by this number.",
        },
    },
    "prior_preservation": {
        "inputs": {
            "metrics": "The training to protect, from Trainer Engine. Connecting it turns on the extra penalty that keeps the model close to the original.",
        },
    },
    "base_distillation": {
        "inputs": {
            "metrics": "The training that should copy the original model, from Trainer Engine. Connecting it turns the distillation on.",
        },
    },
    "prompt_set": {
        "outputs": {
            "text": "The prompts, in order. Connect to the Text Encoder that feeds Generative Backbone.",
        },
    },
    "text_embeddings": {
        "outputs": {
            "conditioning": "The encoded prompts. Connect to Text Cond on Generative Backbone.",
        },
    },
    "noise_clips": {
        "outputs": {
            "latent": "Noise in the sizes of the list. Connect to Noisy Latent on Generative Backbone, where a dataset would go.",
        },
    },
    "dmd2_distillation": {
        "inputs": {
            "prediction": "The model with the LoRA to distill, from Generative Backbone.",
        },
        "outputs": {
            "loss": "Connect to Trainer Engine. It turns the training into a DMD2 distillation.",
        },
    },
}
