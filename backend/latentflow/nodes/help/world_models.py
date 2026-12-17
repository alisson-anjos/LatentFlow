"""Help text for the world model nodes (Episode Dataset, World Model Probe, Environment, Run in Environment,
Train Policy in Environment)."""

from __future__ import annotations

HELP: dict[str, dict[str, dict]] = {
    "episode_dataset": {
        "params": {
            "folder": "Folder with one .safetensors file per episode (or per batch of parallel episodes) and optional .json sidecars with 'dt'. Several folders can be given separated by commas, for example the first recording plus a DAgger round.",
            "val_fraction": "Share of files kept for validation; validation never shares an episode with training.",
            "max_files": "Load at most this many files (0 = all), for quick experiments.",
            "seed": "Seed of the random train/validation split of the files.",
        },
        "options": {
            "layout": {
                "time_batch": "Each tensor is (steps, parallel episodes, ...), as vectorised simulators record.",
                "time": "Each tensor is (steps, ...): one episode per file.",
            },
        },
    },
    "world_model_probe": {
        "params": {
            "windows": "How many random windows to read for the probes (half as many on validation).",
            "ridge": "Ridge strength of the linear probes; larger is smoother.",
            "output_path": "Where to save the chart of probe results.",
        },
    },
    "environment": {
        "params": {
            "plugin": "The environment class: a Python file and class name (./envs/my_env.py:MyEnv) or an importable module and class (my_pkg.envs:MyEnv). It must have reset(), observe() returning a dict of (agents, ...) tensors, step(action) returning a dict (reward and done are recognised) and an integer action_dim; expert() and summary() are optional. The default, latentflow.environments.forage:ForageArena, is a small built-in example (find a goal around obstacles, options rays and obstacles) to try the agent templates.",
            "options": "Keyword arguments for the class, as a JSON object, for example {\"every\": 5}.",
            "batch": "How many agents act in parallel (rows of every tensor).",
            "seed": "Seed given to the environment; Run in Environment and Train Policy in Environment derive their own seeds from it.",
            "device": "Where the environment's tensors live; the model runs there too.",
        },
        "options": {
            "device": {
                "cuda": "On the GPU (fast for batched simulators written in PyTorch).",
                "cpu": "On the CPU (for simulators without GPU support or small tests).",
            },
        },
    },
    "environment_rollout": {
        "params": {
            "driver": "Who chooses the actions: the world model, the environment's expert, or a mix of both.",
            "model_share": "With 'mix', the share of agents driven by the model; the others follow the expert.",
            "action_noise": "Gaussian noise added to every action, for more varied recordings.",
            "episodes": "How many batches to run, each with a new seed; scores are averaged and each batch is one recorded file.",
            "steps": "Agent steps per batch.",
            "seed": "Seed of the first batch; the next batches count up from it. Use seeds never recorded for training to test.",
            "record_folder": "Empty: only score. Otherwise each batch is saved as one .safetensors file (observations, action, expert, everything step() returns), ready for Episode Dataset.",
        },
        "options": {
            "driver": {
                "model": "The world model acts from what it perceives: the closed-loop test.",
                "expert": "The environment's expert acts (needs expert()): a baseline, or recordings for a first dataset.",
                "mix": "A share of the agents act by the model and the rest by the expert; the expert's actions are recorded for all of them (DAgger).",
            },
        },
    },
    "train_policy_in_environment": {
        "params": {
            "iterations": "How many rounds of collecting steps and updating the policy.",
            "rollout_steps": "Steps every agent takes per iteration before the update (iterations x steps x agents experiences in total).",
            "lr": "Learning rate of the policy head, the reflex path and the exploration noise.",
            "value_lr": "Learning rate of the value head, which predicts future reward and is trained from scratch here.",
            "gamma": "How much future reward counts; 0.99 looks about 100 steps ahead.",
            "gae_lambda": "Generalised advantage estimation: 1 uses whole returns (unbiased, noisy), lower values trust the value head more.",
            "ppo_epochs": "How many passes over each rollout's experiences.",
            "minibatch": "Experiences per gradient step.",
            "clip": "PPO clip range: how far one update may move the probability of an action.",
            "init_log_std": "Initial exploration: the log of the noise added to the policy's actions (-1 is about 0.37). It is learned.",
            "entropy": "Bonus for keeping exploration noise; 0 lets it shrink as the policy becomes sure.",
            "imitation_weight": "Keeps the policy near the environment's expert (needs expert()) while reward takes over; 0 = reward only.",
            "reward_scale": "Multiplies the reward before learning, for rewards that are very small or very large.",
            "eval_every": "Every N iterations, test the noise-free policy on seeds not used for training, chart it and keep the best checkpoint (0 = only at the end).",
            "eval_steps": "Steps of each evaluation.",
            "output_dir": "Where the final and best models are saved (standard world-model files plus value_head.safetensors). After every iteration the run is also saved to checkpoints/last, so a stop loses at most the iteration in progress.",
            "resume": "Continue a stopped run from this output folder instead of starting over: the policy, value head, exploration spread, optimizer state, iteration count, best score and charts come back. Iterations is the total to reach, so set it above the iterations already done.",
        },
        "options": {
            "resume": {
                "no": "Start a new run from the connected model.",
                "last": "Continue from the last finished iteration (checkpoints/last).",
                "best": "Continue from the best evaluation so far (checkpoints/best).",
            },
        },
    },
}
