"""Help texts for LatentFlow's training control-flow & dynamic scheduling nodes."""

HELP = {
    "dataset_switch": {
        "params": {
            "mode": "How batches are drawn from Dataset A and Dataset B during training.",
            "condition": "Metric or step rule that activates Dataset B (used by switch and crossfade modes).",
            "switch_step": "Training step at which Dataset B activates when Condition is step_gte.",
            "switch_progress": "Fraction of total training steps (0.05 to 0.95) at which Dataset B activates when Condition is progress_gte.",
            "loss_threshold": "EMA loss threshold below which Dataset B activates when Condition is ema_loss_lte.",
            "transition_steps": "Number of steps over which the draw probability ramps linearly from Dataset A to Dataset B.",
            "latch_switch": "Keep using Dataset B once EMA loss crosses the threshold, even if loss later fluctuates upward.",
            "steps_a": "Consecutive training steps drawn from Dataset A in alternate_steps mode.",
            "steps_b": "Consecutive training steps drawn from Dataset B in alternate_steps mode.",
            "prob_b": "Fixed probability of drawing each sample from Dataset B in weighted_mix mode.",
        },
        "options": {
            "mode": {
                "switch_at_condition": "Train 100% on Dataset A until the condition becomes true, then switch to 100% Dataset B.",
                "crossfade_a_to_b": "Ramp smoothly from Dataset A to Dataset B over Crossfade Steps once the condition becomes true.",
                "alternate_steps": "Cycle deterministically between Steps on A and Steps on B throughout the run.",
                "weighted_mix": "Sample Dataset B with fixed probability Dataset B Probability on every step.",
            },
            "condition": {
                "step_gte": "Activates when the current step reaches or exceeds Switch at Step.",
                "progress_gte": "Activates when training progress (step / max_steps) reaches Switch at Progress.",
                "ema_loss_lte": "Activates once the smoothed EMA training loss drops to or below EMA Loss Threshold.",
            },
        },
    },
    "noise_schedule_switch": {
        "params": {
            "condition": "Rule that triggers the transition from Schedule A (Early) to Schedule B (Late).",
            "switch_step": "Training step at which Schedule B activates when Condition is step_gte.",
            "switch_progress": "Fraction of total training steps at which Schedule B activates when Condition is progress_gte.",
            "loss_threshold": "EMA loss threshold below which Schedule B activates when Condition is ema_loss_lte.",
            "transition_steps": "0 for a hard switch; >0 to ramp probabilistically from Schedule A to Schedule B over N steps.",
            "latch_switch": "Stay on Schedule B once EMA loss crosses the threshold.",
        },
        "options": {
            "condition": {
                "step_gte": "Activates when the current step reaches or exceeds Switch at Step.",
                "progress_gte": "Activates when training progress reaches Switch at Progress.",
                "ema_loss_lte": "Activates once the smoothed EMA training loss drops to or below EMA Loss Threshold.",
            },
        },
    },
    "loss_gate": {
        "params": {
            "condition": "Rule deciding when the True branch is active. When closed on an auxiliary loss, GPU decode and vision forward are skipped completely.",
            "switch_step": "Start or switch step when Condition is step_gte or step_range.",
            "end_step": "Inclusive end step for step_range (0 keeps the gate open until the end of training).",
            "switch_progress": "Fraction of total training steps at which the gate opens when Condition is progress_gte.",
            "loss_threshold": "EMA loss threshold below which the gate opens when Condition is ema_loss_lte.",
            "every_n": "Open the gate every N steps when Condition is every_n_steps.",
            "ramp_steps": "Linearly ramp the True branch weight from 0 to Weight (True Branch) over N steps to prevent gradient shocks.",
            "weight_true": "Multiplier applied to Loss (When True) when the gate is open.",
            "weight_false": "Multiplier applied to Loss (When False / Opt.) when the gate is closed.",
            "latch": "Keep the gate open once EMA loss crosses the threshold (applies to ema_loss_lte).",
        },
        "options": {
            "condition": {
                "step_gte": "Open once step >= Start / Switch Step.",
                "progress_gte": "Open once training progress >= Switch at Progress.",
                "ema_loss_lte": "Open once EMA loss <= EMA Loss Threshold.",
                "step_range": "Open only while Start / Switch Step <= step <= End Step.",
                "every_n_steps": "Open only on steps divisible by Every N Steps.",
            },
        },
    },
    "training_guard": {
        "params": {
            "ema_alpha": "Exponential moving average smoothing factor (0.01 to 0.5) used to track stable training loss.",
            "min_steps": "Warmup steps before best-checkpoint saving, LR plateau reduction, or early stopping can trigger.",
            "save_best_checkpoint": "Automatically write <output_name>_best.safetensors whenever EMA loss reaches a new minimum.",
            "best_cooldown_steps": "Minimum steps between consecutive _best checkpoint writes.",
            "early_stop_on_plateau": "Stop training cleanly if EMA loss does not improve by at least Min EMA Improvement for Early Stop Patience steps.",
            "patience_steps": "Number of non-improving steps after Warmup Min Steps before early stopping triggers.",
            "min_delta": "Minimum EMA loss decrease required to reset plateau patience counters.",
            "reduce_lr_on_plateau": "Multiply the scheduled learning rate by LR Decay Factor whenever EMA loss stalls for LR Plateau Patience steps.",
            "lr_patience": "Number of non-improving steps before multiplying the learning rate by LR Decay Factor.",
            "lr_decay_factor": "Factor applied to the learning rate multiplier on each plateau reduction.",
            "skip_grad_spike": "Skip optimizer.step() on steps where grad_norm exceeds Max Grad Norm Before Skip (non-fused optimizers).",
            "max_grad_spike": "Maximum gradient norm allowed before skipping the optimizer update.",
        },
        "options": {},
    },
}
