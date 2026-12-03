import numpy as np

from latentflow.engine.noise_schedule import sample_timesteps


def test_a_shift_above_one_trains_noisier_steps() -> None:
    plain = 1 - sample_timesteps({"distribution": "logit_normal"}, 4000, seed=1)
    shifted = 1 - sample_timesteps({"distribution": "logit_normal", "flow_shift": 3.0}, 4000, seed=1)
    assert shifted.mean() > plain.mean() + 0.1
    assert np.all((shifted > 0) & (shifted < 1))
