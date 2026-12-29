import numpy as np
import pytest

from latentflow.engine.noise_schedule import parse_sigma_values, sample_sigma_grid, sample_timesteps, shift_sigmas


def test_a_shift_above_one_trains_noisier_steps() -> None:
    plain = 1 - sample_timesteps({"distribution": "logit_normal"}, 4000, seed=1)
    shifted = 1 - sample_timesteps({"distribution": "logit_normal", "flow_shift": 3.0}, 4000, seed=1)
    assert shifted.mean() > plain.mean() + 0.1
    assert np.all((shifted > 0) & (shifted < 1))


def test_parse_sigma_values_dedups_sorts_and_validates() -> None:
    assert parse_sigma_values("0.25, 1.0; 0.50 0.75 0.5") == [1.0, 0.75, 0.5, 0.25]
    with pytest.raises(ValueError):
        parse_sigma_values("   ")
    with pytest.raises(ValueError):
        parse_sigma_values("1.0, 0.0")
    with pytest.raises(ValueError):
        parse_sigma_values("1.2, 0.5")


def test_sigma_grid_samples_exact_shifted_values_and_blends() -> None:
    raw = "1.0, 0.75, 0.50, 0.25"
    expected_s = np.asarray(shift_sigmas([1.0, 0.75, 0.50, 0.25], 5.0))
    expected_t = 1.0 - expected_s

    ts_exact = sample_timesteps(
        {"distribution": "sigma_grid", "sigma_values": raw, "sigma_grid_ratio": 1.0, "flow_shift": 5.0, "min_t": 0.0, "max_t": 1.0},
        count=2000,
        seed=7,
    )
    assert np.any(np.isclose(ts_exact, 0.0, atol=1e-9))
    for tv in ts_exact:
        assert np.any(np.isclose(tv, expected_t, atol=1e-9))

    ts_blend = sample_timesteps(
        {"distribution": "sigma_grid", "sigma_values": raw, "sigma_grid_ratio": 0.6, "flow_shift": 5.0, "min_t": 0.0, "max_t": 1.0},
        count=4000,
        seed=13,
    )
    on_grid = sum(1 for tv in ts_blend if np.any(np.isclose(tv, expected_t, atol=1e-9)))
    frac = on_grid / len(ts_blend)
    assert 0.55 < frac < 0.65

    drawn = sample_sigma_grid(
        (0.9, 0.5),
        {"distribution": "sigma_grid", "sigma_values": "1.0, 0.5", "flow_shift": 5.0},
        seed=3,
    )
    assert drawn in set(shift_sigmas([1.0, 0.5], 5.0))

