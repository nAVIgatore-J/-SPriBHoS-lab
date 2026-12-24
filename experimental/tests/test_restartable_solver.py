"""Short numerical equivalence test for the restartable SPriBHoS driver.

This is deliberately limited to two RK4 steps. It is not a production run
and does not claim validation of a complete horizon/excision evolution.
"""
import numpy as np

from experimental.restartable_solver import start_run, resume_run
from experimental.checkpointing import load_checkpoint


def test_pre_excision_stop_resume_matches_uninterrupted(tmp_path):
    continuous = tmp_path / "continuous.npz"
    interrupted = tmp_path / "interrupted.npz"

    result_continuous = start_run(continuous, max_steps=2)
    result_first = start_run(interrupted, max_steps=1)
    result_resumed = resume_run(interrupted, max_steps=1)

    assert result_first["status"] == "paused"
    assert result_resumed["step"] == result_continuous["step"]
    assert result_resumed["phase"] == result_continuous["phase"]

    meta_a, arrays_a = load_checkpoint(continuous)
    meta_b, arrays_b = load_checkpoint(interrupted)
    assert meta_a["time"] == meta_b["time"]
    assert meta_a["step"] == meta_b["step"]
    assert meta_a["phase"] == meta_b["phase"]

    assert arrays_a.keys() == arrays_b.keys()
    for name in arrays_a:
        np.testing.assert_array_equal(arrays_a[name], arrays_b[name])


def test_low_resolution_pre_excision_stop_resume_matches_uninterrupted(tmp_path):
    continuous = tmp_path / "lowres-continuous.npz"
    interrupted = tmp_path / "lowres-interrupted.npz"

    full = start_run(continuous, max_steps=2, n_cheb=64)
    start_run(interrupted, max_steps=1, n_cheb=64)
    resumed = resume_run(interrupted, max_steps=1)

    assert resumed["step"] == full["step"] == 2
    meta_a, arrays_a = load_checkpoint(continuous)
    meta_b, arrays_b = load_checkpoint(interrupted)
    assert meta_a["parameters"]["N_cheb"] == 64
    assert meta_b["parameters"]["N_cheb"] == 64
    assert meta_a["time"] == meta_b["time"]
    assert arrays_a.keys() == arrays_b.keys()
    for name in arrays_a:
        np.testing.assert_array_equal(arrays_a[name], arrays_b[name])
