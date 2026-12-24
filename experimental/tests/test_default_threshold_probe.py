"""Controlled pre-excision probe of the unmodified physical transition thresholds.

Uses the default initial perturbation parameter 2/3, N=512 and dt0=1e-3.
Advances in two restartable 2048-step segments (4096 steps total), recording
whether Cmax reaches the source-defined 1.01/1.2 criteria. It does not
manufacture an excision transition.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run, resume_run


def test_default_threshold_approach_probe(tmp_path):
    checkpoint = tmp_path / "default-threshold-probe.npz"
    first = start_run(checkpoint, max_steps=2048, n_cheb=512, dt0=1.0e-3)
    meta1, _ = load_checkpoint(checkpoint)
    second = resume_run(checkpoint, max_steps=2048)
    meta, arrays = load_checkpoint(checkpoint)
    assert np.all(np.isfinite(arrays["R"]))
    assert np.all(np.isfinite(arrays["M"]))
    assert np.all(np.isfinite(arrays["e"]))
    assert meta["phase"] in ("pre_excision", "excision")
    print("DEFAULT_THRESHOLD_PROBE=" + json.dumps({
        "first_segment": first,
        "first_segment_step": meta1["step"],
        "first_segment_time": meta1["time"],
        "second_segment": second,
        "phase": meta["phase"],
        "step": meta["step"],
        "time": meta["time"],
        "Cmax": meta.get("Cmax"),
        "threshold_crossed": meta.get("threshold_crossed"),
        "horizon_samples": len(arrays["store_time"]),
        "last_horizon_time": float(arrays["store_time"][-1]) if len(arrays["store_time"]) else None,
        "C_horizon_criterion": 1.01,
        "C_excision_criterion": 1.2,
        "N_cheb": 512,
        "dt0": 1.0e-3,
    }, sort_keys=True))
