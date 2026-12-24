"""Controlled pre-excision probe of the unmodified physical transition thresholds.

Uses the default initial perturbation parameter 2/3, N=512 and dt0=1e-3.
It records whether Cmax reaches the source-defined 1.01/1.2 criteria within
2048 steps. It does not manufacture an excision transition.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run


def test_default_threshold_approach_probe(tmp_path):
    checkpoint = tmp_path / "default-threshold-probe.npz"
    result = start_run(checkpoint, max_steps=2048, n_cheb=512, dt0=1.0e-3)
    meta, arrays = load_checkpoint(checkpoint)
    assert np.all(np.isfinite(arrays["R"]))
    assert np.all(np.isfinite(arrays["M"]))
    assert np.all(np.isfinite(arrays["e"]))
    assert meta["phase"] in ("pre_excision", "excision")
    print("DEFAULT_THRESHOLD_PROBE=" + json.dumps({
        "result": result,
        "phase": meta["phase"],
        "step": meta["step"],
        "time": meta["time"],
        "Cmax": meta.get("Cmax"),
        "threshold_crossed": meta.get("threshold_crossed"),
        "C_horizon_criterion": 1.01,
        "C_excision_criterion": 1.2,
        "N_cheb": 512,
        "dt0": 1.0e-3,
    }, sort_keys=True))
