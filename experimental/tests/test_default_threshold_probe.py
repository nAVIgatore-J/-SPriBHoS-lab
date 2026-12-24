"""Controlled pre-excision probe of the unmodified physical transition thresholds.

Uses the default initial perturbation parameter 2/3, N=512 and dt0=1e-3.
Advances in four restartable 2048-step segments (8192 steps total), recording
whether Cmax reaches the source-defined 1.01/1.2 criteria. It does not
manufacture an excision transition.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run, resume_run


def test_default_threshold_approach_probe(tmp_path):
    checkpoint = tmp_path / "default-threshold-probe.npz"
    segments = []
    result = start_run(checkpoint, max_steps=2048, n_cheb=512, dt0=1.0e-3)
    for segment_index in range(4):
        if segment_index > 0:
            result = resume_run(checkpoint, max_steps=2048)
        meta, arrays = load_checkpoint(checkpoint)
        assert np.all(np.isfinite(arrays["R"]))
        assert np.all(np.isfinite(arrays["M"]))
        assert np.all(np.isfinite(arrays["e"]))
        assert meta["phase"] in ("pre_excision", "excision")
        segments.append({
            "segment": segment_index + 1,
            "result": result,
            "step": meta["step"],
            "time": meta["time"],
            "Cmax": meta.get("Cmax"),
            "phase": meta["phase"],
        })
        if meta["phase"] == "excision":
            break

    meta, arrays = load_checkpoint(checkpoint)
    print("DEFAULT_THRESHOLD_PROBE=" + json.dumps({
        "segments": segments,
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
