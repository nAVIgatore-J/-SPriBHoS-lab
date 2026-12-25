"""Extended default-threshold evolution at N=1024.

Advances the unmodified default initial perturbation for 16384 restartable
steps in eight 2048-step segments. Records compaction peak, peak position,
and finite-state checks. The N=512 result at the same endpoint is available
from the companion 16384-step probe; this test does not claim continuum truth.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run, resume_run, _bind
from experimental.solver_loader import load_solver_definitions


def test_default_threshold_16384_steps_n1024(tmp_path):
    n = 1024
    checkpoint = tmp_path / "default-threshold-N1024-16384.npz"
    ns = load_solver_definitions(n_cheb=n, dt0=1.0e-3)
    segments = []

    result = start_run(checkpoint, max_steps=2048, n_cheb=n, dt0=1.0e-3)
    for index in range(8):
        if index:
            result = resume_run(checkpoint, max_steps=2048)
        meta, arrays = load_checkpoint(checkpoint)
        assert meta["step"] == (index + 1) * 2048
        assert meta["phase"] == "pre_excision"
        for field in ("R", "M", "e", "U", "A", "G"):
            assert np.all(np.isfinite(arrays[field]))

        _bind(ns, x=arrays["x"], D=arrays["D"],
              vector_ones=np.ones(n + 1, dtype=np.float64))
        efrw = ns.energy_FRW(meta["time"])
        compaction = ns.compact_function(arrays["M"], arrays["R"], efrw)
        peak_index = int(np.argmax(compaction))
        segments.append({
            "step": int(meta["step"]),
            "time": float(meta["time"]),
            "Cmax": float(compaction[peak_index]),
            "x_peak": float(arrays["x"][peak_index]),
        })

    final_meta, final_arrays = load_checkpoint(checkpoint)
    diagnostics = {
        "N_cheb": n,
        "dt0": 1.0e-3,
        "step": int(final_meta["step"]),
        "time": float(final_meta["time"]),
        "phase": final_meta["phase"],
        "threshold_crossed": final_meta.get("threshold_crossed"),
        "horizon_samples": int(len(final_arrays["store_time"])),
        "C_horizon_criterion": 1.01,
        "C_excision_criterion": 1.2,
        "segments": segments,
    }
    print("DEFAULT_THRESHOLD_N1024_16384=" +
          json.dumps(diagnostics, sort_keys=True))
    assert final_meta["step"] == 16384
    assert final_meta["phase"] == "pre_excision"
