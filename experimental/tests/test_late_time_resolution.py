"""Late-time spatial-resolution comparison at a common physical endpoint.

Runs the unmodified default initial perturbation at N=512 and N=1024,
dt0=1e-3, for 8192 restartable steps. N=1024 is a comparator, not an
exact continuum solution. The diagnostic compares compaction peak and
the local compaction profile around the N=1024 peak.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run, resume_run, _bind
from experimental.solver_loader import load_solver_definitions


def _ascending(x, y):
    order = np.argsort(np.asarray(x))
    return np.asarray(x)[order], np.asarray(y)[order]


def _evolve(checkpoint, n):
    result = start_run(checkpoint, max_steps=2048, n_cheb=n, dt0=1.0e-3)
    for segment in range(4):
        if segment:
            result = resume_run(checkpoint, max_steps=2048)
        meta, arrays = load_checkpoint(checkpoint)
        assert meta["step"] == (segment + 1) * 2048
        assert meta["phase"] == "pre_excision"
        assert all(np.all(np.isfinite(arrays[k])) for k in ("R", "M", "e"))
    ns = load_solver_definitions(n_cheb=n, dt0=1.0e-3)
    _bind(ns, x=arrays["x"], D=arrays["D"],
          vector_ones=np.ones(n + 1, dtype=np.float64))
    efrw = ns.energy_FRW(meta["time"])
    c = ns.compact_function(arrays["M"], arrays["R"], efrw)
    x, c = _ascending(arrays["x"], c)
    i = int(np.argmax(c))
    return {
        "N_cheb": n, "step": int(meta["step"]), "time": float(meta["time"]),
        "Cmax": float(np.max(c)), "x_peak": float(x[i]),
        "x": x, "C": c,
    }


def test_late_time_spatial_resolution_512_vs_1024(tmp_path):
    low = _evolve(tmp_path / "late-N512.npz", 512)
    high = _evolve(tmp_path / "late-N1024.npz", 1024)
    assert low["step"] == high["step"] == 8192
    assert abs(low["time"] - high["time"]) < 1.0e-11

    half_width = 2.5
    lower = max(low["x"][0], high["x"][0], high["x_peak"] - half_width)
    upper = min(low["x"][-1], high["x"][-1], high["x_peak"] + half_width)
    assert upper > lower
    grid = np.linspace(lower, upper, 700)
    c_high = np.interp(grid, high["x"], high["C"])
    c_low = np.interp(grid, low["x"], low["C"])
    delta = c_low - c_high
    scale = max(float(np.max(np.abs(c_high))), 1.0e-14)
    diagnostics = {
        "endpoint_step": 8192,
        "time": high["time"],
        "N512": {k: low[k] for k in ("Cmax", "x_peak")},
        "N1024": {k: high[k] for k in ("Cmax", "x_peak")},
        "delta_Cmax_512_minus_1024": low["Cmax"] - high["Cmax"],
        "delta_xpeak_512_minus_1024": low["x_peak"] - high["x_peak"],
        "local_window": [float(lower), float(upper)],
        "local_profile_error": {
            "L1_abs": float(np.trapezoid(np.abs(delta), grid)),
            "L2_abs": float(np.sqrt(np.trapezoid(delta * delta, grid))),
            "Linf_abs": float(np.max(np.abs(delta))),
            "Linf_rel": float(np.max(np.abs(delta)) / scale),
        },
        "reference_note": "N=1024 is a finite-resolution comparator, not continuum truth",
    }
    print("LATE_TIME_RESOLUTION_DIAGNOSTICS=" +
          json.dumps(diagnostics, sort_keys=True))
