"""Late-time spatial profile comparison at 16384 steps (N=512 vs N=1024).

Uses the established restartable evolution and compares the local and wider
compaction profiles at a common physical endpoint. N=1024 is a finite
resolution comparator, not continuum truth.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run, resume_run, _bind
from experimental.solver_loader import load_solver_definitions


def _evolve(path, n):
    result = start_run(path, max_steps=2048, n_cheb=n, dt0=1.0e-3)
    for segment in range(8):
        if segment:
            result = resume_run(path, max_steps=2048)
        meta, arrays = load_checkpoint(path)
        assert meta["step"] == (segment + 1) * 2048
        assert meta["phase"] == "pre_excision"
        assert all(np.all(np.isfinite(arrays[k]))
                   for k in ("R", "M", "e", "U", "A", "G"))
    ns = load_solver_definitions(n_cheb=n, dt0=1.0e-3)
    _bind(ns, x=arrays["x"], D=arrays["D"],
          vector_ones=np.ones(n + 1, dtype=np.float64))
    efrw = ns.energy_FRW(meta["time"])
    c = ns.compact_function(arrays["M"], arrays["R"], efrw)
    order = np.argsort(arrays["x"])
    x, c = np.asarray(arrays["x"])[order], np.asarray(c)[order]
    i = int(np.argmax(c))
    return {"N": n, "time": float(meta["time"]), "x": x, "C": c,
            "Cmax": float(c[i]), "x_peak": float(x[i])}


def _norms(grid, ref, val):
    d = val - ref
    scale = max(float(np.max(np.abs(ref))), 1.0e-14)
    return {"L1_abs": float(np.trapezoid(np.abs(d), grid)),
            "L2_abs": float(np.sqrt(np.trapezoid(d*d, grid))),
            "Linf_abs": float(np.max(np.abs(d))),
            "Linf_rel": float(np.max(np.abs(d))/scale)}


def test_late_time_profile_512_vs_1024_at_16384(tmp_path):
    low = _evolve(tmp_path / "profile-late-N512.npz", 512)
    high = _evolve(tmp_path / "profile-late-N1024.npz", 1024)
    assert abs(low["time"] - high["time"]) < 1.0e-11
    grid_lo = max(low["x"][0], high["x"][0])
    grid_hi = min(low["x"][-1], high["x"][-1])
    grid = np.linspace(grid_lo, grid_hi, 1200)
    low_all, high_all = np.interp(grid, low["x"], low["C"]), np.interp(grid, high["x"], high["C"])

    local_lo = max(grid_lo, high["x_peak"] - 2.5)
    local_hi = min(grid_hi, high["x_peak"] + 2.5)
    local_grid = np.linspace(local_lo, local_hi, 800)
    low_local = np.interp(local_grid, low["x"], low["C"])
    high_local = np.interp(local_grid, high["x"], high["C"])

    diag = {
        "step": 16384, "time": high["time"],
        "N512": {"Cmax": low["Cmax"], "x_peak": low["x_peak"]},
        "N1024": {"Cmax": high["Cmax"], "x_peak": high["x_peak"]},
        "delta_Cmax_512_minus_1024": low["Cmax"] - high["Cmax"],
        "delta_xpeak_512_minus_1024": low["x_peak"] - high["x_peak"],
        "full_common_domain": [float(grid_lo), float(grid_hi)],
        "full_profile": _norms(grid, high_all, low_all),
        "local_window": [float(local_lo), float(local_hi)],
        "local_profile": _norms(local_grid, high_local, low_local),
        "reference_note": "N=1024 is a finite-resolution comparator, not continuum truth",
    }
    print("LATE_TIME_PROFILE_16384=" + json.dumps(diag, sort_keys=True))
    assert np.all(np.isfinite(low_all)) and np.all(np.isfinite(high_all))
