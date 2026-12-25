"""Third-resolution late-time profile comparison: N=1024 vs N=2048."""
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
    comp = ns.compact_function(arrays["M"], arrays["R"], efrw)
    order = np.argsort(arrays["x"])
    x, comp = np.asarray(arrays["x"])[order], np.asarray(comp)[order]
    i = int(np.argmax(comp))
    return {"N": n, "time": float(meta["time"]), "x": x, "C": comp,
            "Cmax": float(comp[i]), "x_peak": float(x[i])}


def _norms(grid, ref, val):
    d = val - ref
    scale = max(float(np.max(np.abs(ref))), 1.0e-14)
    return {"L1_abs": float(np.trapezoid(np.abs(d), grid)),
            "L2_abs": float(np.sqrt(np.trapezoid(d*d, grid))),
            "Linf_abs": float(np.max(np.abs(d))),
            "Linf_rel": float(np.max(np.abs(d))/scale)}


def test_late_time_profile_1024_vs_2048_at_16384(tmp_path):
    medium = _evolve(tmp_path / "profile-late-N1024.npz", 1024)
    high = _evolve(tmp_path / "profile-late-N2048.npz", 2048)
    assert abs(medium["time"] - high["time"]) < 1.0e-11
    lo = max(medium["x"][0], high["x"][0])
    hi = min(medium["x"][-1], high["x"][-1])
    grid = np.linspace(lo, hi, 1600)
    medium_all = np.interp(grid, medium["x"], medium["C"])
    high_all = np.interp(grid, high["x"], high["C"])
    local_lo = max(lo, high["x_peak"] - 2.5)
    local_hi = min(hi, high["x_peak"] + 2.5)
    local_grid = np.linspace(local_lo, local_hi, 1000)
    medium_local = np.interp(local_grid, medium["x"], medium["C"])
    high_local = np.interp(local_grid, high["x"], high["C"])
    diag = {
        "step": 16384, "time": high["time"],
        "N1024": {"Cmax": medium["Cmax"], "x_peak": medium["x_peak"]},
        "N2048": {"Cmax": high["Cmax"], "x_peak": high["x_peak"]},
        "delta_Cmax_1024_minus_2048": medium["Cmax"] - high["Cmax"],
        "delta_xpeak_1024_minus_2048": medium["x_peak"] - high["x_peak"],
        "full_common_domain": [float(lo), float(hi)],
        "full_profile": _norms(grid, high_all, medium_all),
        "local_window": [float(local_lo), float(local_hi)],
        "local_profile": _norms(local_grid, high_local, medium_local),
        "reference_note": "N=2048 is a finite-resolution comparator, not continuum truth",
        "horizon_samples_N1024": len(load_checkpoint(tmp_path / "profile-late-N1024.npz")[1]["Mhorizon"]),
        "horizon_samples_N2048": len(load_checkpoint(tmp_path / "profile-late-N2048.npz")[1]["Mhorizon"]),
    }
    print("LATE_TIME_PROFILE_1024_2048_16384=" + json.dumps(diag, sort_keys=True))
    assert np.all(np.isfinite(medium_all)) and np.all(np.isfinite(high_all))
