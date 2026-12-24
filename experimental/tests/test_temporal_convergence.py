"""Temporal convergence diagnostic at a common physical time.

The spatial resolution is fixed at N=512. Runs use dt0, dt0/2 and dt0/4,
and the final step is clipped so every profile is evaluated at the same time.
This is a pre-excision numerical diagnostic, not a physical collapse result.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run, _bind
from experimental.solver_loader import load_solver_definitions


TARGET_TIME = 1.5773928903959165
N_CHEB = 512
DT_VALUES = (1.0e-3, 5.0e-4, 2.5e-4)


def _ascending(x, y):
    order = np.argsort(np.asarray(x))
    return np.asarray(x)[order], np.asarray(y)[order]


def _peak(x, y):
    i = int(np.argmax(y))
    lo, hi = max(0, i - 2), min(len(x), i + 3)
    fit = np.polyfit(x[lo:hi], y[lo:hi], 2)
    xv = -fit[1] / (2.0 * fit[0]) if fit[0] < 0 else float(x[i])
    if not (x[max(0, i-1)] <= xv <= x[min(len(x)-1, i+1)]):
        xv = float(x[i])
    return {"x": float(xv), "C": float(np.polyval(fit, xv))}


def _norms(x, ref, val):
    d = val-ref
    return {"L1_abs": float(np.trapezoid(np.abs(d), x)),
            "L2_abs": float(np.sqrt(np.trapezoid(d*d, x))),
            "Linf_abs": float(np.max(np.abs(d))),
            "Linf_rel": float(np.max(np.abs(d))/max(float(np.max(np.abs(ref))), 1e-14))}


def test_temporal_convergence_at_common_physical_time(tmp_path):
    profiles = {}
    for dt0 in DT_VALUES:
        path = tmp_path / f"temporal-{dt0:.7f}.npz"
        result = start_run(path, max_steps=5000, n_cheb=N_CHEB,
                           dt0=dt0, stop_time=TARGET_TIME)
        meta, arrays = load_checkpoint(path)
        assert result["status"] == "time_reached"
        assert meta["phase"] == "pre_excision"
        assert abs(meta["time"] - TARGET_TIME) < 1e-14
        assert np.all(np.isfinite(arrays["R"]))
        assert np.all(np.isfinite(arrays["M"]))
        assert np.all(np.isfinite(arrays["e"]))
        ns = load_solver_definitions(n_cheb=N_CHEB, dt0=dt0)
        _bind(ns, x=arrays["x"], D=arrays["D"],
              vector_ones=np.ones(N_CHEB+1))
        efrw = ns.energy_FRW(meta["time"])
        comp = ns.compact_function(arrays["M"], arrays["R"], efrw)
        x, c = _ascending(arrays["x"], comp)
        profiles[dt0] = {"x": x, "C": c, "peak": _peak(x, c),
                         "step": int(meta["step"]), "time": float(meta["time"])}

    ref = profiles[DT_VALUES[-1]]
    lower = max(float(p["x"][0]) for p in profiles.values())
    upper = min(float(p["x"][-1]) for p in profiles.values())
    grid = np.linspace(lower, upper, 800)
    cref = np.interp(grid, ref["x"], ref["C"])
    rows = []
    for dt0 in DT_VALUES[:-1]:
        p = profiles[dt0]
        candidate = np.interp(grid, p["x"], p["C"])
        rows.append({"dt0": dt0, "steps": p["step"],
                     "delta_peak_x": p["peak"]["x"]-ref["peak"]["x"],
                     "delta_peak_C": p["peak"]["C"]-ref["peak"]["C"],
                     "profile": _norms(grid, cref, candidate)})
    print("TEMPORAL_CONVERGENCE_DIAGNOSTICS=" + json.dumps({
        "N_cheb": N_CHEB, "target_time": TARGET_TIME,
        "reference_dt0": DT_VALUES[-1],
        "runs": {str(k): {"steps": v["step"], "peak": v["peak"]}
                 for k, v in profiles.items()},
        "comparisons": rows,
    }, sort_keys=True))
