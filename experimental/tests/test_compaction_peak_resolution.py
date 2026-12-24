"""Local compaction-peak resolution diagnostic at a common physical time.

Five resolutions are evolved for 512 RK4 steps. N=1024 is the highest
resolution comparator, not an exact continuum solution.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run, _bind
from experimental.solver_loader import load_solver_definitions


def _ascending(x, y):
    order = np.argsort(np.asarray(x))
    return np.asarray(x)[order], np.asarray(y)[order]


def _peak_fit(x, y):
    i = int(np.argmax(y))
    result = {"index": i, "x_discrete": float(x[i]),
              "C_discrete": float(y[i]), "x_fit": float(x[i]),
              "C_fit": float(y[i]), "fit_used": False}
    lo, hi = max(0, i - 2), min(len(x), i + 3)
    if hi - lo < 3:
        return result
    a, b, c = np.polyfit(x[lo:hi], y[lo:hi], 2)
    if not np.isfinite(a) or a >= 0:
        return result
    xv = -b / (2.0 * a)
    if not (x[max(0, i - 1)] <= xv <= x[min(len(x) - 1, i + 1)]):
        return result
    cv = float(np.polyval([a, b, c], xv))
    if not np.isfinite(cv):
        return result
    result.update(x_fit=float(xv), C_fit=cv, fit_used=True)
    return result


def _local_norms(x, reference, candidate):
    delta = candidate - reference
    scale = max(float(np.max(np.abs(reference))), 1.0e-14)
    return {"L1_abs": float(np.trapezoid(np.abs(delta), x)),
            "L2_abs": float(np.sqrt(np.trapezoid(delta * delta, x))),
            "Linf_abs": float(np.max(np.abs(delta))),
            "Linf_rel": float(np.max(np.abs(delta)) / scale)}


def test_compaction_peak_location_and_local_profile(tmp_path):
    states = {}
    resolutions = (64, 128, 256, 512, 1024)
    for n in resolutions:
        path = tmp_path / f"peak-resolution-{n}.npz"
        result = start_run(path, max_steps=512, n_cheb=n)
        meta, arrays = load_checkpoint(path)
        assert meta["step"] == 512
        assert meta["phase"] == "pre_excision"
        assert result["status"] == "paused"
        ns = load_solver_definitions(n_cheb=n)
        _bind(ns, vector_ones=np.ones(n + 1), x=arrays["x"], D=arrays["D"])
        efrw = ns.energy_FRW(meta["time"])
        compaction = ns.compact_function(arrays["M"], arrays["R"], efrw)
        x, c = _ascending(arrays["x"], compaction)
        states[n] = {"time": float(meta["time"]), "x": x, "C": c,
                     "peak": _peak_fit(x, c), "rmww": float(ns.rmww)}

    times = [states[n]["time"] for n in resolutions]
    assert max(times) - min(times) < 1.0e-12
    reference = states[1024]
    half_width = reference["rmww"] / 4.0
    lower = max(float(reference["x"][0]),
                reference["peak"]["x_fit"] - half_width)
    upper = min(float(reference["x"][-1]),
                reference["peak"]["x_fit"] + half_width)
    for n in resolutions:
        lower = max(lower, float(states[n]["x"][0]))
        upper = min(upper, float(states[n]["x"][-1]))
    assert upper > lower
    grid = np.linspace(lower, upper, 700)
    cref = np.interp(grid, reference["x"], reference["C"])

    rows = []
    for n in (256, 512):
        state = states[n]
        candidate = np.interp(grid, state["x"], state["C"])
        rows.append({
            "N_cheb": n, "reference_N_cheb": 1024, "time": times[0],
            "peak": state["peak"],
            "delta_x_peak_fit": float(state["peak"]["x_fit"] -
                                      reference["peak"]["x_fit"]),
            "delta_C_peak_fit": float(state["peak"]["C_fit"] -
                                      reference["peak"]["C_fit"]),
            "local_profile": _local_norms(grid, cref, candidate),
        })

    for n, state in states.items():
        assert np.all(np.isfinite(state["x"]))
        assert np.all(np.isfinite(state["C"]))
        assert 0 <= state["peak"]["index"] < len(state["x"])

    print("COMPACTION_PEAK_N1024_DIAGNOSTICS=" + json.dumps({
        "reference_N_cheb": 1024, "time": times[0],
        "window": [lower, upper],
        "peaks": {str(n): states[n]["peak"] for n in resolutions},
        "comparisons": rows,
    }, sort_keys=True))
