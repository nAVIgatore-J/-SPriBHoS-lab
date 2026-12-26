"""Spatial localization of Chebyshev derivative disagreement during RK4 stages.

The upstream solver is not modified. For each stage this diagnostic compares
D @ U with a scaled degree-6 local polynomial derivative on nine neighboring
Chebyshev nodes, and records where the disagreement is concentrated.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _local_derivative_all(x, y, window=9, degree=6):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.full(y.shape, np.nan, dtype=float)
    half = window // 2
    for i in range(y.size):
        lo = min(max(i - half, 0), y.size - window)
        hi = lo + window
        xx = x[lo:hi]
        yy = y[lo:hi]
        if not np.all(np.isfinite(xx)) or not np.all(np.isfinite(yy)):
            continue
        origin = float(x[i])
        scale = float(np.max(np.abs(xx - origin)))
        if not np.isfinite(scale) or scale == 0:
            continue
        z = (xx - origin) / scale
        coeff = np.polynomial.polynomial.polyfit(z, yy, degree)
        out[i] = float(coeff[1] / scale)
    return out


def _finite_stats(a):
    a = np.asarray(a, dtype=float)
    good = np.isfinite(a)
    if not good.any():
        return {"finite": 0, "max_abs": None, "rms": None}
    v = a[good]
    return {"finite": int(good.sum()), "max_abs": float(np.max(np.abs(v))),
            "rms": float(np.sqrt(np.mean(v * v)))}


def _region_stats(error, x):
    n = len(error)
    bands = {
        "outer_1pct": np.arange(0, max(1, int(np.ceil(.01*n)))),
        "outer_10pct": np.arange(0, max(1, int(np.ceil(.10*n)))),
        "interior_10_90pct": np.arange(int(.10*n), max(int(.10*n)+1, int(.90*n))),
        "inner_10pct": np.arange(int(.90*n), n),
        "inner_1pct": np.arange(max(0, n-int(np.ceil(.01*n))), n),
    }
    result = {}
    for name, ids in bands.items():
        vals = np.asarray(error)[ids]
        vals = vals[np.isfinite(vals)]
        result[name] = {
            "count": int(vals.size),
            "max_abs": float(np.max(np.abs(vals))) if vals.size else None,
            "rms": float(np.sqrt(np.mean(vals**2))) if vals.size else None,
        }
    valid = np.flatnonzero(np.isfinite(error))
    if valid.size:
        j = int(valid[np.argmax(np.abs(np.asarray(error)[valid]))])
        result["global_max"] = {"index": j, "x": float(x[j]),
                                "error": float(error[j])}
    else:
        result["global_max"] = None
    return result


def _run(n, max_steps=4):
    ns = load_solver_definitions(n_cheb=n, dt0=1.e-3)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))

    row_norm = np.linalg.norm(ns.D, axis=1)
    matrix_info = {
        "shape": list(ns.D.shape),
        "row_norm_outer": float(row_norm[0]),
        "row_norm_inner": float(row_norm[-1]),
        "row_norm_median": float(np.median(row_norm)),
        "row_norm_p95": float(np.quantile(row_norm, .95)),
        "row_norm_max": float(np.max(row_norm)),
        "row_norm_max_index": int(np.argmax(row_norm)),
        "note": "D has a constant null mode; no naive condition number is reported."
    }

    original_dynamic = ns.system_dynamic_RK
    stages = []

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        local = _local_derivative_all(ns.x, Up)
        spectral = np.asarray(devUp, dtype=float)
        error = spectral - local
        stages.append({
            "stage_call": len(stages)+1,
            "stage": ("k1", "k2", "k3", "k4")[len(stages) % 4],
            "step": len(stages)//4 + 1,
            "spectral": _finite_stats(spectral),
            "local": _finite_stats(local),
            "difference": _finite_stats(error),
            "regions": _region_stats(error, ns.x),
            "spectral_nonfinite_indices": np.flatnonzero(~np.isfinite(spectral))[:12].tolist(),
            "local_nonfinite_indices": np.flatnonzero(~np.isfinite(local))[:12].tolist(),
        })
        return original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    _bind(ns, system_dynamic_RK=dynamic_probe)
    state = {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}
    t = float(ns.t_initial)
    steps = []
    for step in range(1, max_steps+1):
        dt = float(ns.dt0*np.sqrt(t))
        tn = t + dt
        start = len(stages)
        values = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                                state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {"U": uu, "R": rr, "M": mm, "e": ee, "A": aa, "G": gg}
        steps.append({"step": step, "time": tn,
                      "all_fields_finite": all(np.all(np.isfinite(v)) for v in state.values()),
                      "stages": stages[start:]})
        t = tn
        if not all(np.all(np.isfinite(v)) for v in state.values()):
            break
    return {"N": n, "radial_order": "x[0]=outer radius; x[-1]=center",
            "D_row_norms": matrix_info, "steps": steps}


def test_spatial_derivative_error_localization():
    results = {str(n): _run(n, 4) for n in (1024, 2048, 4096)}
    print("SPATIAL_DERIVATIVE_LOCALIZATION=" + json.dumps(results, sort_keys=True))
    assert set(results) == {"1024", "2048", "4096"}
    assert all(r["D_row_norms"]["shape"] == [n+1, n+1]
               for n, r in ((1024, results["1024"]),
                            (2048, results["2048"]),
                            (4096, results["4096"])))
