"""Independent local-Chebyshev derivative reconstruction at matched RK4 stages.

Compares the upstream full-grid derivative D@U with local Chebyshev fits on
nested windows. The solver is only instrumented; upstream files are untouched.
"""
import json
import numpy as np
from numpy.polynomial import chebyshev as C
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


WINDOWS = ((17, 10), (33, 18), (65, 28))


def _local_cheb_derivative(x, y, center, window, degree):
    n = len(x)
    lo = min(max(center - window // 2, 0), n - window)
    hi = lo + window
    xx = np.asarray(x[lo:hi], dtype=float)
    yy = np.asarray(y[lo:hi], dtype=float)
    if not (np.all(np.isfinite(xx)) and np.all(np.isfinite(yy))):
        return None
    xmin, xmax = float(np.min(xx)), float(np.max(xx))
    scale = 0.5 * (xmax - xmin)
    if not np.isfinite(scale) or scale <= 0:
        return None
    z = (xx - 0.5 * (xmax + xmin)) / scale
    z0 = (float(x[center]) - 0.5 * (xmax + xmin)) / scale
    coeff = C.chebfit(z, yy, degree)
    dcoeff = C.chebder(coeff)
    value = float(C.chebval(z0, dcoeff) / scale)
    return value if np.isfinite(value) else None


def _stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        return {"count": 0, "max_abs": None, "rms": None}
    return {"count": int(a.size), "max_abs": float(np.max(np.abs(a))),
            "rms": float(np.sqrt(np.mean(a*a)))}


def _probe_indices(n):
    ids = set(range(min(33, n + 1)))
    ids.update(range(max(0, n - 32), n + 1))
    ids.update(int(round(f*n)) for f in (.01, .05, .10, .25, .50, .75, .90, .95, .99))
    return sorted(ids)


def _run(n, max_steps=3):
    ns = load_solver_definitions(n_cheb=n, dt0=1.e-3)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))

    ids = _probe_indices(n)
    original_dynamic = ns.system_dynamic_RK
    stage_results = []

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        spectral = np.asarray(devUp, dtype=float)
        records = []
        for window, degree in WINDOWS:
            local = {j: _local_cheb_derivative(ns.x, Up, j, window, degree)
                     for j in ids if window <= len(ns.x)}
            errors = {j: (spectral[j] - val)
                      for j, val in local.items()
                      if val is not None and np.isfinite(spectral[j])}
            outer_ids = [j for j in errors if j <= int(.10*n)]
            inner_ids = [j for j in errors if j >= int(.90*n)]
            interior_ids = [j for j in errors if int(.10*n) < j < int(.90*n)]
            stage_records = {
                "window": window, "degree": degree,
                "global_error": _stats(list(errors.values())),
                "outer_1pct": _stats([errors[j] for j in outer_ids if j <= int(.01*n)]),
                "outer_10pct": _stats([errors[j] for j in outer_ids]),
                "interior_probes": _stats([errors[j] for j in interior_ids]),
                "inner_10pct": _stats([errors[j] for j in inner_ids]),
                "inner_1pct": _stats([errors[j] for j in inner_ids if j >= int(.99*n)]),
                "finite_local_count": len(local),
            }
            records.append(stage_records)

        # Convergence of the local estimates themselves as stencil width grows.
        local_consistency = {}
        for a_idx, (wa, _) in enumerate(WINDOWS[:-1]):
            wb = WINDOWS[a_idx+1][0]
            diffs = []
            for j in ids:
                va = _local_cheb_derivative(ns.x, Up, j, wa, WINDOWS[a_idx][1])
                vb = _local_cheb_derivative(ns.x, Up, j, wb, WINDOWS[a_idx+1][1])
                if va is not None and vb is not None:
                    diffs.append(va-vb)
            local_consistency[f"{wa}_vs_{wb}"] = _stats(diffs)

        stage_results.append({
            "stage_call": len(stage_results)+1,
            "stage": ("k1", "k2", "k3", "k4")[len(stage_results) % 4],
            "step": len(stage_results)//4+1,
            "all_probe_values_finite": bool(np.all(np.isfinite(spectral[ids]))),
            "nested_windows": records,
            "local_estimate_convergence": local_consistency,
        })
        return original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    _bind(ns, system_dynamic_RK=dynamic_probe)
    state = {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}
    t = float(ns.t_initial)
    steps = []
    for step in range(1, max_steps+1):
        dt = float(ns.dt0*np.sqrt(t))
        tn = t+dt
        start = len(stage_results)
        values = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                                state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {"U": uu, "R": rr, "M": mm, "e": ee, "A": aa, "G": gg}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step": step, "t_start": t, "t_end": tn,
                      "all_fields_finite": bool(finite),
                      "stages": stage_results[start:]})
        t = tn
        if not finite:
            break
    return {"N": n, "radial_order": "x[0]=outer radius; x[-1]=center",
            "matched_dt0": 1.e-3, "probe_count": len(ids), "steps": steps}


def test_nested_local_chebyshev_derivative_reconstruction():
    results = {str(n): _run(n, 3) for n in (1024, 2048, 4096)}
    print("NESTED_LOCAL_CHEBYSHEV_RECONSTRUCTION="+json.dumps(results, sort_keys=True))
    assert set(results) == {"1024", "2048", "4096"}
    assert all(len(results[str(n)]["steps"]) >= 1 for n in (1024, 2048, 4096))

