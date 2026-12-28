"""Matched-time spatial/temporal localization of the first kinematic distortion.

Runs the unchanged upstream equations at N=1024, 2048, 4096 and two
time-step sizes. Local nonuniform-grid derivatives are diagnostic only.
The test records the first RK stages and regional maxima to distinguish an
outer-edge-first signal from an interior-first signal.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

RESOLUTIONS = (1024, 2048, 4096)
DT0_VALUES = (1.0e-3, 5.0e-4)
TARGET_TIME = 1.0020004996252499


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _local_derivative(x, y):
    # Second-order nonuniform finite differences, independent of Chebyshev D.
    return np.gradient(np.asarray(y, dtype=float), np.asarray(x, dtype=float),
                       edge_order=2)


def _regions(n):
    return {
        "outer_0_2": np.arange(0, min(3, n)),
        "outer_3_8": np.arange(3, min(9, n)),
        "outer_9_20": np.arange(9, min(21, n)),
        "outer_21_80": np.arange(21, min(81, n)),
        "interior": np.arange(81, max(82, n-80)),
        "center_80": np.arange(max(0, n-80), n),
    }


def _regional_summary(values, x, radius_gradient, regions):
    result = {}
    abs_values = np.abs(np.asarray(values, dtype=float))
    for name, idx in regions.items():
        if len(idx) == 0:
            continue
        valid = idx[np.isfinite(abs_values[idx])]
        if len(valid) == 0:
            result[name] = {"max_abs": None, "index": None,
                            "x": None, "min_abs_Rprime": None}
            continue
        imax = int(valid[np.argmax(abs_values[valid])])
        rvalid = idx[np.isfinite(radius_gradient[idx])]
        result[name] = {
            "max_abs": _finite(abs_values[imax]),
            "index": imax,
            "x": _finite(x[imax]),
            "min_abs_Rprime": (_finite(np.min(np.abs(radius_gradient[rvalid])))
                               if len(rvalid) else None),
        }
    return result


def _run(n_cheb, dt0):
    ns = load_solver_definitions(n_cheb=n_cheb, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm)

    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    _bind(ns, x=x, D=D, vector_ones=np.ones(n_cheb+1, dtype=float))
    regions = _regions(n_cheb+1)
    e_initial = np.asarray(e, dtype=float).copy()
    initial_v = _local_derivative(x, u)/_local_derivative(x, r)

    original = ns.system_dynamic_RK
    records = []
    calls = 0

    def probe(U, R, M, A, G, density, density_gradient,
              radius_gradient, velocity_gradient):
        nonlocal calls
        calls += 1
        U, R, M, A, G, density = [
            np.asarray(v, dtype=float)
            for v in (U, R, M, A, G, density)
        ]
        ur = _local_derivative(x, U)
        rr = _local_derivative(x, R)
        er = _local_derivative(x, density)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            v = ur/rr
            ur_over_r = U/R
            ur_over_r[-1] = v[-1]
            B = 2.0*ur_over_r + v
            bprime = _local_derivative(x, B)
            grad_term = (ns.w/(1.0+ns.w))*(
                er*G**2/(density*rr))
            delta_v = v-initial_v
            delta_e = density/e_initial-1.0

        records.append({
            "step": (calls-1)//4+1,
            "stage": ("k1", "k2", "k3", "k4")[(calls-1)%4],
            "V_distortion": _regional_summary(delta_v, x, rr, regions),
            "relative_density_distortion": _regional_summary(delta_e, x, rr, regions),
            "Bprime": _regional_summary(bprime, x, rr, regions),
            "density_gradient_rhs_term": _regional_summary(grad_term, x, rr, regions),
            "outer_samples": {
                str(i): {
                    "V_local": _finite(v[i]),
                    "delta_V": _finite(delta_v[i]),
                    "relative_delta_e": _finite(delta_e[i]),
                    "Bprime_local": _finite(bprime[i]),
                    "density_gradient_term_local": _finite(grad_term[i]),
                    "abs_Rprime_local": _finite(abs(rr[i])),
                }
                for i in (0, 1, 2, 4, 8, 12, 20) if i < len(x)
            },
        })
        return original(U, R, M, A, G, density, density_gradient,
                        radius_gradient, velocity_gradient)

    _bind(ns, system_dynamic_RK=probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    steps = []
    while t < TARGET_TIME-1.0e-15:
        dt = min(float(dt0*np.sqrt(t)), TARGET_TIME-t)
        tn = t+dt
        out = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                             state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = out
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        finite = all(np.all(np.isfinite(vv)) for vv in state.values())
        steps.append({"step": len(steps)+1, "time": float(tn),
                      "dt": float(dt), "finite": bool(finite)})
        t = tn
        if not finite:
            break
    return {"N": n_cheb, "dt0": dt0, "steps": steps,
            "stage_records": records}


def test_spatial_origin_localization_multiresolution():
    runs = {}
    for n in RESOLUTIONS:
        for dt0 in DT0_VALUES:
            key = f"N{n}_dt{dt0:.1e}"
            runs[key] = _run(n, dt0)

    result = {
        "target_time": TARGET_TIME,
        "runs": runs,
        "local_derivative": "second-order nonuniform-grid finite difference; independent of Chebyshev differentiation matrix",
        "regions": ["outer_0_2", "outer_3_8", "outer_9_20",
                    "outer_21_80", "interior", "center_80"],
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }
    print("SPATIAL_ORIGIN_LOCALIZATION_MULT_RES="+json.dumps(result, sort_keys=True))
    for run in runs.values():
        assert run["steps"] and all(step["finite"] for step in run["steps"])
        assert len(run["stage_records"]) == 4*len(run["steps"])
    assert all(run["steps"][-1]["time"] == TARGET_TIME for run in runs.values())
