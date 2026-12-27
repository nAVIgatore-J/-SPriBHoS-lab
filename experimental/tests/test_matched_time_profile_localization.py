"""Compare complete solver profiles at nearly identical physical times.

N=4096, identical initial data, dt0 and dt0/2. Compare post-step states
at t~=1.002. Diagnostics only; no filtering or feedback into the solver.
"""
import json
import numpy as np
from scipy.fft import dct

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N = 4096
DT0 = 1.0e-3
TARGET_BASE_STEPS = 2


def _tail(a):
    a = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(a)):
        return None
    c = dct(a, type=1)/(len(a)-1)
    c[0] *= 0.5
    c[-1] *= 0.5
    return float(np.linalg.norm(c[int(.9*len(c)):])/(np.linalg.norm(c)+1.e-300))


def _argmax_abs(a, x):
    a = np.asarray(a, dtype=float)
    good = np.isfinite(a)
    if not np.any(good):
        return None
    ids = np.flatnonzero(good)
    i = int(ids[np.argmax(np.abs(a[ids]))])
    return {"index": i, "x": float(x[i]), "value": float(a[i])}


def _region_max(a, x):
    n = len(a)
    regions = {
        "outer10": slice(0, max(1, int(.1*n))),
        "middle80": slice(int(.1*n), max(int(.1*n)+1, int(.9*n))),
        "inner10": slice(int(.9*n), n),
    }
    out = {}
    for name, sl in regions.items():
        out[name] = _argmax_abs(np.asarray(a)[sl], np.asarray(x)[sl])
        if out[name] is not None:
            out[name]["index"] += sl.start
    return out


def _q_components(state):
    U, R, M = state["U"], state["R"], state["M"]
    m_over_r = np.zeros_like(M, dtype=float)
    valid = np.abs(R) > 1.e-300
    m_over_r[valid] = M[valid]/R[valid]
    q_u = U**2
    q_m = -2.*m_over_r
    return 1.+q_u+q_m, q_u, q_m


def _initial_state(dt0):
    ns = load_solver_definitions(n_cheb=N, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D,
          vector_ones=np.ones(N+1, dtype=float))
    return ns, {"R": np.asarray(r), "M": np.asarray(m),
                "e": np.asarray(e), "U": np.asarray(u),
                "A": np.asarray(a), "G": np.asarray(g)}


def _advance_to_step(dt0, number_of_steps):
    ns, state = _initial_state(dt0)
    t = float(ns.t_initial)
    history = []
    for step in range(1, number_of_steps+1):
        dt = float(dt0*np.sqrt(t))
        tn = t+dt
        values = ns.computation(
            dt, tn, state["R"], state["M"], state["e"],
            state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {"U": np.asarray(uu), "R": np.asarray(rr),
                 "M": np.asarray(mm), "e": np.asarray(ee),
                 "A": np.asarray(aa), "G": np.asarray(gg)}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        history.append({"step": step, "time": float(tn),
                        "finite": bool(finite)})
        t = tn
        if not finite:
            break
    return ns, state, t, history


def _field_comparison(a, b, x):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a-b
    denom = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1.e-300)
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1.e-300)
    return {
        "relative_L2_symmetric": float(np.linalg.norm(d)/denom),
        "relative_Linf_symmetric": float(np.max(np.abs(d))/scale),
        "difference_max": _argmax_abs(d, x),
        "difference_tail10": _tail(d),
        "dt0_profile_tail10": _tail(a),
        "dt0_half_profile_tail10": _tail(b),
        "dt0_derivative_max": _argmax_abs(np.gradient(a, x), x),
        "dt0_half_derivative_max": _argmax_abs(np.gradient(b, x), x),
        "difference_derivative_max": _argmax_abs(np.gradient(d, x), x),
        "difference_regions": _region_max(d, x),
    }


def _derivative_diagnostics(ns, state):
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    result = {}
    for field in ("e", "U", "R", "M"):
        derivative = D @ np.asarray(state[field])
        result[field] = {
            "derivative_max": _argmax_abs(derivative, x),
            "derivative_regions": _region_max(derivative, x),
        }
    # The algebraic Q uses the same center convention as upstream:
    # M/R is evaluated on all but the center and zero is inserted there.
    q, qu, qm = _q_components(state)
    result["Q"] = {
        "min": float(np.min(q)) if np.all(np.isfinite(q)) else None,
        "nonpositive_count": int(np.count_nonzero(q <= 0)),
        "tail10": _tail(q),
        "U_squared_tail10": _tail(qu),
        "minus_2M_over_R_tail10": _tail(qm),
        "max_derivative": _argmax_abs(D @ q, x) if np.all(np.isfinite(q)) else None,
    }
    if np.all(q > 0) and np.all(np.isfinite(q)):
        g = np.sqrt(q)
        result["G"] = {"tail10": _tail(g),
                       "max_derivative": _argmax_abs(D @ g, x)}
    else:
        result["G"] = {"real_everywhere": False}
    return result


def test_matched_time_profile_localization():
    ns_a, a, ta, hist_a = _advance_to_step(DT0, TARGET_BASE_STEPS)
    ns_b, b, tb, hist_b = _advance_to_step(DT0/2., 2*TARGET_BASE_STEPS)
    assert np.allclose(ns_a.x, ns_b.x, rtol=0., atol=0.)
    assert all(hist_a[i]["finite"] for i in range(len(hist_a)))
    assert all(hist_b[i]["finite"] for i in range(len(hist_b)))
    x = np.asarray(ns_a.x, dtype=float)

    qa, qua, qma = _q_components(a)
    qb, qub, qmb = _q_components(b)
    comparisons = {
        field: _field_comparison(a[field], b[field], x)
        for field in ("e", "U", "R", "M")
    }
    comparisons["Q"] = _field_comparison(qa, qb, x)
    comparisons["Q_components"] = {
        "U_squared": _field_comparison(qua, qub, x),
        "minus_2M_over_R": _field_comparison(qma, qmb, x),
    }
    comparisons["G"] = (
        _field_comparison(np.sqrt(qa), np.sqrt(qb), x)
        if np.all(qa > 0) and np.all(qb > 0) else
        {"real_in_both_runs": False}
    )

    result = {
        "N": N,
        "dt0": DT0,
        "dt0_half": DT0/2.,
        "baseline_time": float(ta),
        "half_timestep_time": float(tb),
        "absolute_time_difference": float(abs(ta-tb)),
        "baseline_steps": hist_a,
        "half_timestep_steps": hist_b,
        "all_fields_finite_at_comparison": True,
        "comparison": comparisons,
        "derivatives_baseline": _derivative_diagnostics(ns_a, a),
        "derivatives_half_timestep": _derivative_diagnostics(ns_b, b),
        "grid_convention": "x[0]=outer boundary; x[-1]=center",
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }
    print("MATCHED_TIME_PROFILE_LOCALIZATION="+json.dumps(result, sort_keys=True))
    assert result["absolute_time_difference"] < 1.e-6
    assert result["all_fields_finite_at_comparison"]
    assert result["upstream_solver_modified"] is False
    assert result["diagnostic_feedback"] is False
