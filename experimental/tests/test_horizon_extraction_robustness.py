"""Audit apparent-horizon extraction on analytic and evolved solver profiles.

The upstream solver is not modified. The analytic case validates the root and
mass interpolation pipeline; the evolved cases check whether the early,
matched-time profiles already produce a threshold crossing or a spurious AH.
No diagnostic feeds back into the evolution.
"""
import json
import numpy as np
from scipy import interpolate

from experimental.solver_loader import load_solver_definitions


TARGET_TIME = 1.0020004996252499
CASES = (
    (1024, 1.0e-3, 2),
    (2048, 1.0e-3, 2),
    (4096, 1.0e-3, 2),
    (1024, 5.0e-4, 4),
    (2048, 5.0e-4, 4),
    (4096, 5.0e-4, 4),
)


def _ascending(x, y):
    order = np.argsort(np.asarray(x))
    return np.asarray(x, float)[order], np.asarray(y, float)[order]


def _crossings(x, q):
    xa, qa = _ascending(x, q)
    indices = np.flatnonzero((qa[:-1] - 1.0) * (qa[1:] - 1.0) <= 0.0)
    return [(float(xa[i]), float(xa[i + 1])) for i in indices
            if qa[i] != qa[i + 1]]


def _root_and_mass(ns, x, q, mass, bracket):
    lo, hi = bracket
    root = float(ns.search_horizon(q, x, lo, hi))
    q_interp = interpolate.interp1d(x, q, kind="cubic")
    m_interp = interpolate.interp1d(x, mass, kind="cubic")
    residual = float(q_interp(root) - 1.0)
    return {"bracket": [lo, hi], "root_cubic": root,
            "root_residual_cubic": residual,
            "mass_cubic": float(m_interp(root))}


def _analytic_pipeline_case(n):
    ns = load_solver_definitions(n_cheb=n)
    x = np.asarray(ns.x, float)
    # A regular, monotone profile with one exact apparent horizon at r_h.
    r_h = 0.37 * float(np.max(x))
    q = np.zeros_like(x)
    positive = x > 0.0
    q[positive] = (x[positive] / r_h) ** 2
    mass = 0.5 * x * q
    mass[-1] = 0.0
    brackets = _crossings(x, q)
    assert len(brackets) == 1
    found = _root_and_mass(ns, x, q, mass, brackets[0])
    found.update({"N": n, "root_exact": r_h, "mass_exact": 0.5*r_h,
                  "root_abs_error": abs(found["root_cubic"]-r_h),
                  "mass_abs_error": abs(found["mass_cubic"]-0.5*r_h)})
    return found


def _evolved_case(n, dt0, nsteps):
    ns = load_solver_definitions(n_cheb=n, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)

    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    for _ in range(nsteps):
        dt = min(float(dt0*np.sqrt(t)), TARGET_TIME-t)
        tn = t + dt
        out = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                             state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, efrw = out
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        t = tn
    finite = all(np.all(np.isfinite(v)) for v in state.values())
    assert finite
    q_compact = np.asarray(ns.compact_function(state["M"], state["R"], efrw))
    q_full = np.asarray(ns.compact_full(state["M"], state["R"], efrw))
    peak = int(np.argmax(q_compact))
    brackets = _crossings(ns.x, q_full)
    roots = [_root_and_mass(ns, np.asarray(ns.x), q_full, state["M"], b)
             for b in brackets]
    return {
        "N": n, "dt0": dt0, "steps": nsteps, "time": t, "finite": finite,
        "Cmax": float(q_compact[peak]), "Cmax_location": float(ns.x[peak]),
        "crosses_1p01": bool(q_compact[peak] > 1.01),
        "crosses_1p2": bool(q_compact[peak] > 1.2),
        "max_2M_over_R": float(np.max(q_full)),
        "max_2M_over_R_location": float(ns.x[int(np.argmax(q_full))]),
        "AH_bracket_count": len(brackets), "AH_roots": roots,
        "diagnostic_feedback": False,
    }


def test_analytic_horizon_root_and_mass_interpolation_converge():
    results = [_analytic_pipeline_case(n) for n in (128, 256, 512, 1024, 2048)]
    errors = [item["root_abs_error"] for item in results]
    mass_errors = [item["mass_abs_error"] for item in results]
    assert errors[-1] < errors[0]
    assert mass_errors[-1] < mass_errors[0]
    print("ANALYTIC_HORIZON_PIPELINE=" + json.dumps(results, sort_keys=True))


def test_evolved_profiles_horizon_criterion_matched_time():
    results = [_evolved_case(n, dt0, steps) for n, dt0, steps in CASES]
    times = [row["time"] for row in results]
    assert max(times)-min(times) < 1.0e-12
    assert all(row["finite"] for row in results)
    print("EVOLVED_HORIZON_ROBUSTNESS=" + json.dumps({
        "target_time": TARGET_TIME,
        "time_spread": max(times)-min(times),
        "cases": results,
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }, sort_keys=True))
