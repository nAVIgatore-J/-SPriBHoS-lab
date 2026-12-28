"""Audit apparent-horizon extraction on analytic and evolved solver profiles.

The upstream solver is not modified. The analytic case validates the root and
mass interpolation pipeline; evolved cases reproduce the exact bracket used
by the upstream trigger rather than treating every domain-wide crossing as
the selected black-hole horizon.
"""
import json
import numpy as np
from scipy import interpolate

from experimental.solver_loader import load_solver_definitions


TARGET_TIME = 1.0020004996252499
CASES = (
    (1024, 1.0e-3, 2), (2048, 1.0e-3, 2), (4096, 1.0e-3, 2),
    (1024, 5.0e-4, 4), (2048, 5.0e-4, 4), (4096, 5.0e-4, 4),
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
    lo, hi = sorted(map(float, bracket))
    root = float(ns.search_horizon(q, x, lo, hi))
    q_interp = interpolate.interp1d(x, q, kind="cubic")
    m_interp = interpolate.interp1d(x, mass, kind="cubic")
    return {"bracket": [lo, hi], "root_cubic": root,
            "root_residual_cubic": float(q_interp(root)-1.0),
            "mass_cubic": float(m_interp(root))}


def _analytic_pipeline_case(n):
    ns = load_solver_definitions(n_cheb=n)
    x = np.asarray(ns.x, float)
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
    assert all(np.all(np.isfinite(v)) for v in state.values())

    x = np.asarray(ns.x, float)
    c_compact = np.asarray(ns.compact_function(state["M"], state["R"], efrw))
    c_full = np.asarray(ns.compact_full(state["M"], state["R"], efrw))
    peak = int(np.argmax(c_compact))

    # This is the exact interval supplied by upstream search() to search_horizon.
    ac = float(x[peak])
    bc = float(ac + ns.rmww/2.0)
    q_interp = interpolate.interp1d(x, c_full-1.0, kind="cubic")
    f_ac, f_bc = float(q_interp(ac)), float(q_interp(bc))
    bracketed = (f_ac == 0.0 or f_bc == 0.0 or f_ac*f_bc < 0.0)
    selected = None
    if bracketed:
        selected = _root_and_mass(ns, x, c_full, state["M"], (ac, bc))

    domain_brackets = _crossings(x, c_full)
    domain_roots = [_root_and_mass(ns, x, c_full, state["M"], b)
                    for b in domain_brackets]
    return {
        "N": n, "dt0": dt0, "steps": nsteps, "time": t,
        "Cmax": float(c_compact[peak]), "Cmax_location": ac,
        "crosses_1p01": bool(c_compact[peak] > 1.01),
        "crosses_1p2": bool(c_compact[peak] > 1.2),
        "max_2M_over_R": float(np.max(c_full)),
        "max_2M_over_R_location": float(x[int(np.argmax(c_full))]),
        "upstream_search_interval": [ac, bc],
        "upstream_bracket_endpoint_values_2M_over_R_minus_1": [f_ac, f_bc],
        "upstream_interval_bracketed": bool(bracketed),
        "upstream_selected_horizon": selected,
        "domain_wide_crossing_count_not_equivalent_to_upstream_selection": len(domain_brackets),
        "domain_wide_roots_diagnostic_only": domain_roots,
        "diagnostic_feedback": False,
    }


def test_analytic_horizon_root_and_mass_interpolation():
    results = [_analytic_pipeline_case(n) for n in (128, 256, 512, 1024, 2048)]
    assert all(item["root_abs_error"] < 1.0e-10 for item in results)
    assert all(item["mass_abs_error"] < 1.0e-8 for item in results)
    print("ANALYTIC_HORIZON_PIPELINE=" + json.dumps(results, sort_keys=True))


def test_evolved_profiles_horizon_criterion_matched_time():
    results = [_evolved_case(n, dt0, steps) for n, dt0, steps in CASES]
    times = [row["time"] for row in results]
    assert max(times)-min(times) < 1.0e-12
    print("EVOLVED_HORIZON_ROBUSTNESS=" + json.dumps({
        "target_time": TARGET_TIME, "time_spread": max(times)-min(times),
        "cases": results, "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }, sort_keys=True))
