"""Locate the first non-finite RK4 stage at N=2048 for two timesteps.

The probe records the first bad field, stage call, radial indices and the
static radicand/density diagnostics. It does not alter the upstream solver
or feed diagnostics back into the evolution.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _array_stats(values, x):
    a = np.asarray(values, dtype=float)
    finite = np.isfinite(a)
    bad = np.flatnonzero(~finite)
    valid = np.flatnonzero(finite)
    order = valid[np.argsort(np.abs(a[valid]))[::-1][:6]] if valid.size else []
    return {
        "size": int(a.size), "finite": int(finite.sum()),
        "nan": int(np.isnan(a).sum()), "posinf": int(np.isposinf(a).sum()),
        "neginf": int(np.isneginf(a).sum()),
        "min_finite": float(np.min(a[finite])) if finite.any() else None,
        "max_finite": float(np.max(a[finite])) if finite.any() else None,
        "first_bad_indices": bad[:12].tolist(),
        "largest_abs_finite": [
            {"i": int(i), "r": float(x[i]), "value": float(a[i])}
            for i in order
        ],
    }


def _run(dt0, target_time=None, max_steps=24):
    n = 2048
    ns = load_solver_definitions(n_cheb=n, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0 / 3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp * kb, amp * kbd, ns.rmww
    )
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n + 1, dtype=float))

    original_static = ns.system_static
    original_dynamic = ns.system_dynamic_RK
    events = []
    static_call = [0]
    dynamic_call = [0]

    def static_probe(epc, Mpc, Rpc, Upc, e_FRWc):
        static_call[0] += 1
        rho = np.asarray(epc, dtype=float)
        mass_ratio = np.divide(Mpc, Rpc, out=np.zeros_like(Mpc, dtype=float),
                               where=np.asarray(Rpc) != 0)
        q = 1.0 + np.asarray(Upc)**2 - 2.0 * mass_ratio
        events.append({
            "kind": "static", "call": static_call[0],
            "rho": _array_stats(rho, x),
            "rho_nonpositive_indices": np.flatnonzero(rho <= 0)[:20].tolist(),
            "eFRW_over_e": _array_stats(np.divide(e_FRWc, rho), x),
            "Q": _array_stats(q, x),
            "Q_nonpositive_indices": np.flatnonzero(q <= 0)[:20].tolist(),
        })
        return original_static(epc, Mpc, Rpc, Upc, e_FRWc)

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        dynamic_call[0] += 1
        ratio = np.divide(devep * Gp**2, ep * devRp,
                          out=np.full_like(np.asarray(ep, dtype=float), np.nan),
                          where=(np.asarray(ep) * np.asarray(devRp)) != 0)
        result = original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)
        events.append({
            "kind": "dynamic", "call": dynamic_call[0],
            "rho": _array_stats(ep, x),
            "dev_rho": _array_stats(devep, x),
            "dev_R": _array_stats(devRp, x),
            "dev_R_small_indices": np.flatnonzero(np.abs(devRp) < 1.e-10)[:20].tolist(),
            "density_gradient_ratio": _array_stats(ratio, x),
            "rhs": {name: _array_stats(value, x)
                    for name, value in zip(("Ut", "Rt", "Mt", "et"), result)},
        })
        return result

    _bind(ns, system_static=static_probe, system_dynamic_RK=dynamic_probe)
    t = float(ns.t_initial)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    steps = []
    for step in range(1, max_steps + 1):
        dt = float(dt0 * np.sqrt(t))
        if target_time is not None:
            dt = min(dt, float(target_time - t))
        tn = t + dt
        event_start = len(events)
        values = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                                state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        finite = {name: bool(np.all(np.isfinite(value)))
                  for name, value in state.items()}
        steps.append({
            "step": step, "time": float(tn), "dt": dt,
            "fields_finite": finite,
            "final_fields": {name: _array_stats(value, x)
                             for name, value in state.items()},
            "events": events[event_start:],
        })
        t = tn
        if not all(finite.values()):
            break
    return {"N": n, "dt0": float(dt0), "reached_time": t,
            "target_time": float(target_time) if target_time is not None else None,
            "target_reached": bool(target_time is not None and t >= target_time - 1.e-14),
            "terminal_fields_finite": bool(all(steps[-1]["fields_finite"].values())) if steps else False,
            "steps": steps, "diagnostic_feedback": False,
            "upstream_solver_modified": False}


def test_n2048_first_nonfinite_stage_localization():
    coarse = _run(1.0e-3)
    # Compare the half-step run at the exact physical time where the coarse
    # run first loses finiteness. The last fine step is shortened if needed.
    fine = _run(5.0e-4, target_time=coarse["reached_time"])
    results = [coarse, fine]
    print("N2048_FIRST_NONFINITE_STAGE=" + json.dumps(results, sort_keys=True))
    assert coarse["steps"] and fine["steps"]
    assert not coarse["terminal_fields_finite"]
    # The finer run may remain regular to the matched target or fail earlier;
    # either is a valid diagnostic outcome, not a test assertion failure.
    assert fine["target_reached"] or not fine["terminal_fields_finite"]
