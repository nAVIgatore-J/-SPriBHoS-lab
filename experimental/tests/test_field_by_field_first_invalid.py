"""Field-by-field diagnosis of the first invalid state at N=4096.

Records finiteness of every returned field separately, including positive
density profiles even if A or G has already become invalid. No upstream edits.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _initial(n):
    ns = load_solver_definitions(n_cheb=n, dt0=1.e-3)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=np.float64))
    return ns, {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}


def _stats(a):
    a = np.asarray(a)
    finite = np.isfinite(a)
    return {
        "finite_count": int(finite.sum()),
        "size": int(a.size),
        "min_finite": float(np.min(a[finite])) if finite.any() else None,
        "max_finite": float(np.max(a[finite])) if finite.any() else None,
        "nonfinite_indices": np.flatnonzero(~finite)[:12].tolist(),
        "center": float(a[-1]) if np.isfinite(a[-1]) else None,
    }


def _run(n, steps=8):
    ns, state = _initial(n)
    records = []
    t = float(ns.t_initial)
    for step in range(1, steps+1):
        dt = ns.dt0*np.sqrt(t)
        t_next = t + dt
        vals = ns.computation(dt, t_next, state["R"], state["M"],
                              state["e"], state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = vals
        state = {"U": uu, "R": rr, "M": mm, "e": ee, "A": aa, "G": gg}
        rec = {"step": step, "time": float(t_next),
               "fields": {k: _stats(v) for k,v in state.items()}}
        records.append(rec)
        if not all(np.all(np.isfinite(v)) for v in state.values()):
            break
        t = t_next
    return {"N": n, "steps": records}


def test_field_by_field_first_invalid_state():
    result = [_run(n) for n in (1024, 2048, 4096)]
    print("FIELD_BY_FIELD_FIRST_INVALID=" + json.dumps(result, sort_keys=True))
    assert len(result) == 3
