"""Matched-time resolution study of the early central density instability.

Runs the unmodified upstream equations at N=1024, 2048 and 4096 with
identical physical initial data and dt0. Records the first invalid step and
compares density profiles at matched completed steps. Diagnostic only.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _run_resolution(n, max_steps=8):
    ns = load_solver_definitions(n_cheb=n, dt0=1.0e-3)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=np.float64))

    calls = []
    original = ns.system_dynamic_RK

    def probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        ep = np.asarray(ep)
        grad = np.asarray(devep)
        finite = np.isfinite(ep) & np.isfinite(grad)
        calls.append({
            "rk_call": len(calls)+1,
            "all_finite": bool(np.all(finite)),
            "rho_min": float(np.min(ep[finite])) if np.any(finite) else None,
            "grad_abs_max": float(np.max(np.abs(grad[finite]))) if np.any(finite) else None,
            "center_rho": float(ep[-1]) if np.isfinite(ep[-1]) else None,
            "near_center_grad": float(grad[-2]) if np.isfinite(grad[-2]) else None,
        })
        return original(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    _bind(ns, system_dynamic_RK=probe)
    t = float(ns.t_initial)
    state = {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}
    snapshots = {}
    first_invalid = None
    for step in range(1, max_steps+1):
        dt = ns.dt0*np.sqrt(t)
        t_next = t + dt
        vals = ns.computation(dt, t_next, state["R"], state["M"],
                             state["e"], state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = vals
        state = {"U": uu, "R": rr, "M": mm, "e": ee, "A": aa, "G": gg}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        if not finite:
            first_invalid = {"step": step, "time": float(t_next),
                             "rho_finite_count": int(np.isfinite(ee).sum()),
                             "rho_min_finite": float(np.min(ee[np.isfinite(ee)]))
                             if np.any(np.isfinite(ee)) else None}
            break
        t = t_next
        if step in (4, 5, 6, 7, 8):
            order = np.argsort(ns.x)
            snapshots[step] = {
                "time": float(t),
                "x": np.asarray(ns.x[order], dtype=float).tolist(),
                "rho": np.asarray(ee[order], dtype=float).tolist(),
                "rho_min": float(np.min(ee)),
                "center_rho": float(ee[-1]),
            }
    return {"N": n, "first_invalid": first_invalid,
            "completed_steps": max(snapshots.keys(), default=0),
            "snapshots": snapshots, "rk_calls": calls}


def test_matched_time_resolution_study_central_density():
    results = [_run_resolution(n) for n in (1024, 2048, 4096)]
    common_steps = sorted(set.intersection(
        *(set(int(k) for k in r["snapshots"]) for r in results)))
    comparisons = []
    radii = np.array([0.0, 0.0001, 0.0004, 0.001, 0.002, 0.005, 0.01, 0.02])
    for step in common_steps:
        profiles = {}
        for result in results:
            snap = result["snapshots"][step]
            profiles[result["N"]] = np.interp(
                radii, np.asarray(snap["x"]), np.asarray(snap["rho"]))
        ref = profiles[4096]
        comparisons.append({
            "step": step,
            "time": results[-1]["snapshots"][step]["time"],
            "radii": radii.tolist(),
            "rho_by_N": {str(n): profiles[n].tolist() for n in profiles},
            "Linf_1024_vs_4096": float(np.max(np.abs(profiles[1024]-ref))),
            "Linf_2048_vs_4096": float(np.max(np.abs(profiles[2048]-ref))),
        })
    payload = {
        "resolutions": [{"N": r["N"], "first_invalid": r["first_invalid"],
                         "completed_steps": r["completed_steps"],
                         "rk_calls": r["rk_calls"]} for r in results],
        "matched_profile_comparisons": comparisons,
        "reference_warning": "N=4096 is not assumed to be continuum truth",
    }
    print("MATCHED_RESOLUTION_CENTRAL_DENSITY=" + json.dumps(payload, sort_keys=True))
    assert len(results) == 3
