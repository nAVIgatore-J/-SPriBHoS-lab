"""Stage-resolved geometric closure and RK4 tangent consistency for G.

G is algebraic in the upstream solver:
G^2 = 1 + U^2 - 2 M/R (with M/R=0 at the center).
At each RK4 stage, derive G_t from the evolution RHS of U,R,M, then
compare the RK4-integrated G_t with the algebraically recomputed final G.
Diagnostic only: no feedback and no upstream edits.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N_VALUES = (1024, 2048, 4096)
DT0 = 6.25e-5
TARGET_TIME = 1.02


def _q(U, R, M):
    ratio = np.zeros_like(R, dtype=float)
    ratio[:-1] = M[:-1] / R[:-1]
    return 1.0 + U**2 - 2.0*ratio


def _gdot_from_rhs(U, R, M, G, Ut, Rt, Mt):
    mr = np.zeros_like(R, dtype=float)
    mtr = np.zeros_like(R, dtype=float)
    mrrt = np.zeros_like(R, dtype=float)
    mr[:-1] = M[:-1]/R[:-1]
    mtr[:-1] = Mt[:-1]/R[:-1]
    mrrt[:-1] = M[:-1]*Rt[:-1]/R[:-1]**2
    q_t = 2.0*U*Ut - 2.0*mtr + 2.0*mrrt
    return q_t/(2.0*G)


def _rel_l2(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(a)+np.linalg.norm(b), 1.e-300))


def _run(n):
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))

    original_dynamic = ns.system_dynamic_RK
    stage_gdots = []
    stage_closure = []

    def dynamic_probe(U, R, M, A, G, e, de, dR, dU):
        result = original_dynamic(U, R, M, A, G, e, de, dR, dU)
        Ut, Rt, Mt, et = [np.asarray(v, dtype=float) for v in result]
        Uv, Rv, Mv, Gv = [np.asarray(v, dtype=float) for v in (U, R, M, G)]
        q = _q(Uv, Rv, Mv)
        stage_closure.append(float(np.max(np.abs(Gv**2-q))))
        stage_gdots.append(_gdot_from_rhs(Uv, Rv, Mv, Gv, Ut, Rt, Mt))
        return result

    _bind(ns, system_dynamic_RK=dynamic_probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    steps = []

    while t < TARGET_TIME-1.e-14 and len(steps) < 500:
        dt = min(float(DT0*np.sqrt(t)), TARGET_TIME-t)
        tn = t+dt
        stage_gdots.clear()
        stage_closure.clear()
        G_before = state["G"].copy()
        vals = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                              state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, efrw = vals
        G_after = np.asarray(gg, dtype=float)
        if len(stage_gdots) != 4:
            raise AssertionError(f"Expected 4 RK stages, got {len(stage_gdots)}")
        G_rk = G_before + (dt/6.0)*(stage_gdots[0]+2*stage_gdots[1]+2*stage_gdots[2]+stage_gdots[3])
        q_after = _q(np.asarray(uu), np.asarray(rr), np.asarray(mm))
        closure = G_after**2-q_after
        tangent_error = G_after-G_rk
        finite = bool(all(np.all(np.isfinite(v)) for v in
                          (uu, rr, mm, ee, aa, G_after, G_rk, closure)))
        steps.append({
            "time": float(tn), "dt": float(dt), "fields_finite": finite,
            "stage_count": len(stage_gdots),
            "max_stage_algebraic_closure_abs": max(stage_closure),
            "post_step_algebraic_closure_abs": float(np.max(np.abs(closure))),
            "rk4_G_tangent_relative_l2": _rel_l2(G_after, G_rk),
            "rk4_G_tangent_linf": float(np.max(np.abs(tangent_error))),
            "q_min": float(np.min(q_after)),
        })
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": G_after}
        if not finite:
            break
        t = tn

    return {"N": n, "reached_time": float(t),
            "target_reached": bool(t >= TARGET_TIME-1.e-14),
            "all_fields_finite": bool(all(np.all(np.isfinite(v)) for v in state.values())),
            "steps": steps, "diagnostic_feedback": False,
            "upstream_solver_modified": False}


def test_geometric_G_closure_and_temporal_tangent():
    runs = [_run(n) for n in N_VALUES]
    summary = []
    for run in runs:
        ss = run["steps"]
        summary.append({
            "N": run["N"], "reached_time": run["reached_time"],
            "target_reached": run["target_reached"],
            "all_fields_finite": run["all_fields_finite"],
            "max_stage_algebraic_closure_abs": max(s["max_stage_algebraic_closure_abs"] for s in ss),
            "max_post_step_algebraic_closure_abs": max(s["post_step_algebraic_closure_abs"] for s in ss),
            "max_rk4_G_tangent_relative_l2": max(s["rk4_G_tangent_relative_l2"] for s in ss),
            "max_rk4_G_tangent_linf": max(s["rk4_G_tangent_linf"] for s in ss),
            "minimum_Q": min(s["q_min"] for s in ss),
            "selected_time_slices": [min(ss, key=lambda s: abs(s["time"]-v))
                                     for v in (1.005, 1.01, 1.015, 1.02)],
        })
    print("GEOMETRIC_G_CLOSURE="+json.dumps({"summary": summary, "runs": runs,
          "identity": "G^2 = 1 + U^2 - 2 M/R; G_t derived from U_t,R_t,M_t",
          "diagnostic_feedback": False, "upstream_solver_modified": False}, sort_keys=True))
    assert all(r["target_reached"] and r["all_fields_finite"] for r in runs)

