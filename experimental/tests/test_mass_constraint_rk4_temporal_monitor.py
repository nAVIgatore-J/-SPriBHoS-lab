"""Stage-by-stage Misner-Sharp mass constraint monitoring through t=1.02.

The diagnostic evaluates M_r = 4*pi*e*R^2*R_r at every RK4 dynamic
stage and after every completed step. It does not feed back into the solver.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind
from experimental.tests.test_spatial_resolution_convergence_102 import (
    N_VALUES, DT0, TARGET_TIME,
)


def _constraint_record(x, D, M, R, e, Rp=None, label=None, time=None):
    M = np.asarray(M, dtype=float)
    R = np.asarray(R, dtype=float)
    e = np.asarray(e, dtype=float)
    Mp = np.asarray(D) @ M
    if Rp is None:
        Rp = np.asarray(D) @ R
    else:
        Rp = np.asarray(Rp, dtype=float)
    rhs = 4.0*np.pi*e*R**2*Rp
    residual = Mp-rhs
    scale = np.maximum(np.abs(Mp)+np.abs(rhs), 1.e-30)
    rel = np.abs(residual)/scale
    # The exact center is excluded only from pointwise relative metrics.
    rel[-1] = 0.0
    imax = int(np.argmax(rel))
    return {
        "label": label, "time": float(time) if time is not None else None,
        "relative_l2": float(np.linalg.norm(residual)/
            max(np.linalg.norm(Mp)+np.linalg.norm(rhs),1.e-300)),
        "relative_linf": float(np.max(rel)),
        "max_relative_index": imax, "max_relative_radius": float(x[imax]),
        "absolute_linf": float(np.max(np.abs(residual))),
        "max_absolute_radius": float(x[int(np.argmax(np.abs(residual)))]),
        "Mp_at_max_relative": float(Mp[imax]),
        "rhs_at_max_relative": float(rhs[imax]),
        "residual_at_max_relative": float(residual[imax]),
        "all_finite": bool(np.all(np.isfinite(residual)) and
                           np.all(np.isfinite(rhs))),
    }


def _run_with_stage_monitor(n):
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))
    original_dynamic = ns.system_dynamic_RK
    stage_records = []
    calls = {"dynamic": 0}

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        calls["dynamic"] += 1
        rec = _constraint_record(
            x, D, Mp, Rp, ep, Rp=devRp,
            label="RK_dynamic_stage_"+str(calls["dynamic"]), time=None)
        rec["dynamic_call"] = calls["dynamic"]
        stage_records.append(rec)
        return original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    _bind(ns, system_dynamic_RK=dynamic_probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    steps = []
    first_bad = None
    while t < TARGET_TIME-1.e-14 and len(steps) < 500:
        dt = min(float(DT0*np.sqrt(t)), TARGET_TIME-t)
        tn = t+dt
        before = len(stage_records)
        vals = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                              state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = vals
        state = {"U":np.asarray(uu), "R":np.asarray(rr), "M":np.asarray(mm),
                 "e":np.asarray(ee), "A":np.asarray(aa), "G":np.asarray(gg)}
        stages = stage_records[before:]
        post = _constraint_record(x,D,state["M"],state["R"],state["e"],
                                  label="post_step",time=tn)
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({
            "step":len(steps)+1,"time":tn,"dt":dt,
            "rk_stage_count":len(stages),"stages":stages,"post_step":post,
            "terminal_fields_finite":bool(finite),
        })
        if first_bad is None:
            bad = [z for z in stages+[post] if not z["all_finite"]]
            if bad:
                first_bad = {"step":len(steps),"time":tn,"record":bad[0]}
        t=tn
        if not finite:
            break
    return {
        "N":n,"target_time":TARGET_TIME,"reached_time":t,
        "target_reached":bool(t>=TARGET_TIME-1.e-14),
        "steps":len(steps),
        "all_terminal_fields_finite":bool(all(np.all(np.isfinite(v)) for v in state.values())),
        "first_nonfinite_constraint_record":first_bad,
        "step_records":steps,
        "diagnostic_feedback":False,"upstream_solver_modified":False,
    }


def test_mass_constraint_through_all_rk_stages_to_102():
    runs=[_run_with_stage_monitor(n) for n in N_VALUES]
    summary=[]
    for run in runs:
        records=[z for step in run["step_records"]
                 for z in step["stages"]+[step["post_step"]]]
        finite=[z for z in records if z["all_finite"]]
        summary.append({
            "N":run["N"],"target_reached":run["target_reached"],
            "steps":run["steps"],"all_terminal_fields_finite":run["all_terminal_fields_finite"],
            "records":len(records),
            "max_relative_l2":max(z["relative_l2"] for z in finite),
            "max_relative_linf":max(z["relative_linf"] for z in finite),
            "max_absolute_linf":max(z["absolute_linf"] for z in finite),
            "worst_relative_record":max(finite,key=lambda z:z["relative_linf"]),
            "worst_l2_record":max(finite,key=lambda z:z["relative_l2"]),
            "worst_absolute_record":max(finite,key=lambda z:z["absolute_linf"]),
            "first_nonfinite":run["first_nonfinite_constraint_record"],
        })
    print("MASS_CONSTRAINT_RK4_TEMPORAL_MONITOR="+json.dumps({
        "runs":summary,"diagnostic_feedback":False,"upstream_solver_modified":False
    },sort_keys=True))
    assert all(r["target_reached"] and r["all_terminal_fields_finite"] for r in runs)
