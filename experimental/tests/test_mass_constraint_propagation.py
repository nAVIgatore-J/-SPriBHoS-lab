"""Constraint-propagation identity for the radial Misner-Sharp mass constraint.

For C = D(M) - 4*pi*e*R**2*D(R), the continuum time derivative implied
by the evolution equations is evaluated at every RK4 stage:
C_t = D(M_t) - 4*pi*(e_t*R**2*R_r + 2*e*R*R_t*R_r + e*R**2*D(R_t)).
The test records the identity residual and compares it with the actual
finite-step change of C. Diagnostic only; no feedback/upstream edits.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N_VALUES = (1024, 2048, 4096)
DT0 = 6.25e-5
TARGET_TIME = 1.02


def _norm_metrics(residual, *terms):
    residual = np.asarray(residual, dtype=float)
    denom = max(sum(float(np.linalg.norm(v)) for v in terms), 1.e-300)
    scale = np.zeros_like(residual)
    for v in terms:
        scale += np.abs(np.asarray(v, dtype=float))
    floor = max(float(np.max(scale))*1.e-10, 1.e-30)
    point = np.abs(residual)/np.maximum(scale, 1.e-300)
    point[scale < floor] = 0.0
    point[-1] = 0.0
    return {
        "relative_l2": float(np.linalg.norm(residual)/denom),
        "absolute_linf": float(np.max(np.abs(residual))),
        "relative_linf_scaled": float(np.max(point)),
    }


def _constraint(ns, M, R, e):
    D = np.asarray(ns.D, dtype=float)
    Mr = D @ M
    Rr = D @ R
    rhs = 4.0*np.pi*e*R**2*Rr
    return Mr-rhs, Mr, rhs


def _run(n):
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))

    original_dynamic = ns.system_dynamic_RK
    stage_records = []
    step_stage_start = 0

    def dynamic_probe(U, R, M, A, G, e, de, dR, dU):
        result = original_dynamic(U, R, M, A, G, e, de, dR, dU)
        Ut, Rt, Mt, et = [np.asarray(v, dtype=float) for v in result]
        C, Mr, radial_rhs = _constraint(ns, np.asarray(M), np.asarray(R), np.asarray(e))
        Rr = D @ np.asarray(R)
        C_t_actual = D @ Mt - 4.0*np.pi*(
            et*np.asarray(R)**2*Rr
            + 2.0*np.asarray(e)*np.asarray(R)*Rt*Rr
            + np.asarray(e)*np.asarray(R)**2*(D @ Rt)
        )
        # Independently differentiate the two sides of the radial constraint.
        terms = (
            D @ Mt,
            -4.0*np.pi*et*np.asarray(R)**2*Rr,
            -8.0*np.pi*np.asarray(e)*np.asarray(R)*Rt*Rr,
            -4.0*np.pi*np.asarray(e)*np.asarray(R)**2*(D @ Rt),
        )
        stage_records.append({
            "constraint_relative_l2": _norm_metrics(C, Mr, radial_rhs)["relative_l2"],
            "constraint_absolute_linf": float(np.max(np.abs(C))),
            "propagation": _norm_metrics(C_t_actual, *terms),
            "max_abs_Ct": float(np.max(np.abs(C_t_actual))),
            "fields_finite": bool(all(np.all(np.isfinite(v)) for v in
                                      (Ut, Rt, Mt, et, C, C_t_actual))),
        })
        return result

    _bind(ns, system_dynamic_RK=dynamic_probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    steps = []
    while t < TARGET_TIME-1.e-14 and len(steps) < 500:
        dt = min(float(DT0*np.sqrt(t)), TARGET_TIME-t)
        tn = t+dt
        before_C = _constraint(ns, state["M"], state["R"], state["e"])[0]
        before_stage = len(stage_records)
        vals = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                              state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = vals
        after_C = _constraint(ns, np.asarray(mm), np.asarray(rr), np.asarray(ee))[0]
        delta_C = after_C-before_C
        stages = stage_records[before_stage:]
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        finite = bool(all(np.all(np.isfinite(v)) for v in state.values()))
        steps.append({
            "time": float(tn), "dt": float(dt), "stage_count": len(stages),
            "max_stage_constraint_relative_l2": max((v["constraint_relative_l2"] for v in stages), default=None),
            "max_stage_propagation_relative_l2": max((v["propagation"]["relative_l2"] for v in stages), default=None),
            "max_stage_propagation_scaled_linf": max((v["propagation"]["relative_linf_scaled"] for v in stages), default=None),
            "max_stage_abs_Ct": max((v["max_abs_Ct"] for v in stages), default=None),
            "actual_constraint_change_linf": float(np.max(np.abs(delta_C))),
            "fields_finite": finite,
        })
        if not finite:
            break
        t = tn

    return {
        "N": n, "reached_time": float(t),
        "target_reached": bool(t >= TARGET_TIME-1.e-14),
        "all_fields_finite": bool(all(np.all(np.isfinite(v)) for v in state.values())),
        "step_count": len(steps), "stage_count": len(stage_records),
        "steps": steps, "stage_records": stage_records,
        "diagnostic_feedback": False, "upstream_solver_modified": False,
    }


def test_radial_mass_constraint_propagation():
    runs = [_run(n) for n in N_VALUES]
    summary = []
    for run in runs:
        steps = run["steps"]
        summary.append({
            "N": run["N"], "reached_time": run["reached_time"],
            "target_reached": run["target_reached"],
            "all_fields_finite": run["all_fields_finite"],
            "step_count": run["step_count"], "stage_count": run["stage_count"],
            "max_stage_constraint_relative_l2": max((s["max_stage_constraint_relative_l2"] for s in steps), default=None),
            "max_stage_propagation_relative_l2": max((s["max_stage_propagation_relative_l2"] for s in steps), default=None),
            "max_stage_propagation_scaled_linf": max((s["max_stage_propagation_scaled_linf"] for s in steps), default=None),
            "max_stage_abs_Ct": max((s["max_stage_abs_Ct"] for s in steps), default=None),
            "max_actual_constraint_change_linf": max((s["actual_constraint_change_linf"] for s in steps), default=None),
            "selected_time_slices": [
                min(steps, key=lambda s: abs(s["time"]-target))
                for target in (1.005,1.01,1.015,1.02) if steps
            ],
        })
    print("MASS_CONSTRAINT_PROPAGATION="+json.dumps({
        "summary": summary, "runs": runs,
        "constraint": "C = dM/dr - 4*pi*e*R^2*dR/dr",
        "propagation_identity": "C_t = d(M_t)/dr - 4*pi*(e_t*R^2*R_r + 2*e*R*R_t*R_r + e*R^2*d(R_t)/dr)",
        "diagnostic_feedback": False, "upstream_solver_modified": False,
    }, sort_keys=True))
    assert all(r["target_reached"] and r["all_fields_finite"] for r in runs)
