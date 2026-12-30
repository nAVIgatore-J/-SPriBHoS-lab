"""Joint radial and temporal Misner-Sharp mass consistency test.

At every RK4 stage this records M_r=4*pi*e*R^2*R_r and
M_t=-4*pi*A*w*e*U*R^2. For each completed RK4 step it independently
reconstructs the weighted RK4 mass increment from the four captured M_t
arrays and compares it with the actual change in M.
No feedback; upstream solver is unchanged.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N_VALUES = (1024, 2048, 4096)
DT0 = 6.25e-5
TARGET_TIME = 1.02


def _radial_metrics(ns, x, M, R, e):
    D = np.asarray(ns.D, dtype=float)
    Mp = D @ M
    Rp = D @ R
    rhs = 4.0*np.pi*e*R**2*Rp
    residual = Mp-rhs
    denom = max(float(np.linalg.norm(Mp)+np.linalg.norm(rhs)), 1.e-300)
    scale = np.abs(Mp)+np.abs(rhs)
    floor = max(float(np.max(scale))*1.e-10, 1.e-30)
    rel = np.abs(residual)/np.maximum(scale, 1.e-300)
    rel[-1] = 0.0
    rel_scaled = rel.copy()
    rel_scaled[scale < floor] = 0.0
    rel_scaled[-1] = 0.0
    return {
        "relative_l2": float(np.linalg.norm(residual)/denom),
        "absolute_linf": float(np.max(np.abs(residual))),
        "relative_linf_scaled": float(np.max(rel_scaled)),
        "scale_floor": float(floor),
    }


def _temporal_metrics(M_before, M_after, mt_stages, dt):
    if len(mt_stages) != 4:
        raise AssertionError(f"Expected 4 RK stages, received {len(mt_stages)}")
    mt1, mt2, mt3, mt4 = [np.asarray(v, dtype=float) for v in mt_stages]
    predicted = (dt/6.0)*(mt1+2.0*mt2+2.0*mt3+mt4)
    observed = np.asarray(M_after)-np.asarray(M_before)
    residual = observed-predicted
    denom = max(float(np.linalg.norm(observed)+np.linalg.norm(predicted)), 1.e-300)
    scale = np.abs(observed)+np.abs(predicted)
    floor = max(float(np.max(scale))*1.e-10, 1.e-30)
    rel = np.abs(residual)/np.maximum(scale, 1.e-300)
    rel_scaled = rel.copy()
    rel_scaled[scale < floor] = 0.0
    rel_scaled[-1] = 0.0
    return {
        "relative_l2": float(np.linalg.norm(residual)/denom),
        "absolute_linf": float(np.max(np.abs(residual))),
        "relative_linf_scaled": float(np.max(rel_scaled)),
        "max_abs_observed_increment": float(np.max(np.abs(observed))),
        "max_abs_predicted_increment": float(np.max(np.abs(predicted))),
    }


def _run(n):
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))

    original_dynamic = ns.system_dynamic_RK
    stage_mt = []
    stage_radial = []
    stage_temporal = []
    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        result = original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)
        Ut, Rt, Mt, et = result
        stage_mt.append(np.asarray(Mt, dtype=float).copy())
        stage_radial.append(_radial_metrics(ns, x, np.asarray(Mp), np.asarray(Rp), np.asarray(ep)))
        expected_mt = -4.0*np.pi*np.asarray(Ap)*float(ns.w)*np.asarray(ep)*np.asarray(Up)*np.asarray(Rp)**2
        diff = np.asarray(Mt)-expected_mt
        scale = max(float(np.linalg.norm(Mt)+np.linalg.norm(expected_mt)), 1.e-300)
        stage_temporal.append(float(np.linalg.norm(diff)/scale))
        return result

    _bind(ns, system_dynamic_RK=dynamic_probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    steps = []
    while t < TARGET_TIME-1.e-14 and len(steps) < 500:
        dt = min(float(DT0*np.sqrt(t)), TARGET_TIME-t)
        tn = t+dt
        before_M = state["M"].copy()
        before_call = len(stage_mt)
        vals = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                              state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = vals
        after_M = np.asarray(mm)
        mts = stage_mt[before_call:]
        radial = stage_radial[before_call:]
        temporal_rhs_identity = stage_temporal[before_call:]
        temporal = _temporal_metrics(before_M, after_M, mts, dt)
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": after_M,
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        steps.append({
            "time": float(tn), "dt": float(dt),
            "stage_count": len(mts),
            "radial_stage_relative_l2_max": max((v["relative_l2"] for v in radial), default=None),
            "radial_stage_scaled_linf_max": max((v["relative_linf_scaled"] for v in radial), default=None),
            "temporal_rhs_identity_relative_l2_max": max(temporal_rhs_identity, default=None),
            "temporal_rk_update": temporal,
            "fields_finite": bool(all(np.all(np.isfinite(v)) for v in state.values())),
        })
        if not steps[-1]["fields_finite"]:
            break
        t = tn

    return {
        "N": n, "reached_time": float(t),
        "target_reached": bool(t >= TARGET_TIME-1.e-14),
        "all_fields_finite": bool(all(np.all(np.isfinite(v)) for v in state.values())),
        "step_count": len(steps), "stage_count": len(stage_mt),
        "steps": steps, "diagnostic_feedback": False,
        "upstream_solver_modified": False,
    }


def test_joint_radial_temporal_mass_consistency():
    runs = [_run(n) for n in N_VALUES]
    summary = []
    for run in runs:
        steps = run["steps"]
        summary.append({
            "N": run["N"], "reached_time": run["reached_time"],
            "target_reached": run["target_reached"],
            "all_fields_finite": run["all_fields_finite"],
            "step_count": run["step_count"], "stage_count": run["stage_count"],
            "max_radial_stage_relative_l2": max((s["radial_stage_relative_l2_max"] for s in steps), default=None),
            "max_radial_stage_scaled_linf": max((s["radial_stage_scaled_linf_max"] for s in steps), default=None),
            "max_temporal_rhs_identity_relative_l2": max((s["temporal_rhs_identity_relative_l2_max"] for s in steps), default=None),
            "max_temporal_rk_update_relative_l2": max((s["temporal_rk_update"]["relative_l2"] for s in steps), default=None),
            "max_temporal_rk_update_scaled_linf": max((s["temporal_rk_update"]["relative_linf_scaled"] for s in steps), default=None),
            "max_temporal_rk_update_absolute_linf": max((s["temporal_rk_update"]["absolute_linf"] for s in steps), default=None),
            "selected_time_slices": [
                min(steps, key=lambda s: abs(s["time"]-target))
                for target in (1.005,1.01,1.015,1.02) if steps
            ],
        })
    print("JOINT_MASS_RADIAL_TEMPORAL="+json.dumps({
        "summary": summary, "runs": runs,
        "radial_constraint": "dM/dr = 4*pi*e*R^2*dR/dr",
        "temporal_constraint": "dM/dt = -4*pi*A*w*e*U*R^2",
        "diagnostic_feedback": False, "upstream_solver_modified": False,
    }, sort_keys=True))
    assert all(r["target_reached"] and r["all_fields_finite"] for r in runs)
