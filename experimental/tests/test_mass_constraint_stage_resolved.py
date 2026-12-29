"""Stage-resolved Misner-Sharp mass-constraint monitoring through t=1.02.

Records the radial constraint at every upstream static/RK stage and after
each completed step. Diagnostic only: no feedback and no upstream changes.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N_VALUES = (1024, 2048, 4096)
DT0 = 6.25e-5
TARGET_TIME = 1.02


def _constraint_record(ns, x, M, R, e, label, time, call):
    D = np.asarray(ns.D, dtype=float)
    M = np.asarray(M, dtype=float)
    R = np.asarray(R, dtype=float)
    e = np.asarray(e, dtype=float)
    Mp = D @ M
    Rp = D @ R
    rhs = 4.0*np.pi*e*R**2*Rp
    residual = Mp-rhs
    scale = np.abs(Mp)+np.abs(rhs)
    denom = max(float(np.linalg.norm(Mp)+np.linalg.norm(rhs)), 1.e-300)
    # Relative pointwise metric is reported both raw (excluding exact center)
    # and with a scale floor to expose near-zero denominator sensitivity.
    rel = np.abs(residual)/np.maximum(scale, 1.e-300)
    rel[-1] = 0.0
    floor = max(float(np.max(scale))*1.e-10, 1.e-30)
    rel_masked = np.abs(residual)/np.maximum(scale, 1.e-300)
    rel_masked[scale < floor] = 0.0
    rel_masked[-1] = 0.0
    imax = int(np.argmax(rel))
    imasked = int(np.argmax(rel_masked))
    return {
        "kind": label, "time": float(time), "call": int(call),
        "relative_l2": float(np.linalg.norm(residual)/denom),
        "absolute_linf": float(np.max(np.abs(residual))),
        "relative_linf_raw": float(rel[imax]),
        "relative_linf_scaled": float(rel_masked[imasked]),
        "raw_max_index": imax, "raw_max_radius": float(x[imax]),
        "scaled_max_index": imasked, "scaled_max_radius": float(x[imasked]),
        "scale_at_raw_max": float(scale[imax]),
        "residual_at_raw_max": float(residual[imax]),
        "fields_finite": bool(all(np.all(np.isfinite(v)) for v in (Mp,Rp,rhs,residual))),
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

    original_static = ns.system_static
    stage_records = []
    calls = 0
    current_time = float(ns.t_initial)

    def static_probe(epc, Mpc, Rpc, Upc, e_FRWc):
        nonlocal calls
        calls += 1
        rec = _constraint_record(ns, x, Mpc, Rpc, epc, "rk_stage", current_time, calls)
        stage_records.append(rec)
        return original_static(epc, Mpc, Rpc, Upc, e_FRWc)

    _bind(ns, system_static=static_probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    steps = []
    first_nonfinite = None

    while t < TARGET_TIME-1.e-14 and len(steps) < 500:
        dt = min(float(DT0*np.sqrt(t)), TARGET_TIME-t)
        tn = t+dt
        before = len(stage_records)
        current_time = tn
        vals = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                              state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = vals
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        step_stages = stage_records[before:]
        post = _constraint_record(ns, x, state["M"], state["R"], state["e"],
                                  "post_step", tn, len(steps)+1)
        finite = bool(all(np.all(np.isfinite(v)) for v in state.values()))
        steps.append({
            "time": float(tn), "dt": float(dt), "stage_calls": len(step_stages),
            "stage_relative_l2_max": float(max((q["relative_l2"] for q in step_stages), default=0.0)),
            "stage_relative_l2_min": float(min((q["relative_l2"] for q in step_stages), default=0.0)),
            "stage_relative_linf_scaled_max": float(max((q["relative_linf_scaled"] for q in step_stages), default=0.0)),
            "stage_absolute_linf_max": float(max((q["absolute_linf"] for q in step_stages), default=0.0)),
            "post_step": post, "fields_finite": finite,
        })
        if not finite:
            first_nonfinite = {"time": float(tn), "step": len(steps)}
            break
        t = tn

    return {
        "N": n, "dt0": DT0, "target_time": TARGET_TIME,
        "reached_time": float(t), "target_reached": bool(t >= TARGET_TIME-1.e-14),
        "all_fields_finite": bool(all(np.all(np.isfinite(v)) for v in state.values())),
        "steps": steps, "stage_records": stage_records,
        "first_nonfinite": first_nonfinite,
        "diagnostic_feedback": False, "upstream_solver_modified": False,
    }


def test_mass_constraint_stage_resolved_evolution():
    runs = [_run(n) for n in N_VALUES]
    summary = []
    for run in runs:
        records = run["stage_records"]
        summary.append({
            "N": run["N"], "reached_time": run["reached_time"],
            "target_reached": run["target_reached"],
            "all_fields_finite": run["all_fields_finite"],
            "stage_call_count": len(records), "step_count": len(run["steps"]),
            "max_stage_relative_l2": max((r["relative_l2"] for r in records), default=None),
            "max_stage_relative_linf_scaled": max((r["relative_linf_scaled"] for r in records), default=None),
            "max_stage_absolute_linf": max((r["absolute_linf"] for r in records), default=None),
            "max_post_relative_l2": max((s["post_step"]["relative_l2"] for s in run["steps"]), default=None),
            "max_post_relative_linf_scaled": max((s["post_step"]["relative_linf_scaled"] for s in run["steps"]), default=None),
            "first_nonfinite": run["first_nonfinite"],
            "selected_time_slices": [
                min(run["steps"], key=lambda s: abs(s["time"]-target))["post_step"]
                for target in (1.005, 1.01, 1.015, 1.02) if run["steps"]
            ],
        })
    result = {
        "summary": summary,
        "runs": runs,
        "diagnostic_feedback": False,
        "upstream_solver_modified": False,
        "constraint": "dM/dr = 4*pi*e*R^2*dR/dr",
    }
    print("MASS_CONSTRAINT_STAGE_RESOLVED="+json.dumps(result, sort_keys=True))
    assert all(r["target_reached"] and r["all_fields_finite"] for r in runs)
