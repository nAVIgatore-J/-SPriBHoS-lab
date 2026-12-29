"""Stage-resolved approach to the first positivity/finite-state event at N=2048.

Tracks density, Q=1+U^2-2M/R, static G=sqrt(Q), RHS finiteness,
and extreme-region diagnostics at every RK stage. No feedback and no
changes to the upstream solver.
"""
import json
import numpy as np
from numpy.polynomial import polynomial as P

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N = 2048
TARGET_TIME = 1.0071
DT_VALUES = (5.0e-4, 2.5e-4, 1.25e-4)
STENCILS = (9, 13, 17, 21)


def _finite_min_location(a, x):
    a = np.asarray(a, dtype=float)
    mask = np.isfinite(a)
    if not mask.any():
        return {"value": None, "index": None, "r": None}
    indices = np.flatnonzero(mask)
    i = int(indices[np.argmin(a[mask])])
    return {"value": float(a[i]), "index": i, "r": float(x[i])}


def _center_even_fit(x, values, window):
    r = np.asarray(x[-window:], dtype=float)
    y = np.asarray(values[-window:], dtype=float)
    mask = r > 0.0
    z = (r[mask] / max(float(np.max(r[mask])), 1.e-300))**2
    coeff = P.polyfit(z, y[mask], min(3, len(z)-1))
    fitted = P.polyval(z, coeff)
    scale = max(float(np.max(np.abs(y[mask]))), 1.e-300)
    return {
        "window": window,
        "center_value": float(P.polyval(0.0, coeff)),
        "rms_relative_residual": float(np.sqrt(np.mean((y[mask]-fitted)**2))/scale),
        "max_relative_residual": float(np.max(np.abs(y[mask]-fitted))/scale),
    }


def _outer_q_fit(x, q, window):
    r = np.asarray(x[:window], dtype=float)
    y = np.asarray(q[:window], dtype=float)
    midpoint = 0.5*(r.min()+r.max())
    halfspan = max(0.5*(r.max()-r.min()), 1.e-300)
    z = (r-midpoint)/halfspan
    degree = min(6, window-1)
    coeff = P.polyfit(z, y, degree)
    fitted = P.polyval(z, coeff)
    scale = max(float(np.max(np.abs(y))), 1.e-300)
    return {
        "window": window,
        "Q_boundary_fit": float(P.polyval((r[0]-midpoint)/halfspan, coeff)),
        "Q_node1_direct": float(y[1]),
        "Q_node2_direct": float(y[2]),
        "rms_relative_residual": float(np.sqrt(np.mean((y-fitted)**2))/scale),
        "max_relative_residual": float(np.max(np.abs(y-fitted))/scale),
    }


def _run(dt0):
    ns = load_solver_definitions(n_cheb=N, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww
    )
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(N+1, dtype=float))

    original_static = ns.system_static
    original_dynamic = ns.system_dynamic_RK
    stage_records = []
    static_calls = [0]
    dynamic_calls = [0]

    def static_probe(epc, Mpc, Rpc, Upc, e_FRWc):
        static_calls[0] += 1
        rho = np.asarray(epc, dtype=float)
        mass_ratio = np.divide(Mpc, Rpc, out=np.zeros_like(rho),
                               where=np.asarray(Rpc) != 0)
        q = 1.0 + np.asarray(Upc, dtype=float)**2 - 2.0*mass_ratio
        rec = {
            "kind": "static", "static_call": static_calls[0],
            "rho_min": _finite_min_location(rho, x),
            "rho_nonpositive_indices": np.flatnonzero(rho <= 0.0)[:12].tolist(),
            "Q_min": _finite_min_location(q, x),
            "Q_nonpositive_indices": np.flatnonzero(q <= 0.0)[:12].tolist(),
            "Q_outer_nodes": [float(v) for v in q[:3]],
            "Q_center_nodes": [float(v) for v in q[-3:]],
            "center_e_fits": [_center_even_fit(x, rho, w) for w in STENCILS],
            "outer_Q_fits": [_outer_q_fit(x, q, w) for w in STENCILS],
            "static_inputs_finite": bool(all(np.all(np.isfinite(v)) for v in
                (rho, np.asarray(Mpc), np.asarray(Rpc), np.asarray(Upc)))),
        }
        stage_records.append(rec)
        return original_static(epc, Mpc, Rpc, Upc, e_FRWc)

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        dynamic_calls[0] += 1
        result = original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)
        stage_records.append({
            "kind": "dynamic",
            "dynamic_call": dynamic_calls[0],
            "rhs_finite": {
                name: bool(np.all(np.isfinite(value)))
                for name, value in zip(("Ut", "Rt", "Mt", "et"), result)
            },
            "G_finite": bool(np.all(np.isfinite(Gp))),
            "G_nonfinite_indices": np.flatnonzero(
                ~np.isfinite(Gp))[:12].tolist(),
            "min_abs_Rprime": float(
                np.nanmin(np.abs(np.asarray(devRp, dtype=float)))),
        })
        return result

    _bind(ns, system_static=static_probe, system_dynamic_RK=dynamic_probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    steps = []
    first_event = None

    for step in range(1, 100):
        if t >= TARGET_TIME - 1.e-14:
            break
        dt = min(float(dt0*np.sqrt(t)), TARGET_TIME-t)
        t_next = t + dt
        start = len(stage_records)
        vals = ns.computation(dt, t_next, state["R"], state["M"], state["e"],
                              state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = vals
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        finite = {k: bool(np.all(np.isfinite(v))) for k, v in state.items()}
        records = stage_records[start:]
        step_record = {
            "step": step, "time": float(t_next), "dt": float(dt),
            "stage_records": records, "post_step_fields_finite": finite,
            "post_step_rho_min": _finite_min_location(state["e"], x),
        }
        steps.append(step_record)

        for rec in records:
            kinds = []
            if rec.get("rho_nonpositive_indices"):
                kinds.append("density_nonpositive")
            if rec.get("Q_nonpositive_indices"):
                kinds.append("Q_nonpositive")
            if rec.get("G_nonfinite_indices"):
                kinds.append("G_nonfinite")
            if rec.get("rhs_finite") and not all(rec["rhs_finite"].values()):
                kinds.append("rhs_nonfinite")
            if kinds and first_event is None:
                first_event = {"step": step, "time": float(t_next),
                               "static_call": rec.get("static_call"), "dynamic_call": rec.get("dynamic_call"), "events": kinds,
                               "rho_min": rec.get("rho_min"), "Q_min": rec.get("Q_min")}
        if not all(finite.values()):
            if first_event is None:
                first_event = {"step": step, "time": float(t_next),
                               "events": ["post_step_field_nonfinite"]}
            t = t_next
            break
        t = t_next

    return {
        "N": N, "dt0": float(dt0), "target_time": TARGET_TIME,
        "reached_time": float(t), "target_reached": bool(t >= TARGET_TIME-1.e-14),
        "steps": len(steps), "all_terminal_fields_finite": bool(
            steps and all(steps[-1]["post_step_fields_finite"].values())),
        "first_event": first_event, "step_records": steps,
        "diagnostic_feedback": False, "upstream_solver_modified": False,
    }


def test_n2048_event_approach_stage_resolved():
    runs = [_run(dt) for dt in DT_VALUES]
    result = {
        "N": N, "target_time": TARGET_TIME, "runs": runs,
        "dt_values": list(DT_VALUES),
        "event_order_definition": [
            "density_nonpositive", "Q_nonpositive", "G_nonfinite",
            "rhs_nonfinite", "post_step_field_nonfinite"
        ],
        "diagnostic_feedback": False, "upstream_solver_modified": False,
    }
    print("N2048_EVENT_APPROACH_STAGE_RESOLVED=" + json.dumps(result, sort_keys=True))
    assert len(runs) == 3
    assert all(r["steps"] > 0 for r in runs)
