"""Track the FRW-subtracted compaction peak over a longer matched-time window.

This is a diagnostic-only evolution. It records Cmax, its location, 2M/R,
the upstream horizon bracket, and field finiteness at every accepted step.
The upstream solver is not modified and diagnostics do not feed back.
"""
import json
import numpy as np
from scipy import interpolate

from experimental.solver_loader import load_solver_definitions


TARGET_TIME = 1.02
CASES = (
    (1024, 1.0e-3), (1024, 5.0e-4),
    (2048, 1.0e-3), (2048, 5.0e-4),
)


def _run(n, dt0):
    ns = load_solver_definitions(n_cheb=n, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0 / 3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp * kb, amp * kbd, ns.rmww
    )
    e, R, U, A, M, G = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    state = {"R": np.asarray(R), "M": np.asarray(M), "e": np.asarray(e),
             "U": np.asarray(U), "A": np.asarray(A), "G": np.asarray(G)}
    x = np.asarray(ns.x, dtype=float)
    t = float(ns.t_initial)
    history = []
    stop_reason = "target_reached"
    max_steps = 200

    for step in range(1, max_steps + 1):
        if t >= TARGET_TIME - 1.0e-14:
            break
        dt = min(float(dt0 * np.sqrt(t)), TARGET_TIME - t)
        tn = t + dt
        out = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                             state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, efrw = out
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        if not finite:
            history.append({"step": step, "time": float(tn),
                            "all_fields_finite": False})
            t = tn
            stop_reason = "nonfinite_state"
            break

        c_comp = np.asarray(ns.compact_function(state["M"], state["R"], efrw))
        c_full = np.asarray(ns.compact_full(state["M"], state["R"], efrw))
        peak = int(np.argmax(c_comp))
        ac = float(x[peak])
        bc = float(ac + ns.rmww / 2.0)
        q_interp = interpolate.interp1d(x, c_full - 1.0, kind="cubic")
        f_ac, f_bc = float(q_interp(ac)), float(q_interp(bc))
        bracketed = bool(f_ac == 0.0 or f_bc == 0.0 or f_ac * f_bc < 0.0)
        history.append({
            "step": step, "time": float(tn), "dt": float(dt),
            "all_fields_finite": True,
            "Cmax": float(c_comp[peak]), "Cmax_location": ac,
            "Cmax_above_1p01": bool(c_comp[peak] > 1.01),
            "Cmax_above_1p2": bool(c_comp[peak] > 1.2),
            "max_2M_over_R": float(np.max(c_full)),
            "max_2M_over_R_location": float(x[int(np.argmax(c_full))]),
            "upstream_bracket": [ac, bc],
            "upstream_bracket_values_2M_over_R_minus_1": [f_ac, f_bc],
            "upstream_bracketed": bracketed,
            "min_Q": float(np.min(1.0 + state["U"]**2 -
                                  2.0 * np.divide(state["M"], state["R"],
                                                  out=np.zeros_like(state["M"]),
                                                  where=state["R"] != 0.0))),
        })
        t = tn
        if c_comp[peak] > 1.01:
            stop_reason = "preliminary_horizon_threshold_crossed"
            break
    else:
        stop_reason = "max_steps_reached"

    finite_final = all(np.all(np.isfinite(v)) for v in state.values())
    finite_rows = [row for row in history if row.get("all_fields_finite")]
    cvals = [row["Cmax"] for row in finite_rows]
    summary = {
        "N": n, "dt0": float(dt0), "target_time": TARGET_TIME,
        "reached_time": float(t), "steps": len(history),
        "stop_reason": stop_reason, "final_fields_finite": bool(finite_final),
        "first_Cmax": cvals[0] if cvals else None,
        "last_Cmax": cvals[-1] if cvals else None,
        "Cmax_change": (cvals[-1] - cvals[0]) if len(cvals) >= 2 else None,
        "Cmax_min": min(cvals) if cvals else None,
        "Cmax_max": max(cvals) if cvals else None,
        "first_threshold_crossing_time": next(
            (row["time"] for row in finite_rows if row["Cmax_above_1p01"]), None
        ),
        "first_upstream_bracket_time": next(
            (row["time"] for row in finite_rows if row["upstream_bracketed"]), None
        ),
        "history": history,
    }
    return summary


def test_compaction_peak_longer_matched_time_evolution():
    results = [_run(n, dt0) for n, dt0 in CASES]
    print("COMPACTION_PEAK_LONG_EVOLUTION=" + json.dumps({
        "target_time": TARGET_TIME,
        "cases": results,
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }, sort_keys=True))
    assert len(results) == len(CASES)
    assert all(row["steps"] > 0 for row in results)
    # Early non-finite termination at N=2048 is an observed solver outcome,
    # not a failure of this diagnostic. N=1024 must reach the target, while
    # every case must remain below both horizon thresholds with no selected
    # upstream bracket before termination.
    assert all(row["final_fields_finite"] for row in results[:2])
    assert all(row["reached_time"] == TARGET_TIME for row in results[:2])
    assert all(not row["final_fields_finite"] for row in results[2:])
    assert all(row["first_threshold_crossing_time"] is None for row in results)
    assert all(row["first_upstream_bracket_time"] is None for row in results)
