"""Three-timestep matched-time convergence probe at N=2048.

Compares complete evolved profiles at one common physical time. The probe
also records positivity of rho and the geometric radicand Q. It does not
modify the upstream solver or feed diagnostics back into the evolution.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


N = 2048
TARGET_TIME = 1.006


def _initial_state(dt0):
    ns = load_solver_definitions(n_cheb=N, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0 / 3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp * kb, amp * kbd, ns.rmww
    )
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(N + 1, dtype=float))
    state = {
        "R": np.asarray(r, dtype=float), "M": np.asarray(m, dtype=float),
        "e": np.asarray(e, dtype=float), "U": np.asarray(u, dtype=float),
        "A": np.asarray(a, dtype=float), "G": np.asarray(g, dtype=float),
    }
    return ns, state


def _run(dt0):
    ns, state = _initial_state(dt0)
    t = float(ns.t_initial)
    steps = 0
    while t < TARGET_TIME - 1.e-14 and steps < 80:
        dt = min(float(dt0 * np.sqrt(t)), TARGET_TIME - t)
        tn = t + dt
        values = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                                state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {
            "U": np.asarray(uu, dtype=float), "R": np.asarray(rr, dtype=float),
            "M": np.asarray(mm, dtype=float), "e": np.asarray(ee, dtype=float),
            "A": np.asarray(aa, dtype=float), "G": np.asarray(gg, dtype=float),
        }
        t = tn
        steps += 1
        if not all(np.all(np.isfinite(v)) for v in state.values()):
            break

    x = np.asarray(ns.x, dtype=float)
    q = 1.0 + state["U"]**2 - 2.0 * np.divide(
        state["M"], state["R"], out=np.zeros_like(state["M"]),
        where=state["R"] != 0
    )
    fields = {k: v.tolist() for k, v in state.items()}
    fields["Q"] = q.tolist()
    return {
        "N": N, "dt0": float(dt0), "steps": steps, "reached_time": float(t),
        "target_time": TARGET_TIME,
        "target_reached": bool(t >= TARGET_TIME - 1.e-14),
        "all_fields_finite": bool(all(np.all(np.isfinite(v)) for v in state.values())),
        "rho_min": float(np.nanmin(state["e"])),
        "Q_min": float(np.nanmin(q)),
        "fields": fields,
        "x": x.tolist(),
    }


def _symmetric_errors(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    scale = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1.e-300)
    linf_scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1.e-300)
    return {
        "relative_l2_symmetric": float(np.linalg.norm(a - b) / scale),
        "relative_linf_symmetric": float(np.max(np.abs(a - b)) / linf_scale),
    }


def test_n2048_three_timestep_matched_time_convergence():
    runs = [_run(v) for v in (1.e-3, 5.e-4, 2.5e-4)]
    comparisons = {}
    if all(r["target_reached"] and r["all_fields_finite"] for r in runs):
        names = ("e", "U", "R", "M", "Q")
        for left, right in ((0, 1), (1, 2), (0, 2)):
            key = f"dt{runs[left]['dt0']}_vs_dt{runs[right]['dt0']}"
            comparisons[key] = {
                name: _symmetric_errors(runs[left]["fields"][name],
                                        runs[right]["fields"][name])
                for name in names
            }
    result = {
        "target_time": TARGET_TIME, "runs": runs,
        "matched_profile_comparisons": comparisons,
        "diagnostic_feedback": False, "upstream_solver_modified": False,
    }
    print("N2048_THREE_TIMESTEP_CONVERGENCE=" + json.dumps(result, sort_keys=True))
    assert all(r["target_reached"] and r["all_fields_finite"] for r in runs)
    assert len(comparisons) == 3
