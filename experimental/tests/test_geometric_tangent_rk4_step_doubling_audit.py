"""Fixed-interval RK4 step-doubling audit on unchanged upstream definitions.

Each spatial resolution uses a timestep interval known to remain finite in the
preceding stability sweep. The interval is integrated with 1, 2, 4, 8 and 16
equal RK4 steps. No final-step clipping or changing timestep schedule is used.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions

RESOLUTION_INTERVALS = {
    1024: 1.0e-3,
    2048: 2.5e-4,
    4096: 6.25e-5,
}
SUBSTEP_COUNTS = (1, 2, 4, 8, 16)


def _initial_state(ns):
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww
    )
    state = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    return tuple(np.asarray(v, dtype=float).copy() for v in state)


def _run(ns, interval, n_steps):
    e, R, U, A, M, G = _initial_state(ns)
    t0 = float(ns.t_initial)
    dt = interval/n_steps
    t = t0
    for _ in range(n_steps):
        end_time = t+dt
        U, R, M, e, A, G, _ = ns.computation(
            dt, end_time, R, M, e, U, A, G
        )
        U, R, M, e, A, G = [
            np.asarray(v, dtype=float).copy() for v in (U, R, M, e, A, G)
        ]
        t = end_time

    er, Ur, Rr = ns.compute_derivatives(e, U, R)
    er = np.asarray(er, dtype=float)
    Ur = np.asarray(Ur, dtype=float)
    Rr = np.asarray(Rr, dtype=float)
    er_effective = er.copy()
    er_effective[0] = er_effective[-1] = 0.0
    Ut, Rt, Mt, et = ns.system_dynamic_RK(
        U, R, M, A, G, e, er_effective, Rr, Ur
    )
    Ut, Rt, Mt, et = [
        np.asarray(v, dtype=float) for v in (Ut, Rt, Mt, et)
    ]

    valid = slice(2, -2)
    term_u = 2.0*U*Ut
    term_m = np.zeros_like(R)
    term_r = np.zeros_like(R)
    term_m[valid] = -2.0*Mt[valid]/R[valid]
    term_r[valid] = 2.0*M[valid]*Rt[valid]/(R[valid]*R[valid])
    qdot = term_u+term_m+term_r
    qdot[:2] = 0.0
    qdot[-2:] = 0.0

    fields = {
        "rho": e, "U": U, "R": R, "M": M,
        "rho_prime": er, "U_prime": Ur, "R_prime": Rr,
        "Ut": Ut, "Rt": Rt, "Mt": Mt, "et": et,
        "qdot": qdot,
    }
    finite = {name: bool(np.all(np.isfinite(value)))
              for name, value in fields.items()}
    return {
        "n_steps": n_steps,
        "dt": dt,
        "time": t,
        "fields": fields,
        "finite": finite,
    }


def _comparison(coarse, fine, x, names):
    q = (x-np.min(x))/max(np.max(x)-np.min(x), 1.0e-300)
    mask = (q >= 0.05) & (q <= 0.95)
    out = {}
    for name in names:
        a = coarse["fields"][name][mask]
        b = fine["fields"][name][mask]
        finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)))
        delta = float(np.linalg.norm(a-b)) if finite else None
        scale = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)),
                    1.0e-300) if finite else None
        out[name] = {
            "delta_l2": delta,
            "reference_scale_l2": scale,
            "relative_l2": delta/scale if finite else None,
            "linf_abs": float(np.max(np.abs(a-b))) if finite else None,
            "finite_pair": finite,
        }
    return out


def test_geometric_tangent_rk4_step_doubling_audit():
    all_results = []
    names = (
        "rho", "U", "R", "M", "rho_prime", "U_prime", "R_prime",
        "Ut", "Rt", "Mt", "qdot",
    )

    for n_cheb, interval in RESOLUTION_INTERVALS.items():
        ns = load_solver_definitions(n_cheb=n_cheb, dt0=1.0e-4)
        runs = [_run(ns, interval, count) for count in SUBSTEP_COUNTS]
        comparisons = []
        for i in range(len(runs)-1):
            values = _comparison(runs[i], runs[i+1], np.asarray(ns.x), names)
            order = {}
            for name in names:
                a = values[name]["relative_l2"]
                # The next pair is the next two entries in the sequence.
                if i+1 < len(runs)-1:
                    next_values = _comparison(
                        runs[i+1], runs[i+2], np.asarray(ns.x), names
                    )
                    b = next_values[name]["relative_l2"]
                else:
                    b = None
                order[name] = (
                    float(np.log2(a/b))
                    if a is not None and b is not None and a > 0.0 and b > 0.0
                    else None
                )
            comparisons.append({
                "coarse_steps": runs[i]["n_steps"],
                "fine_steps": runs[i+1]["n_steps"],
                "coarse_dt": runs[i]["dt"],
                "fine_dt": runs[i+1]["dt"],
                "field_differences": values,
                "observed_order_from_next_pair": order,
            })

        all_results.append({
            "N_cheb": n_cheb,
            "fixed_interval": interval,
            "target_time": float(ns.t_initial)+interval,
            "runs": [{
                "n_steps": r["n_steps"],
                "dt": r["dt"],
                "time": r["time"],
                "finite": r["finite"],
            } for r in runs],
            "comparisons": comparisons,
        })

    report = {
        "experiment": "fixed-interval RK4 step-doubling audit",
        "substep_counts": SUBSTEP_COUNTS,
        "resolution_intervals": RESOLUTION_INTERVALS,
        "region": "physical-coordinate 5--95% interior",
        "method": (
            "For each resolution, integrate from the identical initial state "
            "to one identical endpoint using equal fixed steps. Compare "
            "solutions with n, 2n, 4n, 8n and 16n steps."
        ),
        "order_policy": (
            "Observed order is inferred from ratios of successive global "
            "step-doubling differences. It is not a formal order proof and "
            "must be interpreted only where all compared runs are finite and "
            "differences are above roundoff."
        ),
        "upstream_solver_modified": False,
        "source_sha256": all_results[0]["runs"] and
            load_solver_definitions(n_cheb=1024).__source_sha256__,
        "results": all_results,
    }
    print("GEOMETRIC_TANGENT_RK4_STEP_DOUBLING_AUDIT="+
          json.dumps(report, sort_keys=True))
    assert all(
        all(all(run["finite"].values()) for run in result["runs"])
        for result in all_results
    )


if __name__ == "__main__":
    test_geometric_tangent_rk4_step_doubling_audit()
