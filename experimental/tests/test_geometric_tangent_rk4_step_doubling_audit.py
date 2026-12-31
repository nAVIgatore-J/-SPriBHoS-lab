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


def _run(ns, interval, n_steps, reproject_initial_static=False):
    e, R, U, A, M, G = _initial_state(ns)
    t0 = float(ns.t_initial)
    if reproject_initial_static:
        A, G = ns.system_static(e, M, R, U, ns.energy_FRW(t0))
        A, G = np.asarray(A, dtype=float).copy(), np.asarray(G, dtype=float).copy()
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



def _epsilon_scaling_audit():
    ns = load_solver_definitions(n_cheb=1024, dt0=1.0e-4)
    t0 = float(ns.t_initial)
    samples = []
    baseline_norm = None
    for epsilon in (0.025, 0.05, 0.1):
        ns.epsrr = epsilon
        e, R, U, A, M, G = _initial_state(ns)
        A_static, _ = ns.system_static(e, M, R, U, ns.energy_FRW(t0))
        delta = np.asarray(A_static, dtype=float)-A
        norm = float(np.linalg.norm(delta))
        if epsilon == 0.1:
            baseline_norm = norm
        samples.append({
            "epsilon": epsilon,
            "A_mismatch_l2": norm,
            "A_mismatch_linf": float(np.max(np.abs(delta))),
        })
    for sample in samples:
        sample["ratio_to_epsilon_0p1"] = (
            sample["A_mismatch_l2"]/baseline_norm
            if baseline_norm else None
        )
        sample["epsilon4_prediction_ratio"] = (sample["epsilon"]/0.1)**4
    return {
        "samples": samples,
        "interpretation": (
            "A mismatch proportional to epsilon^4 supports the hypothesis "
            "that the leading discrepancy is the quadratic term omitted by "
            "the perturbative initial lapse A."
        ),
    }


def test_geometric_tangent_rk4_step_doubling_audit():
    all_results = []
    names = (
        "rho", "U", "R", "M", "rho_prime", "U_prime", "R_prime",
        "Ut", "Rt", "Mt", "qdot",
    )

    for n_cheb, interval in RESOLUTION_INTERVALS.items():
        ns = load_solver_definitions(n_cheb=n_cheb, dt0=1.0e-4)
        e0, R0, U0, A0, M0, G0 = _initial_state(ns)
        A_static, G_static = ns.system_static(
            e0, M0, R0, U0, ns.energy_FRW(float(ns.t_initial))
        )
        A_static = np.asarray(A_static, dtype=float)
        G_static = np.asarray(G_static, dtype=float)
        kb = ns.curvature_profile(ns.x, ns.rmww)
        kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
        amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
        de, _, _, _, _ = ns.initial_perturbation_magnitudes(
            amp*kb, amp*kbd, ns.rmww
        )
        perturbation = np.asarray(de, dtype=float)*(float(ns.epsrr)**2)
        alpha = -float(ns.w)/(1.0+float(ns.w))
        quadratic_prediction = 0.5*alpha*(alpha-1.0)*perturbation**2
        actual_A_mismatch = A_static-A0
        initial_mismatch = {
            "w": float(ns.w),
            "epsrr": float(ns.epsrr),
            "e_FRW_initial_over_e_bI": float(np.asarray(ns.energy_FRW(float(ns.t_initial))/ns.e_bI).flat[0]),
            "A_relative_l2": float(np.linalg.norm(A0-A_static)/
                                   max(np.linalg.norm(A0), np.linalg.norm(A_static), 1e-300)),
            "A_linf_abs": float(np.max(np.abs(A0-A_static))),
            "A_quadratic_prediction_l2": float(np.linalg.norm(quadratic_prediction)),
            "A_quadratic_prediction_relative_residual": float(
                np.linalg.norm(actual_A_mismatch-quadratic_prediction)/
                max(np.linalg.norm(actual_A_mismatch), 1e-300)
            ),
            "G_relative_l2": float(np.linalg.norm(G0-G_static)/
                                   max(np.linalg.norm(G0), np.linalg.norm(G_static), 1e-300)),
            "G_linf_abs": float(np.max(np.abs(G0-G_static))),
        }

        mode_results = []
        for mode_name, reproject in (
            ("upstream_initial_A_G", False),
            ("algebraically_reprojected_initial_A_G", True),
        ):
            runs = [
                _run(ns, interval, count, reproject_initial_static=reproject)
                for count in SUBSTEP_COUNTS
            ]
            comparisons = []
            for i in range(len(runs)-1):
                values = _comparison(runs[i], runs[i+1], np.asarray(ns.x), names)
                order = {}
                next_values = (
                    _comparison(runs[i+1], runs[i+2], np.asarray(ns.x), names)
                    if i+1 < len(runs)-1 else None
                )
                for name in names:
                    a = values[name]["relative_l2"]
                    b = next_values[name]["relative_l2"] if next_values else None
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
            mode_results.append({
                "mode": mode_name,
                "runs": [{
                    "n_steps": r["n_steps"],
                    "dt": r["dt"],
                    "time": r["time"],
                    "finite": r["finite"],
                } for r in runs],
                "comparisons": comparisons,
            })

        all_results.append({
            "N_cheb": n_cheb,
            "fixed_interval": interval,
            "target_time": float(ns.t_initial)+interval,
            "initial_A_G_consistency_mismatch": initial_mismatch,
            "modes": mode_results,
        })

    report = {
        "experiment": "fixed-interval RK4 step-doubling audit",
        "substep_counts": SUBSTEP_COUNTS,
        "resolution_intervals": RESOLUTION_INTERVALS,
        "region": "physical-coordinate 5--95% interior",
        "method": (
            "For each resolution, integrate to one identical endpoint using "
            "equal fixed steps, once with upstream initial A,G and once after "
            "reprojecting only A,G onto system_static at the initial time."
        ),
        "order_policy": (
            "Observed order is inferred from ratios of successive global "
            "step-doubling differences. It is not a formal order proof and "
            "must be interpreted only where all compared runs are finite and "
            "differences are above roundoff."
        ),
        "upstream_solver_modified": False,
        "source_sha256": load_solver_definitions(n_cheb=1024).__source_sha256__,
        "results": all_results,
        "epsilon_scaling_audit": _epsilon_scaling_audit(),
    }
    print("GEOMETRIC_TANGENT_RK4_STEP_DOUBLING_AUDIT="+
          json.dumps(report, sort_keys=True))
    assert all(
        all(all(run["finite"].values())
            for mode in result["modes"] for run in mode["runs"])
        for result in all_results
    )


if __name__ == "__main__":
    test_geometric_tangent_rk4_step_doubling_audit()
