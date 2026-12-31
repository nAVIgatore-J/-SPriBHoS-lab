"""Controlled temporal-step convergence audit on the unchanged upstream solver.

For each spatial resolution, integrate to the same target time with three
nominal dt0 values. The last step is clipped to hit the target time exactly.
This is a convergence diagnostic, not an independent exact solution.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions

RESOLUTIONS = (1024, 2048, 4096)
DT_SCALES = (1.0, 0.5, 0.25)
BASE_STEPS = 10
BASE_DT0 = 1.0e-4


def _rel_l2(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a-b) /
                 max(np.linalg.norm(a), np.linalg.norm(b), 1.0e-300))


def _target_time(t_initial):
    t = float(t_initial)
    for _ in range(BASE_STEPS):
        t += BASE_DT0*np.sqrt(t)
    return t


def _evolve(n_cheb, dt_scale, target):
    dt0 = BASE_DT0*dt_scale
    ns = load_solver_definitions(n_cheb=n_cheb, dt0=dt0)
    x = np.asarray(ns.x, dtype=float)

    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww
    )
    e, R, U, A, M, G = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm
    )
    e, R, U, A, M, G = [
        np.asarray(v, dtype=float).copy() for v in (e, R, U, A, M, G)
    ]

    t = float(ns.t_initial)
    n_steps = 0
    while t < target:
        dt = min(dt0*np.sqrt(t), target-t)
        if not np.isfinite(dt) or dt <= 0.0:
            raise RuntimeError(f"Invalid timestep: {dt}")
        U, R, M, e, A, G, _ = ns.computation(
            dt, t+dt, R, M, e, U, A, G
        )
        U, R, M, e, A, G = [
            np.asarray(v, dtype=float).copy() for v in (U, R, M, e, A, G)
        ]
        t += dt
        n_steps += 1
        if n_steps > 10000:
            raise RuntimeError("Temporal audit exceeded step safety limit")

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
        "N_cheb": n_cheb,
        "dt_scale": dt_scale,
        "dt0": dt0,
        "steps": n_steps,
        "time": t,
        "target_time": target,
        "fields": fields,
        "finite": finite,
        "source_sha256": ns.__source_sha256__,
    }


def _comparison(coarse, fine, names):
    # Restrict the primary temporal comparison to the same 5--95% physical
    # interior used by the preceding spatial convergence audit.
    x = np.asarray(fine["fields"]["R"], dtype=float)
    n = x.size
    # The physical coordinate is stored separately by the solver run.
    q = np.linspace(0.0, 1.0, n)
    mask = (q >= 0.05) & (q <= 0.95)
    return {
        name: {
            "relative_l2": _rel_l2(coarse["fields"][name][mask],
                                   fine["fields"][name][mask]),
            "linf_abs": float(np.max(np.abs(
                coarse["fields"][name][mask]-
                fine["fields"][name][mask]
            ))),
            "region": "index-based 5--95% interior",
        }
        for name in names
    }


def test_geometric_tangent_temporal_convergence_audit():
    # The target is defined by the original ten-step dt0=1e-4 schedule.
    # It is common to all resolutions and all temporal refinements.
    reference_solver = load_solver_definitions(
        n_cheb=RESOLUTIONS[0], dt0=BASE_DT0
    )
    target = _target_time(reference_solver.t_initial)

    results = []
    for n_cheb in RESOLUTIONS:
        runs = [_evolve(n_cheb, scale, target) for scale in DT_SCALES]
        pairs = []
        for i in range(len(runs)-1):
            pairs.append({
                "coarse_dt_scale": runs[i]["dt_scale"],
                "fine_dt_scale": runs[i+1]["dt_scale"],
                "coarse_steps": runs[i]["steps"],
                "fine_steps": runs[i+1]["steps"],
                "field_differences": _comparison(
                    runs[i], runs[i+1],
                    ("rho", "U", "R", "M", "rho_prime",
                     "U_prime", "R_prime", "Ut", "Rt", "Mt", "qdot")
                ),
            })
        results.append({
            "N_cheb": n_cheb,
            "target_time": target,
            "runs": [{
                "dt_scale": r["dt_scale"],
                "dt0": r["dt0"],
                "steps": r["steps"],
                "time": r["time"],
                "finite": r["finite"],
                "source_sha256": r["source_sha256"],
            } for r in runs],
            "temporal_refinement_comparisons": pairs,
        })

    report = {
        "experiment": "controlled temporal-step convergence audit",
        "resolutions": RESOLUTIONS,
        "dt_scales": DT_SCALES,
        "base_dt0": BASE_DT0,
        "base_steps": BASE_STEPS,
        "target_time": target,
        "last_step_policy": "clip final step to reach common target time",
        "scope": (
            "Short integrations from the Gaussian initial slice. Temporal "
            "refinement is compared at fixed spatial resolution and common "
            "target time. Differences are convergence indicators, not errors "
            "against an independent exact solution."
        ),
        "threshold_policy": "no compatibility threshold is used as a pass criterion",
        "upstream_solver_modified": False,
        "results": results,
    }
    print("GEOMETRIC_TANGENT_TEMPORAL_CONVERGENCE_AUDIT="+
          json.dumps(report, sort_keys=True))
    assert all(all(run["finite"].values())
               for result in results for run in result["runs"])


if __name__ == "__main__":
    test_geometric_tangent_temporal_convergence_audit()
