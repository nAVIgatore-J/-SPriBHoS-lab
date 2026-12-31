"""Controlled temporal-step convergence audit on the unchanged upstream solver.

For each spatial resolution, integrate to the same target time with four
nominal dt0 values. The last step is clipped to hit the target time exactly.
This is a convergence diagnostic, not an independent exact solution.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions

RESOLUTIONS = (1024, 2048, 4096)
DT_SCALES = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
BASE_STEPS = 10
BASE_DT0 = 1.0e-3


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
    last_dt = None
    max_dt = 0.0
    while t < target:
        dt = min(dt0*np.sqrt(t), target-t)
        last_dt = dt
        max_dt = max(max_dt, dt)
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
        "last_dt": last_dt,
        "max_dt": max_dt,
        "time": t,
        "target_time": target,
        "x": x,
        "fields": fields,
        "finite": finite,
        "source_sha256": ns.__source_sha256__,
    }


def _comparison(coarse, fine, names):
    # Restrict the primary temporal comparison to the same 5--95% physical
    # interior used by the preceding spatial convergence audit.
    x = np.asarray(fine["x"], dtype=float)
    q = (x-np.min(x))/max(np.max(x)-np.min(x), 1.0e-300)
    mask = (q >= 0.05) & (q <= 0.95)
    output = {}
    for name in names:
        a = np.asarray(coarse["fields"][name][mask], dtype=float)
        b = np.asarray(fine["fields"][name][mask], dtype=float)
        pair_finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)))
        output[name] = {
            "relative_l2": _rel_l2(a, b) if pair_finite else None,
            "linf_abs": float(np.max(np.abs(a-b))) if pair_finite else None,
            "pair_finite": pair_finite,
            "region": "physical-coordinate 5--95% interior",
        }
    return output



def _stage_time_audit():
    """Instrument one upstream RK4 step without editing upstream source."""
    ns = load_solver_definitions(n_cheb=1024, dt0=BASE_DT0)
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
    dt = BASE_DT0*np.sqrt(float(ns.t_initial))
    end_time = float(ns.t_initial)+dt
    midpoint = end_time-0.5*dt
    g = ns.computation.__globals__
    original_energy = g["energy_FRW"]
    original_rhs = g["system_dynamic_RK"]
    events = []

    def energy_probe(t_value):
        events.append({"kind": "energy_FRW", "time": float(t_value)})
        return original_energy(t_value)

    def rhs_probe(*args, **kwargs):
        events.append({"kind": "system_dynamic_RK"})
        return original_rhs(*args, **kwargs)

    try:
        g["energy_FRW"] = energy_probe
        g["system_dynamic_RK"] = rhs_probe
        ns.computation(dt, end_time, R, M, e, U, A, G)
    finally:
        g["energy_FRW"] = original_energy
        g["system_dynamic_RK"] = original_rhs

    expected = [
        ("energy_FRW", end_time),
        ("system_dynamic_RK", None),
        ("energy_FRW", midpoint),
        ("system_dynamic_RK", None),
        ("energy_FRW", midpoint),
        ("system_dynamic_RK", None),
        ("energy_FRW", end_time),
        ("system_dynamic_RK", None),
    ]
    checks = []
    for event, (kind, expected_time) in zip(events, expected):
        ok = event["kind"] == kind
        if expected_time is not None:
            ok = ok and abs(event["time"]-expected_time) <= 5e-14
        checks.append(bool(ok))
    return {
        "events": events,
        "expected_sequence": [
            {"kind": kind, **({"time": time} if time is not None else {})}
            for kind, time in expected
        ],
        "sequence_matches_expected": len(events) == len(expected) and all(checks),
        "rhs_evaluations": sum(e["kind"] == "system_dynamic_RK" for e in events),
        "energy_frw_calls": sum(e["kind"] == "energy_FRW" for e in events),
        "stage_abscissae": [0.0, 0.5, 0.5, 1.0],
        "note": (
            "The computation argument t is the step endpoint. The upstream "
            "expressions t-dt/2 and t therefore correspond to the midpoint "
            "and endpoint relative to the step start."
        ),
    }


def test_geometric_tangent_temporal_convergence_audit():
    # The target is defined by the original ten-step dt0=1e-3 schedule.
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
                "last_dt": r["last_dt"],
                "max_dt": r["max_dt"],
                "time": r["time"],
                "finite": r["finite"],
                "source_sha256": r["source_sha256"],
            } for r in runs],
            "temporal_refinement_comparisons": pairs,
        })


    # Estimate observed temporal order from successive differences. This is
    # diagnostic only; values near the roundoff floor are not RK order data.
    order_estimates = []
    for result in results:
        for i in range(len(result["temporal_refinement_comparisons"])-1):
            first = result["temporal_refinement_comparisons"][i]
            second = result["temporal_refinement_comparisons"][i+1]
            estimates = {}
            for name, first_data in first["field_differences"].items():
                a = first_data["relative_l2"]
                b = second["field_differences"][name]["relative_l2"]
                estimates[name] = (
                    float(np.log2(a/b))
                    if a is not None and b is not None and a > 0.0 and b > 0.0
                    else None
                )
            order_estimates.append({
                "N_cheb": result["N_cheb"],
                "coarse_dt_scale": first["coarse_dt_scale"],
                "fine_dt_scale": second["fine_dt_scale"],
                "observed_order_estimates": estimates,
                "interpretation_warning": (
                    "Not an order certification; adjacent differences may be "
                    "dominated by roundoff, spatial derivative sensitivity, "
                    "or non-finite trajectories at larger timesteps."
                ),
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
        "stability_summary": [{
            "N_cheb": result["N_cheb"],
            "runs_finite": [all(run["finite"].values()) for run in result["runs"]],
            "stable_dt_scales": [run["dt_scale"] for run in result["runs"]
                                 if all(run["finite"].values())],
            "unstable_dt_scales": [run["dt_scale"] for run in result["runs"]
                                   if not all(run["finite"].values())],
        } for result in results],
        "observed_order_estimates": order_estimates,
        "stage_time_audit": _stage_time_audit(),
    }
    print("GEOMETRIC_TANGENT_TEMPORAL_CONVERGENCE_AUDIT="+
          json.dumps(report, sort_keys=True))
    assert report["stage_time_audit"]["sequence_matches_expected"]
    assert any(all(run["finite"].values())
               for result in results for run in result["runs"])


if __name__ == "__main__":
    test_geometric_tangent_temporal_convergence_audit()
