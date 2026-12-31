"""Evolved-state spatial derivative audit.

This diagnostic advances the unchanged upstream equations for a small,
controlled number of RK4 steps. It separates (a) cross-resolution derivative
convergence, (b) boundary-region behavior, and (c) float64 matrix-vector
arithmetic against a high-precision sum using the same binary64 D and state.
The last comparison is not an independent discretization reference.
"""
import json
import mpmath as mp
import numpy as np

from experimental.solver_loader import load_solver_definitions

RESOLUTIONS = (1024, 2048, 4096)
STEP_COUNTS = (1, 5, 10)
MP_DPS = 60
COMMON_POINTS = 512


def _rel_l2(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a-b) /
                 max(np.linalg.norm(a), np.linalg.norm(b), 1.0e-300))


def _relative_derivative_regions(x, derivative):
    x = np.asarray(x, dtype=float)
    d = np.asarray(derivative, dtype=float)
    lo, hi = float(np.min(x)), float(np.max(x))
    width = hi-lo
    q = (x-lo)/width
    regions = {
        "left_1pct": q <= 0.01,
        "left_5pct": q <= 0.05,
        "interior_5_to_95pct": (q >= 0.05) & (q <= 0.95),
        "right_5pct": q >= 0.95,
        "right_1pct": q >= 0.99,
    }
    return {
        name: {
            "points": int(np.count_nonzero(mask)),
            "derivative_l2": float(np.linalg.norm(d[mask])),
            "derivative_linf": float(np.max(np.abs(d[mask]))) if np.any(mask) else 0.0,
        }
        for name, mask in regions.items()
    }


def _mp_matvec_sample(D, field):
    n = field.size
    rows = sorted(set([
        max(2, n//8), max(2, n//4), n//2,
        min(n-3, 3*n//4), min(n-3, 7*n//8)
    ]))
    errors = []
    for i in rows:
        exact = mp.fsum(mp.mpf(float(D[i, j])) * mp.mpf(float(field[j]))
                        for j in range(n))
        native = mp.mpf(float(np.dot(D[i], field)))
        errors.append((native-exact, exact))
    num = mp.sqrt(mp.fsum(delta*delta for delta, _ in errors))
    den = mp.sqrt(mp.fsum(value*value for _, value in errors))
    return float(num/max(den, mp.mpf("1e-300"))), rows


def _evolve(n_cheb, steps):
    ns = load_solver_definitions(n_cheb=n_cheb, dt0=1.0e-4)
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)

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
    for _ in range(steps):
        dt = float(ns.dt0)*np.sqrt(t)
        t += dt
        U, R, M, e, A, G, _ = ns.computation(
            dt, t, R, M, e, U, A, G
        )
        U, R, M, e, A, G = [
            np.asarray(v, dtype=float).copy() for v in (U, R, M, e, A, G)
        ]

    er, Ur, Rr = ns.compute_derivatives(e, U, R)
    er = np.asarray(er, dtype=float)
    Ur = np.asarray(Ur, dtype=float)
    Rr = np.asarray(Rr, dtype=float)
    er_effective = er.copy()
    er_effective[0] = er_effective[-1] = 0.0

    Ut, Rt, Mt, et = ns.system_dynamic_RK(
        U, R, M, A, G, e, er_effective, Rr, Ur
    )
    fields = {
        "rho_prime": er,
        "U_prime": Ur,
        "R_prime": Rr,
    }
    Ut = np.asarray(Ut, dtype=float)
    Rt = np.asarray(Rt, dtype=float)
    Mt = np.asarray(Mt, dtype=float)
    term_u = 2.0*U*Ut
    term_m = np.zeros_like(R)
    term_r = np.zeros_like(R)
    valid = slice(2, -2)
    term_m[valid] = -2.0*Mt[valid]/R[valid]
    term_r[valid] = 2.0*M[valid]*Rt[valid]/(R[valid]*R[valid])
    qdot = term_u + term_m + term_r
    qdot[0:2] = 0.0
    qdot[-2:] = 0.0
    rhs = {
        "Ut": Ut,
        "Rt": Rt,
        "Mt": Mt,
        "et": np.asarray(et, dtype=float),
    }
    cancellation_condition = float(
        (np.linalg.norm(term_u[valid]) +
         np.linalg.norm(term_m[valid]) +
         np.linalg.norm(term_r[valid])) /
        max(np.linalg.norm(qdot[valid]), 1.0e-300)
    )
    return {
        "N_cheb": n_cheb,
        "steps": steps,
        "time": t,
        "x": x,
        "D": D,
        "fields": fields,
        "inputs": {"rho": e, "U": U, "R": R},
        "rhs": rhs,
        "sensitivity_Ut_to_rho_prime": (
            -A*(ns.w/(1.0+ns.w))*G*G/(e*Rr)
        ),
        "qdot": qdot,
        "qdot_l2": float(np.linalg.norm(qdot[valid])),
        "qdot_cancellation_condition": cancellation_condition,
        "source_sha256": ns.__source_sha256__,
    }


def _cross_resolution(records, field_name, region):
    arrays = []
    lo = max(float(np.min(r["x"])) for r in records)
    hi = min(float(np.max(r["x"])) for r in records)
    if region == "interior_5_to_95pct":
        lo += 0.05*(hi-lo)
        hi -= 0.05*(hi-lo)
    elif region == "left_5pct":
        hi = lo + 0.05*(hi-lo)
    elif region == "right_5pct":
        lo = hi - 0.05*(hi-lo)
    grid = np.linspace(lo, hi, COMMON_POINTS)
    for r in records:
        order = np.argsort(r["x"])
        arrays.append(np.interp(grid, r["x"][order],
                                r["fields"][field_name][order]))
    return [
        {
            "from_N": records[i-1]["N_cheb"],
            "to_N": records[i]["N_cheb"],
            "relative_l2": _rel_l2(arrays[i-1], arrays[i]),
            "linf_abs": float(np.max(np.abs(arrays[i-1]-arrays[i]))),
        }
        for i in range(1, len(records))
    ]


def test_geometric_tangent_evolved_derivative_audit():
    mp.mp.dps = MP_DPS
    results = []
    for steps in STEP_COUNTS:
        records = [_evolve(n, steps) for n in RESOLUTIONS]
        for record in records:
            x = record["x"]
            D = record["D"]
            field_report = {}
            mp_checks = {}
            for name, values in record["fields"].items():
                field_report[name] = _relative_derivative_regions(x, values)
                input_name = {
                    "rho_prime": "rho",
                    "U_prime": "U",
                    "R_prime": "R",
                }[name]
                err, rows = _mp_matvec_sample(D, record["inputs"][input_name])
                mp_checks[name] = {
                    "float64_matvec_vs_mp_same_D_and_state_relative_l2": err,
                    "sample_rows": rows,
                }
            results.append({
                "N_cheb": record["N_cheb"],
                "steps": steps,
                "time": record["time"],
                "source_sha256": record["source_sha256"],
                "derivative_region_norms": field_report,
                "matvec_arithmetic_checks": mp_checks,
                "rhs_finite": {
                    name: bool(np.all(np.isfinite(values)))
                    for name, values in record["rhs"].items()
                },
                "rhs_l2": {
                    name: float(np.linalg.norm(values[2:-2]))
                    for name, values in record["rhs"].items()
                },
            })

        convergence = {
            name: {
                region: _cross_resolution(records, name, region)
                for region in ("interior_5_to_95pct", "left_5pct", "right_5pct")
            }
            for name in ("rho_prime", "U_prime", "R_prime")
        }
        qdot_comparisons = []
        density_gradient_propagation = []
        lo = max(float(np.min(r["x"])) for r in records)
        hi = min(float(np.max(r["x"])) for r in records)
        lo += 0.05*(hi-lo)
        hi -= 0.05*(hi-lo)
        grid = np.linspace(lo, hi, COMMON_POINTS)
        qdot_interp = []
        for record in records:
            order = np.argsort(record["x"])
            qdot_interp.append(np.interp(
                grid, record["x"][order], record["qdot"][order]
            ))
        for i in range(1, len(records)):
            qdot_comparisons.append({
                "from_N": records[i-1]["N_cheb"],
                "to_N": records[i]["N_cheb"],
                "relative_l2": _rel_l2(qdot_interp[i-1], qdot_interp[i]),
                "linf_abs": float(np.max(np.abs(
                    qdot_interp[i-1]-qdot_interp[i]
                ))),
            })
            coarse, fine = records[i-1], records[i]
            order = np.argsort(coarse["x"])
            rho_coarse_on_fine = np.interp(
                fine["x"], coarse["x"][order],
                coarse["fields"]["rho_prime"][order]
            )
            delta_rho = fine["fields"]["rho_prime"]-rho_coarse_on_fine
            delta_Ut = fine["sensitivity_Ut_to_rho_prime"]*delta_rho
            delta_qdot = 2.0*fine["inputs"]["U"]*delta_Ut
            # Compare the first-order rho-prime contribution with the actual
            # cross-resolution Qdot difference on the same fine-grid nodes.
            # This is a decomposition diagnostic, not an independent truth test.
            coarse_order = np.argsort(coarse["x"])
            qdot_coarse_on_fine = np.interp(
                fine["x"], coarse["x"][coarse_order],
                coarse["qdot"][coarse_order]
            )
            actual_delta_qdot = fine["qdot"]-qdot_coarse_on_fine
            xfine = fine["x"]
            qcoord = ((xfine-np.min(xfine)) /
                      (np.max(xfine)-np.min(xfine)))
            interior_mask = (qcoord >= 0.05) & (qcoord <= 0.95)
            actual = actual_delta_qdot[interior_mask]
            predicted = delta_qdot[interior_mask]
            actual_norm = float(np.linalg.norm(actual))
            predicted_norm = float(np.linalg.norm(predicted))
            predicted_projection = float(
                np.dot(actual, predicted) /
                max(np.dot(predicted, predicted), 1.0e-300)
            )
            cosine_similarity = float(
                np.dot(actual, predicted) /
                max(actual_norm*predicted_norm, 1.0e-300)
            )
            residual = actual-predicted
            actual_vs_predicted = {
                "actual_delta_qdot_l2": actual_norm,
                "predicted_rho_prime_delta_qdot_l2": predicted_norm,
                "predicted_to_actual_norm_ratio": (
                    predicted_norm/max(actual_norm, 1.0e-300)
                ),
                "cosine_similarity": cosine_similarity,
                "least_squares_projection_coefficient": predicted_projection,
                "residual_after_subtracting_prediction_l2": float(
                    np.linalg.norm(residual)
                ),
                "residual_relative_to_actual_l2": float(
                    np.linalg.norm(residual)/max(actual_norm, 1.0e-300)
                ),
                "interpretation": (
                    "Same-grid comparison of the observed cross-resolution "
                    "Qdot difference with the first-order contribution from "
                    "rho-prime alone; remaining difference includes all other "
                    "state, RHS, interpolation, and nonlinear contributions."
                ),
            }
            masks = {
                "interior_5_to_95pct": (qcoord >= 0.05) & (qcoord <= 0.95),
                "left_5pct": qcoord <= 0.05,
                "right_5pct": qcoord >= 0.95,
            }
            regional = {}
            for region_name, mask in masks.items():
                regional[region_name] = {
                    "points": int(np.count_nonzero(mask)),
                    "delta_rho_prime_l2": float(np.linalg.norm(delta_rho[mask])),
                    "predicted_delta_Ut_l2": float(np.linalg.norm(delta_Ut[mask])),
                    "predicted_delta_Ut_linf": float(np.max(np.abs(delta_Ut[mask]))),
                    "predicted_delta_Qdot_l2": float(np.linalg.norm(delta_qdot[mask])),
                    "predicted_delta_Qdot_linf": float(np.max(np.abs(delta_qdot[mask]))),
                }
            density_gradient_propagation.append({
                "from_N": coarse["N_cheb"],
                "to_N": fine["N_cheb"],
                "same_grid_qdot_attribution": actual_vs_predicted,
                "regions": regional,
                "interpretation": (
                    "First-order local sensitivity estimate from the observed "
                    "cross-resolution rho-prime difference; not an error bound "
                    "or independent truth estimate."
                ),
            })
        results[-1]["cross_resolution_convergence_for_step_group"] = convergence
        results[-1]["qdot_cross_resolution_interior_5_to_95pct"] = qdot_comparisons
        results[-1]["density_gradient_error_propagation"] = density_gradient_propagation
        results[-1]["qdot_cancellation_conditions_by_resolution"] = [
            {"N_cheb": r["N_cheb"],
             "condition": r["qdot_cancellation_condition"],
             "qdot_l2": r["qdot_l2"]}
            for r in records
        ]

    report = {
        "experiment": "evolved-state spatial derivative audit",
        "resolutions": RESOLUTIONS,
        "step_counts": STEP_COUNTS,
        "mp_dps": MP_DPS,
        "common_interpolation_points": COMMON_POINTS,
        "scope": (
            "Short upstream RK4 evolutions from the Gaussian initial slice. "
            "Cross-resolution comparisons test convergence; boundary regions "
            "are reported separately. This does not cover long-time evolution "
            "or the excision grid."
        ),
        "original_compatibility_reference": 2.0e-10,
        "threshold_policy": "reported only; not a pass criterion",
        "upstream_solver_modified": False,
        "results": results,
    }
    print("GEOMETRIC_TANGENT_EVOLVED_DERIVATIVE_AUDIT=" +
          json.dumps(report, sort_keys=True))
    assert all(
        all(row["rhs_finite"].values())
        for row in results
    )
