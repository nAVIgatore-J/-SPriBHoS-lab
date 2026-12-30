"""Cancellation audit for the instantaneous geometric Q tangent.

Diagnostic only. It leaves the upstream solver untouched and reports, rather
than enforces, the original compatibility reference.
"""
import json
import warnings

import numpy as np

from experimental.solver_loader import load_solver_definitions

RESOLUTIONS = (1024, 2048, 4096)
PERTURBATIONS = (0.0, 1.0e-3)
REFERENCE_COMPATIBILITY_THRESHOLD = 2.0e-10
INTERIOR = slice(2, -2)
COMMON_POINTS = 512
TERM_NAMES = (
    "term_2UUt",
    "term_minus_2Mt_over_R",
    "term_2MRt_over_R2",
)


def _relative_l2(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.linalg.norm(a - b) /
                 max(np.linalg.norm(a), np.linalg.norm(b), 1.0e-300))


def _calculate(n_cheb, epsilon):
    ns = load_solver_definitions(n_cheb=n_cheb, dt0=1.0e-4)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0 / 3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp * kb, amp * kbd, ns.rmww
    )
    e, R, U, A, M, G = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm
    )

    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    e, R, U, A, M, G = [
        np.asarray(v, dtype=float) for v in (e, R, U, A, M, G)
    ]
    er = D @ e
    er_rhs = er.copy()
    er_rhs[0] = er_rhs[-1] = 0.0

    z = (x - np.min(x)) / (np.max(x) - np.min(x))
    At = A * np.exp(epsilon * (z - 0.5))
    Ut, Rt, Mt, et = ns.system_dynamic_RK(
        U, R, M, At, G, e, er_rhs, D @ R, D @ U
    )
    Ut, Rt, Mt = [
        np.asarray(v, dtype=float) for v in (Ut, Rt, Mt)
    ]

    # The upstream Chebyshev grid places the regularized centre at the last
    # index; match its convention by excluding that node before divisions.
    valid = np.arange(R.size) < (R.size - 1)
    terms = {
        "term_2UUt": np.zeros_like(R),
        "term_minus_2Mt_over_R": np.zeros_like(R),
        "term_2MRt_over_R2": np.zeros_like(R),
    }
    terms["term_2UUt"][valid] = 2.0 * U[valid] * Ut[valid]
    terms["term_minus_2Mt_over_R"][valid] = (
        -2.0 * Mt[valid] / R[valid]
    )
    terms["term_2MRt_over_R2"][valid] = (
        2.0 * M[valid] * Rt[valid] / R[valid]**2
    )
    total = sum(terms.values())
    qdot_quotient = (
        2.0 * U * Ut
        - 2.0 * np.divide(
            Mt * R - M * Rt, R**2,
            out=np.zeros_like(R), where=valid
        )
    )

    h = 1.0e-20
    ratio = np.zeros(R.shape, dtype=np.result_type(U, R, M, complex))
    ratio[valid] = (
        M[valid] / R[valid]
    )
    q_complex = np.zeros(R.shape, dtype=complex)
    q_complex[valid] = (
        1.0 + (U[valid].astype(complex) + 1j*h*Ut[valid])**2
        - 2.0 * (
            M[valid].astype(complex) + 1j*h*Mt[valid]
        ) / (R[valid].astype(complex) + 1j*h*Rt[valid])
    )
    # At the regularized centre the solver convention sets M/R to zero.
    q_complex[-1] = 1.0 + (
        U[-1] + 1j*h*Ut[-1]
    )**2
    qdot_complex = np.imag(q_complex) / h

    arrays = {**terms, "qdot_chain_sum": total,
              "qdot_quotient": qdot_quotient,
              "qdot_complex_step": qdot_complex}
    for name, value in arrays.items():
        if not np.all(np.isfinite(np.asarray(value)[INTERIOR])):
            raise AssertionError(f"non-finite interior values in {name}")

    abs_sum = sum(np.abs(terms[name]) for name in TERM_NAMES)
    abs_total = np.abs(total)
    # Avoid interpreting points where the signed sum is indistinguishable
    # from zero as a finite pointwise condition number.
    floor = 1.0e-12 * max(float(np.max(abs_sum[INTERIOR])), 1.0e-300)
    point_mask = INTERIOR
    point_abs_total = abs_total[point_mask]
    resolved_points = point_abs_total > floor
    ratio_points = (
        abs_sum[point_mask][resolved_points]
        / point_abs_total[resolved_points]
    )
    l2_total = float(np.linalg.norm(total[INTERIOR]))
    sum_term_l2 = sum(
        float(np.linalg.norm(terms[name][INTERIOR])) for name in TERM_NAMES
    )
    cancellation = {
        "global_l2_condition": float(sum_term_l2 / max(l2_total, 1e-300)),
        "sum_abs_terms_l2": float(np.linalg.norm(abs_sum[INTERIOR])),
        "signed_sum_l2": l2_total,
        "pointwise_abs_terms_over_abs_sum": {
            "floor": floor,
            "p50": float(np.percentile(ratio_points, 50)) if ratio_points.size else None,
            "p90": float(np.percentile(ratio_points, 90)) if ratio_points.size else None,
            "p99": float(np.percentile(ratio_points, 99)) if ratio_points.size else None,
            "max": float(np.max(ratio_points)) if ratio_points.size else None,
            "sample_count": int(ratio_points.size),
            "excluded_below_floor": int(point_abs_total.size - ratio_points.size),
        },
    }

    result = {
        "N_cheb": n_cheb,
        "grid_nodes": int(x.size),
        "epsilon": float(epsilon),
        "source_sha256": ns.__source_sha256__,
        "term_l2": {
            name: float(np.linalg.norm(terms[name][INTERIOR]))
            for name in TERM_NAMES
        },
        "term_linf": {
            name: float(np.max(np.abs(terms[name][INTERIOR])))
            for name in TERM_NAMES
        },
        "qdot_l2": l2_total,
        "cancellation": cancellation,
        "chain_vs_quotient_relative_l2": _relative_l2(
            total[INTERIOR], qdot_quotient[INTERIOR]
        ),
        "complex_step_vs_chain_relative_l2": _relative_l2(
            qdot_complex[INTERIOR], total[INTERIOR]
        ),
        "complex_step_vs_chain_linf_abs": float(np.max(np.abs(
            (qdot_complex - total)[INTERIOR]
        ))),
    }

    order = np.argsort(x)
    x_interior = x[order][INTERIOR]
    fields_interior = {
        name: np.asarray(value)[order][INTERIOR]
        for name, value in arrays.items()
    }
    return result, x_interior, fields_interior


def _resolution_comparison(records):
    lo = max(float(x[0]) for _, x, _ in records)
    hi = min(float(x[-1]) for _, x, _ in records)
    grid = np.linspace(lo, hi, COMMON_POINTS)
    names = tuple(records[0][2])
    interpolated = []
    for _, x, fields in records:
        interpolated.append({
            name: np.interp(grid, x, fields[name]) for name in names
        })

    comparisons = []
    for i in range(1, len(records)):
        fields = {}
        for name in names:
            a = interpolated[i - 1][name]
            b = interpolated[i][name]
            fields[name] = {
                "relative_l2": _relative_l2(a, b),
                "linf_abs": float(np.max(np.abs(a - b))),
            }
        comparisons.append({
            "from_N_cheb": records[i - 1][0]["N_cheb"],
            "to_N_cheb": records[i][0]["N_cheb"],
            "fields": fields,
        })
    return comparisons


def test_geometric_tangent_cancellation_audit():
    results = []
    convergence = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for epsilon in PERTURBATIONS:
            records = [_calculate(n, epsilon) for n in RESOLUTIONS]
            results.extend(item[0] for item in records)
            convergence.append({
                "epsilon": float(epsilon),
                "comparisons": _resolution_comparison(records),
            })

    runtime_warnings = [
        {
            "message": str(w.message),
            "filename": str(w.filename),
            "lineno": int(w.lineno),
        }
        for w in caught if issubclass(w.category, RuntimeWarning)
    ]
    report = {
        "resolutions": RESOLUTIONS,
        "perturbations": PERTURBATIONS,
        "common_interpolation_points": COMMON_POINTS,
        "interpolation_domain": "interior nodes only; two nodes removed at each edge",
        "original_compatibility_reference": REFERENCE_COMPATIBILITY_THRESHOLD,
        "threshold_policy": "reported only; not modified or used to force pass",
        "results": results,
        "resolution_convergence": convergence,
        "runtime_warnings": runtime_warnings,
        "upstream_solver_modified": False,
    }
    print("GEOMETRIC_TANGENT_CANCELLATION_AUDIT=" +
          json.dumps(report, sort_keys=True))
    # Warnings are retained with source locations for diagnosis. The test
    # fails only on non-finite measured interior fields above.
