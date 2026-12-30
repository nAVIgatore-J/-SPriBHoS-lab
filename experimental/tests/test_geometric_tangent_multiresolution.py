"""Multiresolution decomposition of the instantaneous geometric Q tangent.

Diagnostic only: the upstream solver is loaded through solver_loader and is
never edited. The original 2e-10 compatibility reference is reported, not
changed or used as a pass criterion.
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


def _relative_l2(a, b):
    a = np.asarray(a)[INTERIOR]
    b = np.asarray(b)[INTERIOR]
    return float(np.linalg.norm(a - b) /
                 max(np.linalg.norm(a), np.linalg.norm(b), 1.0e-300))


def _linf(a):
    return float(np.max(np.abs(np.asarray(a)[INTERIOR])))


def _q(U, R, M):
    ratio = np.zeros(R.shape, dtype=np.result_type(U, R, M))
    # The centre has R=0. Exclude it before division; no divide-then-overwrite.
    ratio[:-1] = M[:-1] / R[:-1]
    return 1.0 + U**2 - 2.0 * ratio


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
    Ur = D @ U
    Rr = D @ R
    er_rhs = er.copy()
    er_rhs[0] = er_rhs[-1] = 0.0

    z = (x - np.min(x)) / (np.max(x) - np.min(x))
    At = A * np.exp(epsilon * (z - 0.5))
    Ut, Rt, Mt, et = ns.system_dynamic_RK(
        U, R, M, At, G, e, er_rhs, Rr, Ur
    )
    Ut, Rt, Mt = [np.asarray(v, dtype=float) for v in (Ut, Rt, Mt)]

    # Decompose dQ/dt = 2 U Ut - 2 Mt/R + 2 M Rt/R^2.
    term_u = np.zeros_like(R)
    term_m = np.zeros_like(R)
    term_r = np.zeros_like(R)
    valid = np.arange(R.size) < (R.size - 1)
    term_u[valid] = 2.0 * U[valid] * Ut[valid]
    term_m[valid] = -2.0 * Mt[valid] / R[valid]
    term_r[valid] = 2.0 * M[valid] * Rt[valid] / R[valid]**2
    qdot_chain = term_u + term_m + term_r

    # Independent quotient-rule assembly of d(M/R)/dt.
    ratio = np.zeros_like(R)
    ratio_dot = np.zeros_like(R)
    ratio[valid] = M[valid] / R[valid]
    ratio_dot[valid] = (
        Mt[valid] / R[valid]
        - ratio[valid] * Rt[valid] / R[valid]
    )
    qdot_quotient = 2.0 * U * Ut - 2.0 * ratio_dot

    # Complex-step directional derivative of Q along (Ut, Rt, Mt).
    h = 1.0e-20
    q_complex = _q(
        U.astype(complex) + 1j * h * Ut,
        R.astype(complex) + 1j * h * Rt,
        M.astype(complex) + 1j * h * Mt,
    )
    qdot_complex = np.imag(q_complex) / h

    arrays = {
        "term_2UUt": term_u,
        "term_minus_2Mt_over_R": term_m,
        "term_2MRt_over_R2": term_r,
        "qdot_chain_sum": qdot_chain,
        "qdot_quotient": qdot_quotient,
        "qdot_complex_step": qdot_complex,
    }
    for name, value in arrays.items():
        if not np.all(np.isfinite(value[INTERIOR])):
            raise AssertionError(f"non-finite interior values in {name}")

    result = {
        "N_cheb": n_cheb,
        "grid_nodes": int(x.size),
        "epsilon": float(epsilon),
        "source_sha256": ns.__source_sha256__,
        "terms": {
            name: {
                "l2": float(np.linalg.norm(value[INTERIOR])),
                "linf": _linf(value),
                "relative_l2_vs_chain_sum": _relative_l2(value, qdot_chain),
            }
            for name, value in arrays.items()
        },
        "chain_vs_quotient_relative_l2": _relative_l2(
            qdot_chain, qdot_quotient
        ),
        "complex_step_vs_chain_relative_l2": _relative_l2(
            qdot_complex, qdot_chain
        ),
        "complex_step_vs_chain_linf_abs": float(
            np.max(np.abs((qdot_complex - qdot_chain)[INTERIOR]))
        ),
    }

    # Keep physical coordinate and arrays for cross-resolution interpolation.
    order = np.argsort(x)
    return result, x[order], {
        name: np.asarray(value)[order] for name, value in arrays.items()
    }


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
        previous_n = records[i - 1][0]["N_cheb"]
        current_n = records[i][0]["N_cheb"]
        fields = {}
        for name in names:
            a = interpolated[i - 1][name]
            b = interpolated[i][name]
            fields[name] = {
                "relative_l2": float(
                    np.linalg.norm(a - b) /
                    max(np.linalg.norm(a), np.linalg.norm(b), 1.0e-300)
                ),
                "linf_abs": float(np.max(np.abs(a - b))),
            }
        comparisons.append({
            "from_N_cheb": previous_n,
            "to_N_cheb": current_n,
            "fields": fields,
        })
    return comparisons


def test_geometric_tangent_multiresolution_diagnostic():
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
        str(w.message) for w in caught
        if issubclass(w.category, RuntimeWarning)
    ]
    report = {
        "resolutions": RESOLUTIONS,
        "perturbations": PERTURBATIONS,
        "common_interpolation_points": COMMON_POINTS,
        "interior_slice": "2:-2",
        "original_compatibility_reference": REFERENCE_COMPATIBILITY_THRESHOLD,
        "threshold_policy": "reported only; not modified or used to force pass",
        "results": results,
        "resolution_convergence": convergence,
        "runtime_warnings": runtime_warnings,
        "upstream_solver_modified": False,
    }
    print("GEOMETRIC_TANGENT_MULTIRESOLUTION=" +
          json.dumps(report, sort_keys=True))
    assert not runtime_warnings
