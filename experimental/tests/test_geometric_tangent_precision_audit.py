"""Arithmetic-precision audit of the geometric Q tangent.

The upstream state and RHS are computed unchanged in float64. This experiment
then reconstructs the three algebraic tangent contributions from those exact
binary64 samples using mpmath, separating arithmetic cancellation from errors
already present in the solver inputs/RHS. It is diagnostic, not validation.
"""
import json
import math

import mpmath as mp
import numpy as np

from experimental.solver_loader import load_solver_definitions

RESOLUTIONS = (1024, 2048, 4096)
PERTURBATIONS = (0.0, 1.0e-3)
MP_DPS = 80
INTERIOR = slice(2, -2)
TERM_NAMES = ("2UUt", "-2Mt/R", "2MRt/R2")
REFERENCE_COMPATIBILITY_THRESHOLD = 2.0e-10


def _mpf(value):
    # mpmath converts a Python float from its exact binary value.
    return mp.mpf(float(value))


def _norm_mp(values):
    return mp.sqrt(mp.fsum(v * v for v in values))


def _rel_l2_mp(a, b):
    diff = [_mpf(x) - _mpf(y) for x, y in zip(a, b)]
    aa = [_mpf(x) for x in a]
    bb = [_mpf(y) for y in b]
    den = max(_norm_mp(aa), _norm_mp(bb), mp.mpf("1e-300"))
    return float(_norm_mp(diff) / den)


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
    Ut, Rt, Mt, _ = ns.system_dynamic_RK(
        U, R, M, At, G, e, er_rhs, D @ R, D @ U
    )
    Ut, Rt, Mt = [
        np.asarray(v, dtype=float) for v in (Ut, Rt, Mt)
    ]

    # Use only the same interior points as the previous cancellation audit.
    sl = range(2, R.size - 2)
    raw = []
    terms64 = [[], [], []]
    total64 = []
    fsum64 = []
    high_terms = [[], [], []]
    high_sum = []
    high_quotient = []
    for i in sl:
        u, ut, m, mt, r, rt = map(
            _mpf, (U[i], Ut[i], M[i], Mt[i], R[i], Rt[i])
        )
        t1 = 2 * u * ut
        t2 = -2 * mt / r
        t3 = 2 * m * rt / (r * r)
        exact_sum = mp.fsum((t1, t2, t3))
        quotient = 2 * u * ut - 2 * ((mt * r - m * rt) / (r * r))
        high_terms[0].append(t1)
        high_terms[1].append(t2)
        high_terms[2].append(t3)
        high_sum.append(exact_sum)
        high_quotient.append(quotient)

        a64 = 2.0 * U[i] * Ut[i]
        b64 = -2.0 * Mt[i] / R[i]
        c64 = 2.0 * M[i] * Rt[i] / (R[i] * R[i])
        terms64[0].append(a64)
        terms64[1].append(b64)
        terms64[2].append(c64)
        total64.append((a64 + b64) + c64)
        fsum64.append(math.fsum((a64, b64, c64)))

    high_sum64 = np.array([float(v) for v in high_sum])
    high_quotient64 = np.array([float(v) for v in high_quotient])
    naive64 = np.asarray(total64)
    compensated64 = np.asarray(fsum64)
    term_arrays64 = [np.asarray(v) for v in terms64]

    # Norms and errors are accumulated at 80 decimal digits from binary64
    # inputs. No solver evolution, differentiation, or RHS is recomputed here.
    mp_naive = [_mpf(v) for v in naive64]
    mp_comp = [_mpf(v) for v in compensated64]
    mp_sum64 = [_mpf(v) for v in high_sum64]
    mp_quot64 = [_mpf(v) for v in high_quotient64]
    err_naive = _norm_mp([a-b for a, b in zip(mp_naive, mp_sum64)])
    err_comp = _norm_mp([a-b for a, b in zip(mp_comp, mp_sum64)])
    den = max(_norm_mp(mp_sum64), mp.mpf("1e-300"))
    term_norms = [_norm_mp(v) for v in high_terms]
    total_norm = _norm_mp(high_sum)
    sum_term_norms = mp.fsum(term_norms)

    result = {
        "N_cheb": n_cheb,
        "epsilon": float(epsilon),
        "grid_nodes": int(x.size),
        "source_sha256": ns.__source_sha256__,
        "precision_digits": MP_DPS,
        "input_and_rhs_precision": "float64; exact binary64 values promoted to mpmath",
        "recomputed_in_multiprecision": [
            "three algebraic tangent terms",
            "their signed sum",
            "quotient-rule expression",
            "L2 norms and error accumulations"
        ],
        "high_precision_term_l2": {
            name: float(norm) for name, norm in zip(TERM_NAMES, term_norms)
        },
        "high_precision_signed_sum_l2": float(total_norm),
        "high_precision_cancellation_condition": float(
            sum_term_norms / max(total_norm, mp.mpf("1e-300"))
        ),
        "naive_float64_sum_relative_l2_error_vs_mp": float(err_naive / den),
        "compensated_fsum_relative_l2_error_vs_mp": float(err_comp / den),
        "float64_chain_vs_mp_relative_l2": _rel_l2_mp(naive64, high_sum64),
        "float64_compensated_vs_mp_relative_l2": _rel_l2_mp(
            compensated64, high_sum64
        ),
        "float64_quotient_vs_mp_quotient_relative_l2": _rel_l2_mp(
            np.asarray([
                2.0 * U[i] * Ut[i]
                - 2.0 * (Mt[i] * R[i] - M[i] * Rt[i]) / (R[i] * R[i])
                for i in sl
            ]),
            high_quotient64
        ),
        "mp_chain_vs_mp_quotient_relative_l2": float(
            _norm_mp([a-b for a, b in zip(high_sum, high_quotient)])
            / max(_norm_mp(high_sum), _norm_mp(high_quotient), mp.mpf("1e-300"))
        ),
        "float64_naive_vs_compensated_relative_l2": _rel_l2_mp(
            naive64, compensated64
        ),
        "compatibility_reference": REFERENCE_COMPATIBILITY_THRESHOLD,
    }
    return result


def test_geometric_tangent_precision_audit():
    mp.mp.dps = MP_DPS
    results = [
        _calculate(n, epsilon)
        for epsilon in PERTURBATIONS
        for n in RESOLUTIONS
    ]
    report = {
        "experiment": "arithmetic precision reconstruction of Q tangent",
        "resolutions": RESOLUTIONS,
        "perturbations": PERTURBATIONS,
        "mpmath_dps": MP_DPS,
        "results": results,
        "interpretation_limit": (
            "Only algebraic assembly is recomputed in multiprecision. "
            "Initial data, spectral derivatives, and system_dynamic_RK RHS "
            "remain float64; this cannot establish full-solver precision "
            "convergence or remove upstream discretization/RHS errors."
        ),
        "threshold_policy": "original reference retained; no tolerance changed",
        "upstream_solver_modified": False,
    }
    print("GEOMETRIC_TANGENT_PRECISION_AUDIT=" +
          json.dumps(report, sort_keys=True))
    assert all(
        np.isfinite(row["high_precision_signed_sum_l2"])
        for row in results
    )
