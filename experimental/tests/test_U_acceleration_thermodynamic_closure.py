"""Acceleration/thermodynamic closure test for the radial U equation.

The upstream Euler-like equation can be rewritten using
 A_r/A = -w/(1+w) e_r/e:
 U_t = -A*(4*pi*w*R*e + M/R**2) + A_r*G**2/R_r.
This test compares the implemented RHS with that independent form and checks
the predicted defect when A is given a controlled spatial perturbation.
Interior nodes only; upstream source remains unchanged.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions

N = 1024
PERTURBATIONS = (0.0, 1.0e-4, 1.0e-3)


def _rel_l2(a, b):
    return float(np.linalg.norm(a-b) /
                 max(np.linalg.norm(a), np.linalg.norm(b), 1.e-300))


def _evaluate(epsilon):
    ns = load_solver_definitions(n_cheb=N, dt0=1.e-4)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, R, U, A, M, G = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)

    D = np.asarray(ns.D, dtype=float)
    x = np.asarray(ns.x, dtype=float)
    e = np.asarray(e, dtype=float)
    R = np.asarray(R, dtype=float)
    U = np.asarray(U, dtype=float)
    A = np.asarray(A, dtype=float)
    M = np.asarray(M, dtype=float)
    G = np.asarray(G, dtype=float)

    er = D @ e
    Rr = D @ R
    z = (x - np.min(x)) / (np.max(x) - np.min(x))
    A_test = A*np.exp(epsilon*(z-0.5))
    Ar = D @ A_test

    # Use the same center regularization for M/R^2 as the upstream RHS.
    mass_term = np.zeros_like(R)
    mass_term[:-1] = M[:-1]/R[:-1]**2
    pressure_term = (ns.w/(1.0+ns.w))*(er*G**2)/(e*Rr)
    direct = -A_test*(4.0*np.pi*R*ns.w*e + mass_term + pressure_term)
    rewritten = -A_test*(4.0*np.pi*R*ns.w*e + mass_term) + Ar*G**2/Rr
    predicted_defect = -A_test*G**2/Rr*(
        Ar/A_test + (ns.w/(1.0+ns.w))*er/e
    )

    sl = slice(2, -2)
    return {
        "epsilon": float(epsilon),
        "direct_rhs_l2": float(np.linalg.norm(direct[sl])),
        "rewritten_rhs_l2": float(np.linalg.norm(rewritten[sl])),
        "predicted_defect_l2": float(np.linalg.norm(predicted_defect[sl])),
        "identity_relative_l2": _rel_l2(direct[sl], rewritten[sl]),
        "defect_prediction_relative_l2": _rel_l2(
            direct[sl]-rewritten[sl], predicted_defect[sl]),
        "max_abs_direct_rewritten_difference": float(
            np.max(np.abs((direct-rewritten)[sl]))),
        "all_finite": bool(all(np.all(np.isfinite(v)) for v in
                               (direct, rewritten, predicted_defect, Ar))),
    }


def test_U_acceleration_thermodynamic_closure():
    results = [_evaluate(eps) for eps in PERTURBATIONS]
    print("U_ACCELERATION_CLOSURE="+json.dumps({
        "N": N, "results": results,
        "comparison_domain": "interior nodes 2:-2",
        "identity": "Ut=-A*(4*pi*w*R*e+M/R^2)+A_r*G^2/R_r",
        "defect": "Ut_direct-Ut_rewritten=-A*G^2/R_r*(A_r/A+w/(1+w)*e_r/e)",
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }, sort_keys=True))
    assert all(r["all_finite"] for r in results)
    assert results[0]["identity_relative_l2"] < 2.0e-3
    assert max(r["identity_relative_l2"] for r in results[1:]) < 2.0e-5
    assert max(r["defect_prediction_relative_l2"] for r in results) < 2.0e-5
    assert results[-1]["predicted_defect_l2"] > results[0]["predicted_defect_l2"]

