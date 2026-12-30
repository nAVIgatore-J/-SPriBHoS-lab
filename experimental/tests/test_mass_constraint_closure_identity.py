"""Independent test of the Misner-Sharp constraint propagation closure.

Checks the pointwise continuum identity
 C_t = -4*pi*A*e*(1+w)*U*R**2*R_r *
       (A_r/A + w/(1+w)*e_r/e)
against the direct derivative of the evolution RHS. A controlled spatial
perturbation of A breaks the closure and must produce the predicted residual.
Only interior nodes are compared to avoid imposed endpoint derivative values.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions

N = 1024
PERTURBATIONS = (0.0, 1.0e-4, 1.0e-3)


def _relative_l2(a, b, sl):
    aa = np.asarray(a, dtype=float)[sl]
    bb = np.asarray(b, dtype=float)[sl]
    return float(np.linalg.norm(aa-bb) /
                 max(np.linalg.norm(aa), np.linalg.norm(bb), 1.e-300))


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
    Ur = D @ U
    Rr = D @ R
    # Match the derivative convention used by computation() at endpoints.
    er_rhs = er.copy()
    er_rhs[0] = 0.0
    er_rhs[-1] = 0.0

    # A smooth, non-constant perturbation with a known spatial gradient.
    z = (x - np.min(x)) / (np.max(x) - np.min(x))
    f = z - 0.5
    A_test = A*np.exp(epsilon*f)
    Ar_over_A = (D @ A_test)/A_test

    Ut, Rt, Mt, et = ns.system_dynamic_RK(
        U, R, M, A_test, G, e, er_rhs, Rr, Ur
    )
    Mtr = D @ Mt
    Rtr = D @ Rt
    direct = Mtr - 4.0*np.pi*(
        et*R**2*Rr + 2.0*e*R*Rt*Rr + e*R**2*Rtr
    )
    predicted = -4.0*np.pi*A_test*e*(1.0+ns.w)*U*R**2*Rr*(
        Ar_over_A + (ns.w/(1.0+ns.w))*er/e
    )

    # Interior-only comparison: upstream explicitly overwrites e_r at both
    # endpoints, so the continuum derivative identity is not tested there.
    sl = slice(2, -2)
    return {
        "epsilon": float(epsilon),
        "direct_ct_l2": float(np.linalg.norm(direct[sl])),
        "predicted_ct_l2": float(np.linalg.norm(predicted[sl])),
        "identity_relative_l2": _relative_l2(direct, predicted, sl),
        "closure_factor_l2": float(np.linalg.norm(
            (Ar_over_A + (ns.w/(1.0+ns.w))*er/e)[sl]
        )),
        "max_abs_direct_ct": float(np.max(np.abs(direct[sl]))),
        "max_abs_predicted_ct": float(np.max(np.abs(predicted[sl]))),
        "all_finite": bool(all(np.all(np.isfinite(v)) for v in
                               (direct, predicted, A_test, Ar_over_A))),
    }


def test_mass_constraint_closure_identity():
    results = [_evaluate(eps) for eps in PERTURBATIONS]
    print("MASS_CONSTRAINT_CLOSURE="+json.dumps({
        "N": N,
        "results": results,
        "comparison_domain": "interior nodes 2:-2",
        "identity": "Ct=-4*pi*A*e*(1+w)*U*R^2*Rr*(Ar/A+w/(1+w)*er/e)",
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }, sort_keys=True))
    assert all(r["all_finite"] for r in results)
    # The unperturbed spectral profile has a small product/chain-rule
    # discretization residual; the deliberately perturbed cases must match
    # the analytic residual much more tightly.
    assert results[0]["identity_relative_l2"] < 2.0e-3
    assert max(r["identity_relative_l2"] for r in results[1:]) < 2.0e-5
    assert results[0]["predicted_ct_l2"] < results[-1]["predicted_ct_l2"]
    assert results[-1]["predicted_ct_l2"] > 1.0e-5


