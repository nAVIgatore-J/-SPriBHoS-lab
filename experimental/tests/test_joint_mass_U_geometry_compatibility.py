"""Joint instantaneous compatibility test for mass, acceleration and geometry.

At one common state, compare:
1) direct C_t with the analytic closure-defect formula;
2) the implemented U_t with its A-gradient rewrite;
3) the tangent derivative of Q=G^2 with a centered directional finite
   difference along (U_t,R_t,M_t).

This is a diagnostic identity test, not a time-evolution stability proof.
Upstream solver is never modified.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions

N = 1024
PERTURBATIONS = (0.0, 1.0e-3)
COMPLEX_STEP = 1.0e-20


def _rel(a, b, sl):
    aa, bb = np.asarray(a)[sl], np.asarray(b)[sl]
    return float(np.linalg.norm(aa-bb) /
                 max(np.linalg.norm(aa), np.linalg.norm(bb), 1.e-300))


def _q(U, R, M):
    ratio = np.zeros_like(R, dtype=np.result_type(R, M))
    ratio[:-1] = M[:-1]/R[:-1]
    return 1.0+U**2-2.0*ratio


def _one(epsilon):
    ns = load_solver_definitions(n_cheb=N, dt0=1.e-4)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, R, U, A, M, G = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)

    D = np.asarray(ns.D, dtype=float)
    x = np.asarray(ns.x, dtype=float)
    e, R, U, A, M, G = [np.asarray(v, dtype=float)
                        for v in (e, R, U, A, M, G)]
    er, Ur, Rr = D@e, D@U, D@R
    er_rhs = er.copy()
    er_rhs[0] = er_rhs[-1] = 0.0

    z = (x-np.min(x))/(np.max(x)-np.min(x))
    At = A*np.exp(epsilon*(z-0.5))
    Ar = D@At
    Ut, Rt, Mt, et = ns.system_dynamic_RK(
        U, R, M, At, G, e, er_rhs, Rr, Ur)

    # 1. Mass-constraint propagation.
    Ct_direct = D@Mt-4.0*np.pi*(
        et*R**2*Rr+2.0*e*R*Rt*Rr+e*R**2*(D@Rt))
    Ct_pred = -4.0*np.pi*At*e*(1.0+ns.w)*U*R**2*Rr*(
        Ar/At+(ns.w/(1.0+ns.w))*er/e)

    # 2. Acceleration equation in A-gradient form.
    mass = np.zeros_like(R)
    mass[:-1] = M[:-1]/R[:-1]**2
    U_rewrite = -At*(4.0*np.pi*ns.w*R*e+mass)+Ar*G**2/Rr

    # 3. Geometric tangent, checked against an independent finite difference.
    q0 = _q(U, R, M)
    qt_chain = 2.0*U*Ut-2.0*Mt/np.where(np.arange(N+1)==N, 1.0, R) 
    qt_chain[:-1] += 2.0*M[:-1]*Rt[:-1]/R[:-1]**2
    sl = slice(2, -2)
    # Complex-step directional derivative: avoids subtractive cancellation.
    q_complex = _q(U.astype(complex)+1j*COMPLEX_STEP*Ut,
                   R.astype(complex)+1j*COMPLEX_STEP*Rt,
                   M.astype(complex)+1j*COMPLEX_STEP*Mt)
    qt_complex = np.imag(q_complex)/COMPLEX_STEP

    # Algebraically independent quotient-rule evaluation of d(M/R)/dt.
    ratio_t = Mt/R-(M/R)*(Rt/R)
    qt_quotient = 2.0*U*Ut-2.0*ratio_t
    sl = slice(2, -2)

    return {
        "epsilon": float(epsilon),
        "mass_propagation_identity_rel_l2": _rel(Ct_direct, Ct_pred, sl),
        "mass_direct_ct_l2": float(np.linalg.norm(Ct_direct[sl])),
        "mass_predicted_ct_l2": float(np.linalg.norm(Ct_pred[sl])),
        "U_rewrite_rel_l2": _rel(Ut, U_rewrite, sl),
        "U_rhs_l2": float(np.linalg.norm(Ut[sl])),
        "G_squared_tangent_fd_scan": fd_scan,
        "G_squared_tangent_fd_best_rel_l2": min(v["relative_l2"] for v in fd_scan),
        "min_Q": float(np.min(q0[sl])),
        "all_finite": bool(all(np.all(np.isfinite(v)) for v in
                               (Ct_direct, Ct_pred, Ut, U_rewrite,
                                qt_chain, qt_complex, qt_quotient, q0))),
    }


def test_joint_mass_U_geometry_compatibility():
    results = [_one(eps) for eps in PERTURBATIONS]
    print("JOINT_MASS_U_GEOMETRY="+json.dumps({
        "N": N, "complex_step": COMPLEX_STEP, "results": results,
        "domain": "interior nodes 2:-2",
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }, sort_keys=True))
    assert all(r["all_finite"] and r["min_Q"] > 0.0 for r in results)
    assert results[0]["mass_propagation_identity_rel_l2"] < 2.e-3
    assert results[1]["mass_propagation_identity_rel_l2"] < 5.e-5
    assert max(r["U_rewrite_rel_l2"] for r in results) < 2.e-5
    assert max(r["G_squared_tangent_complex_step_rel_l2"] for r in results) < 2.e-10\n    assert max(r["G_squared_tangent_quotient_rel_l2"] for r in results) < 2.e-10



