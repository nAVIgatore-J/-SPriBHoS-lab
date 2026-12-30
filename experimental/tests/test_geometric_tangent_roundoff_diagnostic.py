"""Roundoff/conditioning diagnosis for the instantaneous Q tangent.

This is a diagnostic experiment, not a relaxed replacement for the compatibility
test. It sweeps complex-step sizes and compares independent quotient assembly
in float64 and extended precision. No upstream code is changed.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions

N = 1024
PERTURBATIONS = (0.0, 1.0e-3)
STEPS = (1.0e-8, 1.0e-12, 1.0e-16, 1.0e-20,
         1.0e-30, 1.0e-40, 1.0e-100)


def _rel(a, b, sl):
    aa, bb = np.asarray(a)[sl], np.asarray(b)[sl]
    return float(np.linalg.norm(aa-bb) /
                 max(np.linalg.norm(aa), np.linalg.norm(bb), 1.e-300))


def _q(U, R, M):
    ratio = np.zeros_like(R, dtype=np.result_type(R, M))
    ratio[:-1] = M[:-1] / R[:-1]
    return 1.0 + U**2 - 2.0*ratio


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
    Ut, Rt, Mt, et = ns.system_dynamic_RK(
        U, R, M, At, G, e, er_rhs, Rr, Ur)

    sl = slice(2, -2)
    qdot_chain = 2.0*U*Ut - 2.0*Mt/R
    qdot_chain[:-1] += 2.0*M[:-1]*Rt[:-1]/R[:-1]**2
    qdot_chain[-1] = 2.0*U[-1]*Ut[-1]

    ratio_dot64 = np.zeros_like(R)
    ratio_dot64[:-1] = (Mt[:-1]/R[:-1]
        - (M[:-1]/R[:-1])*(Rt[:-1]/R[:-1]))
    qdot_quotient64 = 2.0*U*Ut - 2.0*ratio_dot64

    ld = np.longdouble
    ratio_dot_ld = np.zeros(R.shape, dtype=ld)
    ratio_dot_ld[:-1] = (Mt[:-1].astype(ld)/R[:-1].astype(ld)
        - (M[:-1].astype(ld)/R[:-1].astype(ld))
          *(Rt[:-1].astype(ld)/R[:-1].astype(ld)))
    qdot_quotient_ld = (2*U.astype(ld)*Ut.astype(ld)
                        - 2*ratio_dot_ld)

    sweep = []
    for h in STEPS:
        qh = _q(U.astype(complex)+1j*h*Ut,
                R.astype(complex)+1j*h*Rt,
                M.astype(complex)+1j*h*Mt)
        qdot_cs = np.imag(qh)/h
        diff = np.abs((qdot_chain-qdot_cs)[sl])
        local = int(np.argmax(diff)) + 2
        sweep.append({
            "h": h,
            "complex_step_rel_l2_vs_chain": _rel(qdot_chain, qdot_cs, sl),
            "complex_step_linf_abs": float(np.max(diff)),
            "max_error_node_index": local,
            "complex_step_rel_l2_vs_quotient64": _rel(
                qdot_quotient64, qdot_cs, sl),
        })

    return {
        "epsilon": float(epsilon),
        "chain_rel_l2_vs_quotient64": _rel(qdot_chain, qdot_quotient64, sl),
        "chain_rel_l2_vs_quotient_longdouble": _rel(
            qdot_chain, qdot_quotient_ld, sl),
        "quotient64_rel_l2_vs_longdouble": _rel(
            qdot_quotient64, qdot_quotient_ld, sl),
        "chain_l2": float(np.linalg.norm(qdot_chain[sl])),
        "quotient64_l2": float(np.linalg.norm(qdot_quotient64[sl])),
        "quotient_longdouble_l2": float(np.linalg.norm(qdot_quotient_ld[sl])),
        "all_finite": bool(all(np.all(np.isfinite(v)) for v in (
            qdot_chain, qdot_quotient64, qdot_quotient_ld))),
        "complex_step_sweep": sweep,
    }


def test_geometric_tangent_roundoff_diagnostic():
    results = [_one(eps) for eps in PERTURBATIONS]
    print("GEOMETRIC_TANGENT_ROUNDOFF_DIAGNOSTIC="+json.dumps({
        "N": N,
        "domain": "interior nodes 2:-2",
        "complex_step_sizes": STEPS,
        "results": results,
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
        "purpose": "diagnostic only; no compatibility threshold changed",
    }, sort_keys=True))
    assert all(r["all_finite"] for r in results)
