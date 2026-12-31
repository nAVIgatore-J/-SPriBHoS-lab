"""RHS arithmetic propagation audit for the instantaneous geometric Q tangent.

The upstream RHS is evaluated unchanged in float64. An independent mpmath
reference re-evaluates the same RHS formulas from the exact binary64 primitive
inputs (including already-computed spectral derivatives). This isolates RHS
formula-evaluation arithmetic, not discretization or state-generation error.
"""
import json
import mpmath as mp
import numpy as np

from experimental.solver_loader import load_solver_definitions

RESOLUTIONS = (1024, 2048, 4096)
PERTURBATIONS = (0.0, 1.0e-3)
MP_DPS = 80


def _m(v):
    return mp.mpf(float(v))


def _norm(v):
    return mp.sqrt(mp.fsum(x*x for x in v))


def _rel_float_to_mp(values, reference):
    delta = [_m(a)-b for a, b in zip(values, reference)]
    return float(_norm(delta) / max(_norm(reference), mp.mpf("1e-300")))


def _rel_mp(a, b):
    return float(_norm([x-y for x, y in zip(a, b)]) /
                 max(_norm(a), _norm(b), mp.mpf("1e-300")))


def _calculate(n_cheb, epsilon):
    ns = load_solver_definitions(n_cheb=n_cheb, dt0=1.0e-4)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww
    )
    e, R, U, A, M, G = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    e, R, U, A, M, G = [
        np.asarray(v, dtype=float) for v in (e, R, U, A, M, G)
    ]
    de_dr = D @ e
    de_rhs = de_dr.copy()
    de_rhs[0] = de_rhs[-1] = 0.0
    dR = D @ R
    dU = D @ U
    z = (x-np.min(x))/(np.max(x)-np.min(x))
    At = A*np.exp(epsilon*(z-0.5))

    # Actual, unchanged upstream float64 RHS evaluation.
    Ut64, Rt64, Mt64, _ = ns.system_dynamic_RK(
        U, R, M, At, G, e, de_rhs, dR, dU
    )
    Ut64, Rt64, Mt64 = [
        np.asarray(v, dtype=float) for v in (Ut64, Rt64, Mt64)
    ]

    rhs_mp = [[], [], []]
    q_mp_full, q_mp_hybrid = [], []
    q64 = []
    idx = range(2, R.size-2)
    w = _m(ns.w)
    pi = mp.pi

    for i in idx:
        u, r, m = map(_m, (U[i], R[i], M[i]))
        lapse, gamma, rho = map(_m, (At[i], G[i], e[i]))
        rho_r, r_r, u_r = map(_m, (de_rhs[i], dR[i], dU[i]))

        # Re-evaluate the exact upstream system_dynamic_RK formulas in MP.
        ut_mp = -lapse * (
            4*pi*r*w*rho + m/(r*r)
            + (w/(1+w))*(rho_r*gamma**2)/(rho*r_r)
        )
        rt_mp = u*lapse
        mt_mp = -lapse*4*pi*w*rho*u*r*r

        for target, value in zip(rhs_mp, (ut_mp, rt_mp, mt_mp)):
            target.append(value)

        ut64, rt64, mt64 = map(_m, (Ut64[i], Rt64[i], Mt64[i]))
        q_mp_full.append(mp.fsum((2*u*ut_mp, -2*mt_mp/r,
                                  2*m*rt_mp/(r*r))))
        q_mp_hybrid.append(mp.fsum((2*u*ut64, -2*mt64/r,
                                    2*m*rt64/(r*r))))
        q64.append((2.0*U[i]*Ut64[i] - 2.0*Mt64[i]/R[i])
                   + 2.0*M[i]*Rt64[i]/(R[i]*R[i]))

    rhs64 = [Ut64[2:-2], Rt64[2:-2], Mt64[2:-2]]
    rhs_errors = {
        name: _rel_float_to_mp(rhs64[k], rhs_mp[k])
        for k, name in enumerate(("Ut", "Rt", "Mt"))
    }
    return {
        "N_cheb": n_cheb,
        "epsilon": float(epsilon),
        "source_sha256": ns.__source_sha256__,
        "rhs_float64_vs_mp_relative_l2": rhs_errors,
        "q_tangent_float64_vs_mp_full_rhs_relative_l2":
            _rel_float_to_mp(q64, q_mp_full),
        "q_tangent_mp_assembly_float64_rhs_vs_mp_full_rhs_relative_l2":
            _rel_mp(q_mp_hybrid, q_mp_full),
        "q_tangent_float64_assembly_vs_mp_assembly_same_float64_rhs_relative_l2":
            _rel_float_to_mp(q64, q_mp_hybrid),
        "interpretation_limit": (
            "MP recomputes RHS algebra from the same binary64 state, lapse, "
            "density, metric factor and already-computed spectral derivatives. "
            "It does not measure errors in those inputs, spectral discretization, "
            "initial data, or time evolution."
        ),
    }


def test_geometric_tangent_rhs_propagation_audit():
    mp.mp.dps = MP_DPS
    results = [
        _calculate(n, eps)
        for eps in PERTURBATIONS
        for n in RESOLUTIONS
    ]
    report = {
        "experiment": "RHS arithmetic and Q-tangent error propagation",
        "resolutions": RESOLUTIONS,
        "perturbations": PERTURBATIONS,
        "mpmath_dps": MP_DPS,
        "results": results,
        "original_compatibility_reference": 2.0e-10,
        "threshold_policy": "reported only; not a pass criterion",
        "upstream_solver_modified": False,
    }
    print("GEOMETRIC_TANGENT_RHS_PROPAGATION_AUDIT=" +
          json.dumps(report, sort_keys=True))
    assert all(
        np.isfinite(row["q_tangent_float64_vs_mp_full_rhs_relative_l2"])
        for row in results
    )
