"""Attribution audit for arithmetic errors in the instantaneous Q tangent.

All solver state, spectral derivatives, and RHS values remain upstream float64.
This test compares the float64 assembly and complex-step evaluation against
80-digit algebraic references made from those exact binary64 inputs. It does
not estimate errors already inherited from the float64 RHS or discretization.
"""
import json
import mpmath as mp
import numpy as np

from experimental.solver_loader import load_solver_definitions

RESOLUTIONS = (1024, 2048, 4096)
PERTURBATIONS = (0.0, 1.0e-3)
COMPLEX_STEPS = (1.0e-8, 1.0e-12, 1.0e-16, 1.0e-20, 1.0e-30, 1.0e-40, 1.0e-100)
MP_DPS = 80
INTERIOR = range(2, -2)


def _m(v):
    return mp.mpf(float(v))


def _norm_mp(v):
    return mp.sqrt(mp.fsum(x*x for x in v))


def _relative_mp(values, reference):
    diff = [_m(a) - b for a, b in zip(values, reference)]
    den = max(_norm_mp(reference), mp.mpf("1e-300"))
    return float(_norm_mp(diff) / den)


def _relative_float(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a-b) /
                 max(np.linalg.norm(a), np.linalg.norm(b), 1.0e-300))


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
    er = D @ e
    er_rhs = er.copy()
    er_rhs[0] = er_rhs[-1] = 0.0
    z = (x-np.min(x))/(np.max(x)-np.min(x))
    At = A*np.exp(epsilon*(z-0.5))
    Ut, Rt, Mt, _ = ns.system_dynamic_RK(
        U, R, M, At, G, e, er_rhs, D @ R, D @ U
    )
    Ut, Rt, Mt = [np.asarray(v, dtype=float) for v in (Ut, Rt, Mt)]

    idx = list(range(2, R.size-2))
    t64 = [[], [], []]
    chain64, quotient64 = [], []
    mp_terms = [[], [], []]
    mp_chain, mp_quotient = [], []
    cs64 = {h: [] for h in COMPLEX_STEPS}

    for i in idx:
        u, ut, m, mt, r, rt = map(_m, (U[i], Ut[i], M[i], Mt[i], R[i], Rt[i]))
        terms = (2*u*ut, -2*mt/r, 2*m*rt/(r*r))
        qref = mp.fsum(terms)
        qquot = 2*u*ut - 2*(mt*r-m*rt)/(r*r)
        for k in range(3):
            mp_terms[k].append(terms[k])
        mp_chain.append(qref)
        mp_quotient.append(qquot)

        a = 2.0*U[i]*Ut[i]
        b = -2.0*Mt[i]/R[i]
        c = 2.0*M[i]*Rt[i]/(R[i]*R[i])
        t64[0].append(a)
        t64[1].append(b)
        t64[2].append(c)
        chain64.append((a+b)+c)
        quotient64.append(
            2.0*U[i]*Ut[i]
            - 2.0*(Mt[i]*R[i]-M[i]*Rt[i])/(R[i]*R[i])
        )
        for h in COMPLEX_STEPS:
            uc = complex(U[i], h*Ut[i])
            rc = complex(R[i], h*Rt[i])
            mc = complex(M[i], h*Mt[i])
            q = 1.0 + uc*uc - 2.0*mc/rc
            cs64[h].append(q.imag/h)

    result = {
        "N_cheb": n_cheb,
        "epsilon": float(epsilon),
        "grid_nodes": int(x.size),
        "source_sha256": ns.__source_sha256__,
        "precision_digits": MP_DPS,
        "term_float64_vs_mp_relative_l2": {
            name: _relative_mp(t64[k], mp_terms[k])
            for k, name in enumerate(("2UUt", "-2Mt/R", "2MRt/R2"))
        },
        "chain_float64_vs_mp_relative_l2": _relative_mp(chain64, mp_chain),
        "quotient_float64_vs_mp_relative_l2": _relative_mp(quotient64, mp_quotient),
        "chain_float64_vs_quotient_float64_relative_l2": _relative_float(chain64, quotient64),
        "mp_chain_vs_mp_quotient_relative_l2": float(
            _norm_mp([a-b for a,b in zip(mp_chain, mp_quotient)])
            / max(_norm_mp(mp_chain), _norm_mp(mp_quotient), mp.mpf("1e-300"))
        ),
        "complex_step_vs_mp_chain_relative_l2": {
            str(h): _relative_mp(cs64[h], mp_chain) for h in COMPLEX_STEPS
        },
        "complex_step_vs_float64_chain_relative_l2": {
            str(h): _relative_float(cs64[h], chain64) for h in COMPLEX_STEPS
        },
        "complex_step_vs_mp_chain_linf_abs": {
            str(h): float(max(abs(_m(v)-r) for v,r in zip(cs64[h], mp_chain)))
            for h in COMPLEX_STEPS
        },
        "interpretation_limit": (
            "MP references use exact binary64 state and RHS samples. "
            "They isolate algebraic evaluation/assembly only; upstream "
            "initial-data, spectral-derivative and RHS errors remain unmeasured."
        ),
    }
    return result


def test_geometric_tangent_attribution_audit():
    mp.mp.dps = MP_DPS
    results = [
        _calculate(n, eps)
        for eps in PERTURBATIONS
        for n in RESOLUTIONS
    ]
    report = {
        "experiment": "arithmetic attribution of Q tangent discrepancy",
        "resolutions": RESOLUTIONS,
        "perturbations": PERTURBATIONS,
        "complex_steps": COMPLEX_STEPS,
        "mpmath_dps": MP_DPS,
        "results": results,
        "original_compatibility_reference": 2.0e-10,
        "threshold_policy": "reported only; unchanged; not a pass criterion",
        "upstream_solver_modified": False,
    }
    print("GEOMETRIC_TANGENT_ATTRIBUTION_AUDIT=" +
          json.dumps(report, sort_keys=True))
    assert all(np.isfinite(row["chain_float64_vs_mp_relative_l2"])
               for row in results)
