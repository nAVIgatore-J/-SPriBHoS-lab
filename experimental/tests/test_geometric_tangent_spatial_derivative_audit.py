"""Independent spatial-derivative audit on the analytic initial-data slice.

The Chebyshev operator is tested against closed-form derivatives of the
Gaussian curvature profile and the initial rho, R and U profiles. A second
RHS evaluation substitutes those analytic initial derivatives into the
unchanged upstream RHS. This is not a validation of derivatives on evolved
states or of the full time integrator.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions

RESOLUTIONS = (1024, 2048, 4096)
LAPSE_PERTURBATIONS = (0.0, 1.0e-3)
INTERIOR = slice(2, -2)


def _rel_l2(a, b):
    a = np.asarray(a, dtype=float)[INTERIOR]
    b = np.asarray(b, dtype=float)[INTERIOR]
    return float(np.linalg.norm(a-b) /
                 max(np.linalg.norm(a), np.linalg.norm(b), 1.0e-300))


def _linf_abs(a, b):
    return float(np.max(np.abs(
        np.asarray(a, dtype=float)[INTERIOR] -
        np.asarray(b, dtype=float)[INTERIOR]
    )))


def _calculate(n_cheb, lapse_epsilon):
    ns = load_solver_definitions(n_cheb=n_cheb, dt0=1.0e-4)
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    rm = float(ns.rmww)
    w = float(ns.w)
    eps2 = float(ns.epsrr)**2
    H = float(ns.H_bI)
    eb = float(ns.e_bI)

    amp = float(ns.A_versus_threshold(x, w, 2.0/3.0, rm))
    gaussian = np.exp(-(x/rm)**2)
    K = amp*gaussian
    K1 = -2.0*x/(rm**2)*K
    K2 = ((4.0*x*x)/(rm**4) - 2.0/(rm**2))*K

    # Closed-form derivatives of the initial perturbation profiles.
    c_e = 3.0*(1.0+w)/(5.0+3.0*w)
    de = c_e*(K + x*K1/3.0)*rm**2
    de1 = c_e*rm**2*(4.0*K1/3.0 + x*K2/3.0)

    c_u = -rm**2/(5.0+3.0*w)
    du = c_u*K
    du1 = c_u*K1

    c_r_e = -w/((1.0+3.0*w)*(1.0+w))
    c_r_u = 1.0/(1.0+3.0*w)
    dr = c_r_e*de + c_r_u*du
    dr1 = c_r_e*de1 + c_r_u*du1

    rho = eb*(1.0 + de*eps2)
    R = x*(1.0 + dr*eps2)
    U = H*R*(1.0 + du*eps2)
    rho1_exact = eb*de1*eps2
    R1_exact = 1.0 + (dr + x*dr1)*eps2
    U1_exact = H*(R1_exact*(1.0 + du*eps2) + R*du1*eps2)

    # Independently computed spectral derivatives.
    K1_spec = D @ K
    K2_spec = D @ K1
    rho1_spec = D @ rho
    R1_spec = D @ R
    U1_spec = D @ U

    # Upstream boundary convention for rho derivative.
    rho1_rhs = rho1_spec.copy()
    rho1_rhs[0] = rho1_rhs[-1] = 0.0
    rho1_exact_rhs = rho1_exact.copy()
    rho1_exact_rhs[0] = rho1_exact_rhs[-1] = 0.0

    # Initial static fields from upstream; lapse perturbation as in prior audits.
    _, _, _, _, _, G = ns.initial_conditions(
        ns.epsrr, de, du, -3.0*(1.0+w)*du, dr
    )
    _, _, _, _, _, A = ns.initial_conditions(
        ns.epsrr, de, du, -3.0*(1.0+w)*du, dr
    )
    z = (x-np.min(x))/(np.max(x)-np.min(x))
    At = np.asarray(A, dtype=float)*np.exp(lapse_epsilon*(z-0.5))

    # Use unchanged upstream RHS, changing only derivative inputs.
    rhs_spec = ns.system_dynamic_RK(
        U, R, np.asarray(ns.initial_conditions(
            ns.epsrr, de, du, -3.0*(1.0+w)*du, dr
        )[4], dtype=float),
        At, np.asarray(G, dtype=float), rho,
        rho1_rhs, R1_spec, U1_spec
    )
    rhs_exact = ns.system_dynamic_RK(
        U, R, np.asarray(ns.initial_conditions(
            ns.epsrr, de, du, -3.0*(1.0+w)*du, dr
        )[4], dtype=float),
        At, np.asarray(G, dtype=float), rho,
        rho1_exact_rhs, R1_exact, U1_exact
    )
    rhs_names = ("Ut", "Rt", "Mt", "et")
    rhs_diff = {
        name: _rel_l2(a, b)
        for name, a, b in zip(rhs_names, rhs_spec, rhs_exact)
    }

    return {
        "N_cheb": n_cheb,
        "lapse_epsilon": float(lapse_epsilon),
        "grid_nodes": int(x.size),
        "source_sha256": ns.__source_sha256__,
        "analytic_derivative_errors_relative_l2": {
            "K_prime": _rel_l2(K1_spec, K1),
            "K_double_prime_via_D_of_K_prime": _rel_l2(K2_spec, K2),
            "rho_prime": _rel_l2(rho1_spec, rho1_exact),
            "R_prime": _rel_l2(R1_spec, R1_exact),
            "U_prime": _rel_l2(U1_spec, U1_exact),
        },
        "analytic_derivative_errors_linf_abs": {
            "K_prime": _linf_abs(K1_spec, K1),
            "K_double_prime_via_D_of_K_prime": _linf_abs(K2_spec, K2),
            "rho_prime": _linf_abs(rho1_spec, rho1_exact),
            "R_prime": _linf_abs(R1_spec, R1_exact),
            "U_prime": _linf_abs(U1_spec, U1_exact),
        },
        "rhs_spectral_derivatives_vs_analytic_derivatives_relative_l2": rhs_diff,
        "interior_slice": "2:-2",
        "interpretation_limit": (
            "Analytic references apply only to the Gaussian initial-data slice. "
            "They do not validate derivatives of evolved fields, excision grids, "
            "interpolation, or time integration."
        ),
    }


def test_geometric_tangent_spatial_derivative_audit():
    results = [
        _calculate(n, eps)
        for eps in LAPSE_PERTURBATIONS
        for n in RESOLUTIONS
    ]
    report = {
        "experiment": "independent spatial derivative audit on analytic initial data",
        "resolutions": RESOLUTIONS,
        "lapse_perturbations": LAPSE_PERTURBATIONS,
        "results": results,
        "original_compatibility_reference": 2.0e-10,
        "threshold_policy": "reported only; not a pass criterion",
        "upstream_solver_modified": False,
    }
    print("GEOMETRIC_TANGENT_SPATIAL_DERIVATIVE_AUDIT=" +
          json.dumps(report, sort_keys=True))
    assert all(
        np.isfinite(value)
        for row in results
        for value in row["analytic_derivative_errors_relative_l2"].values()
    )
