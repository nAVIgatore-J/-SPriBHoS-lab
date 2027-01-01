"""Decompose the initial Misner--Sharp residual into initial-data terms.

No upstream changes. Uses the exact algebraic form of M in initial_conditions
and the same discrete derivative matrix to separate profile-gradient,
amplitude-mismatch, and spectral product-rule contributions.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions

N_VALUES = (1024, 2048, 4096)
DT0 = 6.25e-5
BINS = ((0., 1.), (1., 5.), (5., 10.), (10., 20.),
        (20., 50.), (50., 100.), (100., 180.))


def _norm(a, mask):
    return float(np.linalg.norm(np.asarray(a)[mask]))


def _local_derivative(x, y, window):
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = np.empty_like(y)
    half = window // 2
    for i in range(len(x)):
        lo = max(0, min(i-half, len(x)-window))
        xx, yy = x[lo:lo+window], y[lo:lo+window]
        scale = max(float(np.max(np.abs(xx-x[i]))), 1e-30)
        coeff = np.polynomial.polynomial.polyfit(
            (xx-x[i])/scale, yy, min(8, window-1))
        out[i] = coeff[1]/scale
    return out


def _diagnose(n):
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    x = np.asarray(ns.x, float)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, R, U, A, M, G = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm)
    arrays = [np.asarray(v, float) for v in (e, R, M, de, dm)]
    e, R, M, de, dm = arrays
    D = np.asarray(ns.D, float)
    Rp = D @ R
    dmp = D @ dm
    Mp_direct = D @ M
    eb, eps = float(ns.e_bI), float(ns.epsrr)

    # Exact product-rule derivative of the algebraic M initialization:
    # M=(4*pi/3)*eb*(1+dm*eps^2)*R^3.
    Mp_product = (4.*np.pi/3.)*eb*(
        (eps**2)*dmp*R**3 + (1.+dm*eps**2)*3.*R**2*Rp)
    rhs = 4.*np.pi*e*R**2*Rp
    residual_direct = Mp_direct-rhs
    residual_product = Mp_product-rhs

    # Algebraic decomposition of residual_product:
    # gradient of dm, plus mismatch between dm and de.
    term_gradient = (4.*np.pi/3.)*eb*(eps**2)*dmp*R**3
    term_amplitude = 4.*np.pi*eb*(eps**2)*(dm-de)*R**2*Rp
    residual_sum = term_gradient+term_amplitude
    product_rule_defect = Mp_direct-Mp_product

    core = np.zeros(len(x), bool)
    core[2:-2] = True
    rows = []
    for lo, hi in BINS:
        mask = core & (x >= lo) & (x < hi)
        if not np.any(mask):
            continue
        denom = max(_norm(Mp_direct,mask)+_norm(rhs,mask),1e-300)
        rows.append({
            "r_range":[lo,hi],
            "direct_residual_relative_l2":_norm(residual_direct,mask)/denom,
            "product_residual_relative_l2":_norm(residual_product,mask)/denom,
            "gradient_term_relative_l2":_norm(term_gradient,mask)/denom,
            "amplitude_term_relative_l2":_norm(term_amplitude,mask)/denom,
            "product_rule_defect_relative_l2":_norm(product_rule_defect,mask)/denom,
        })

    epsilon_sweep = []
    for eps_test in (0.025, 0.05, 0.1):
        ee, RR, UU, AA, MM, GG = ns.initial_conditions(
            eps_test, de, dr, du, da, dm)
        ee, RR, MM = (np.asarray(v,float) for v in (ee,RR,MM))
        RRp = D @ RR
        MMp = D @ MM
        rrhs = 4.*np.pi*ee*RR**2*RRp
        rres = MMp-rrhs
        # Product-rule form, independently separating the two O(eps^2) terms.
        gterm = (4.*np.pi/3.)*eb*(eps_test**2)*(D@dm)*RR**3
        aterm = 4.*np.pi*eb*(eps_test**2)*(dm-de)*RR**2*RRp
        pmp = (4.*np.pi/3.)*eb*(
            (eps_test**2)*(D@dm)*RR**3+
            (1.+dm*eps_test**2)*3.*RR**2*RRp)
        pres = pmp-rrhs
        epsilon_sweep.append({
            "epsilon":eps_test,
            "absolute_residual_l2":_norm(pres,core),
            "relative_residual_l2":_norm(pres,core)/
                max(_norm(pmp,core)+_norm(rrhs,core),1e-300),
            "gradient_term_l2":_norm(gterm,core),
            "amplitude_term_l2":_norm(aterm,core),
            "term_sum_l2":_norm(gterm+aterm,core),
            "direct_spectral_residual_l2":_norm(rres,core),
        })
    eps_values=np.array([v["epsilon"] for v in epsilon_sweep])
    residual_values=np.array([v["absolute_residual_l2"] for v in epsilon_sweep])
    epsilon_slope=float(np.polyfit(np.log(eps_values),
                                   np.log(residual_values),1)[0])

    # Independent expansion of the product-rule residual in s=epsilon^2.
    # R=x*(1+s*dr), R'=D@R = D@x+s*D@(x*dr).
    # Thus residual_product = s*C2 + s^2*C4 exactly for this algebraic
    # initialization, up to floating-point evaluation.
    Dx = D @ x
    dmp = D @ dm
    d_xdr = D @ (x*dr)
    C2 = 4.*np.pi*eb*((dmp*x**3)/3. + (dm-de)*x**2*Dx)
    C4 = 4.*np.pi*eb*(dmp*x**3*dr +
        (dm-de)*(2.*x**2*dr*Dx + x**2*d_xdr))
    coefficient_checks = []
    for eps_test in (0.025, 0.05, 0.1):
        ee, RR, UU, AA, MM, GG = ns.initial_conditions(
            eps_test, de, dr, du, da, dm)
        RR=np.asarray(RR,float)
        RRp=D@RR
        pmp=(4.*np.pi/3.)*eb*((eps_test**2)*dmp*RR**3+
            (1.+dm*eps_test**2)*3.*RR**2*RRp)
        rrhs=4.*np.pi*np.asarray(ee,float)*RR**2*RRp
        measured=pmp-rrhs
        predicted=(eps_test**2)*C2+(eps_test**4)*C4
        coefficient_checks.append({
            "epsilon":eps_test,
            "C2_l2":_norm(C2,core),
            "C4_l2":_norm(C4,core),
            "C2_to_epsilon4C4_ratio":
                (eps_test**2)*_norm(C2,core)/
                max((eps_test**4)*_norm(C4,core),1e-300),
            "pointwise_expansion_relative_error":
                _norm(measured-predicted,core)/
                max(_norm(measured,core),1e-300),
            "measured_over_epsilon4_relative_to_C4":
                _norm(measured/(eps_test**4)-C4,core)/
                max(_norm(C4,core),1e-300),
            "radial_profile_relative_error":[
                {"r_range":[lo,hi],
                 "relative_l2":_norm(measured-predicted,
                     core&(x>=lo)&(x<hi))/
                     max(_norm(measured,core&(x>=lo)&(x<hi)),1e-300)}
                for lo,hi in BINS if np.any(core&(x>=lo)&(x<hi))
            ],
        })

    local = []
    for window in (9,13,17):
        Mp_local = _local_derivative(x,M,window)
        Rp_local = _local_derivative(x,R,window)
        rhs_local = 4.*np.pi*e*R**2*Rp_local
        residual_local = Mp_local-rhs_local
        local.append({
            "window":window,
            "global_relative_l2":_norm(residual_local,core)/
                max(_norm(Mp_local,core)+_norm(rhs_local,core),1e-300),
            "bins":[
                {"r_range":[lo,hi],
                 "relative_l2":_norm(residual_local,core&(x>=lo)&(x<hi))/
                    max(_norm(Mp_local,core&(x>=lo)&(x<hi))+
                        _norm(rhs_local,core&(x>=lo)&(x<hi)),1e-300)}
                for lo,hi in BINS if np.any(core&(x>=lo)&(x<hi))
            ],
        })

    scale = max(_norm(residual_product,core),1e-300)
    gradient_norm = _norm(term_gradient,core)
    amplitude_norm = _norm(term_amplitude,core)
    term_dot = float(np.dot(term_gradient[core], term_amplitude[core]))
    term_cosine = term_dot/max(gradient_norm*amplitude_norm,1e-300)
    return {
        "N":n,
        "epsilon":eps,
        "global_relative_l2_direct":_norm(residual_direct,core)/
            max(_norm(Mp_direct,core)+_norm(rhs,core),1e-300),
        "global_relative_l2_product":_norm(residual_product,core)/
            max(_norm(Mp_product,core)+_norm(rhs,core),1e-300),
        "decomposition_closure_relative":_norm(residual_product-residual_sum,core)/scale,
        "product_rule_defect_relative_to_residual":_norm(product_rule_defect,core)/scale,
        "gradient_term_fraction_of_residual_norm":_norm(term_gradient,core)/scale,
        "amplitude_term_fraction_of_residual_norm":amplitude_norm/scale,
        "gradient_amplitude_cosine":term_cosine,
        "sum_to_larger_term_norm_ratio":_norm(residual_sum,core)/
            max(gradient_norm,amplitude_norm,1e-300),
        "amplitude_to_gradient_norm_ratio":amplitude_norm/
            max(gradient_norm,1e-300),
        "bins":rows,
        "epsilon_sweep":epsilon_sweep,
        "epsilon_absolute_residual_log_slope":epsilon_slope,
        "analytic_epsilon_expansion":coefficient_checks,
        "local_reconstruction":local,
    }


def test_initial_mass_constraint_decomposition():
    results=[_diagnose(n) for n in N_VALUES]
    print("INITIAL_MASS_CONSTRAINT_DECOMPOSITION="+json.dumps({
        "results":results,
        "identity":"M'=(4*pi/3)*e_b*((1+dm*eps^2)*3*R^2*R' + eps^2*dm'*R^3)",
        "residual_decomposition":"M'_product-4*pi*e*R^2*R' = (4*pi/3)*e_b*eps^2*dm'*R^3 + 4*pi*e_b*eps^2*(dm-de)*R^2*R'",
        "upstream_solver_modified":False,
    },sort_keys=True))
    assert all(np.isfinite(r["global_relative_l2_product"]) and
               r["decomposition_closure_relative"] < 1e-8
               for r in results)

# Trigger dedicated initial-data decomposition workflow.

# Floating-point closure tolerance is 1e-8 relative to the small residual;
# the two decomposed terms are much larger and nearly cancel.
