"""Local and integrated checks of the Misner-Sharp mass constraint at t=1.02.

Observational diagnostic only. The upstream solver is not modified.
"""
import json
import numpy as np

from experimental.tests.test_mass_constraint_and_compaction_102 import (
    _metrics, N_VALUES,
)
from experimental.tests.test_spatial_resolution_convergence_102 import (
    _run, DT0, TARGET_TIME,
)


def _local_derivative(x, y, window):
    """Differentiate with centered/one-sided local polynomial fits.

    x may be descending. Each fit uses a scaled local coordinate, avoiding
    the conditioning problems of fitting directly in dimensional radius.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    half = window // 2
    for i in range(len(x)):
        lo = max(0, min(i-half, len(x)-window))
        hi = lo + window
        xx = x[lo:hi]
        yy = y[lo:hi]
        scale = max(float(np.max(np.abs(xx-x[i]))), 1.e-30)
        z = (xx-x[i])/scale
        degree = min(8, window-1)
        coeff = np.polynomial.polynomial.polyfit(z, yy, degree)
        out[i] = coeff[1]/scale
    return out


def _integrated_constraint(x, M, e, R, Rp):
    """Compare M(r)-M(0) with integral_0^r 4 pi e R^2 R' dr."""
    order = np.argsort(x)
    r = np.asarray(x)[order]
    mm = np.asarray(M)[order]
    integrand = 4.0*np.pi*np.asarray(e)[order]*np.asarray(R)[order]**2*np.asarray(Rp)[order]
    # numpy cumulative trapezoid, with explicit zero at the center endpoint.
    dr = np.diff(r)
    increments = 0.5*(integrand[1:]+integrand[:-1])*dr
    integral = np.concatenate(([0.0], np.cumsum(increments)))
    mass_delta = mm-mm[0]
    residual = mass_delta-integral
    scale = np.maximum(np.abs(mass_delta)+np.abs(integral), 1.e-30)
    rel = np.abs(residual)/scale
    # The exact center has both sides zero and is not informative relatively.
    rel[0] = 0.0
    return {
        "relative_l2": float(np.linalg.norm(residual)/max(np.linalg.norm(mass_delta)+np.linalg.norm(integral),1.e-300)),
        "relative_linf_pointwise": float(np.max(rel)),
        "absolute_linf": float(np.max(np.abs(residual))),
        "max_relative_radius": float(r[int(np.argmax(rel))]),
        "max_absolute_radius": float(r[int(np.argmax(np.abs(residual)))]),
    }


def _diagnose(n):
    run = _run(n, DT0)
    assert run["target_reached"] and run["all_terminal_fields_finite"]
    x = np.asarray(run["x"], dtype=float)
    fields = run["final_fields"]
    M = np.asarray(fields["M"], dtype=float)
    R = np.asarray(fields["R"], dtype=float)
    e = np.asarray(fields["e"], dtype=float)
    D = np.asarray(run.get("D"), dtype=float) if run.get("D") is not None else None
    if D is None:
        from experimental.solver_loader import load_solver_definitions
        D = np.asarray(load_solver_definitions(n_cheb=n, dt0=DT0).D, dtype=float)

    Mp_spec = D @ M
    Rp_spec = D @ R
    rhs_spec = 4.0*np.pi*e*R**2*Rp_spec
    residual_spec = Mp_spec-rhs_spec
    scale_spec = np.maximum(np.abs(Mp_spec)+np.abs(rhs_spec), 1.e-30)
    rel_spec = np.abs(residual_spec)/scale_spec
    rel_spec[-1] = 0.0
    imax = int(np.argmax(rel_spec))

    local = {}
    for window in (9, 13, 17, 21):
        Mp_loc = _local_derivative(x, M, window)
        Rp_loc = _local_derivative(x, R, window)
        rhs_loc = 4.0*np.pi*e*R**2*Rp_loc
        residual_loc = Mp_loc-rhs_loc
        scale_loc = np.maximum(np.abs(Mp_loc)+np.abs(rhs_loc), 1.e-30)
        rel_loc = np.abs(residual_loc)/scale_loc
        rel_loc[-1] = 0.0
        j = int(np.argmax(rel_loc))
        local[str(window)] = {
            "relative_l2": float(np.linalg.norm(residual_loc)/max(np.linalg.norm(Mp_loc)+np.linalg.norm(rhs_loc),1.e-300)),
            "relative_linf_pointwise": float(np.max(rel_loc)),
            "max_relative_index": j,
            "max_relative_radius": float(x[j]),
            "Mp_local_at_max": float(Mp_loc[j]),
            "rhs_local_at_max": float(rhs_loc[j]),
            "residual_local_at_max": float(residual_loc[j]),
            "spectral_vs_local_Mp_linf": float(np.max(np.abs(Mp_spec-Mp_loc))),
            "spectral_vs_local_Rp_linf": float(np.max(np.abs(Rp_spec-Rp_loc))),
        }

    # Integrated check uses both spectral and local R' reconstructions.
    integrated_spec = _integrated_constraint(x, M, e, R, Rp_spec)
    integrated_local = {
        str(w): _integrated_constraint(x, M, e, R, _local_derivative(x,R,w))
        for w in (9,13,17,21)
    }

    # Include the spectral maximum's actual local scales and its neighborhood.
    lo, hi = max(0, imax-3), min(len(x), imax+4)
    neighborhood = []
    for j in range(lo, hi):
        neighborhood.append({
            "index": j, "r": float(x[j]),
            "Mp_spectral": float(Mp_spec[j]),
            "rhs_spectral": float(rhs_spec[j]),
            "residual": float(residual_spec[j]),
            "relative_error": float(rel_spec[j]),
            "scale": float(scale_spec[j]),
            "e": float(e[j]), "Rp_spectral": float(Rp_spec[j]),
        })

    return {
        "N": n, "time": TARGET_TIME,
        "spectral": {
            "relative_l2": float(np.linalg.norm(residual_spec)/max(np.linalg.norm(Mp_spec)+np.linalg.norm(rhs_spec),1.e-300)),
            "relative_linf_pointwise": float(np.max(rel_spec)),
            "max_relative_index": imax, "max_relative_radius": float(x[imax]),
            "Mp": float(Mp_spec[imax]), "rhs": float(rhs_spec[imax]),
            "residual": float(residual_spec[imax]), "scale": float(scale_spec[imax]),
            "neighborhood": neighborhood,
        },
        "local_stencils": local,
        "integrated_spectral_Rprime": integrated_spec,
        "integrated_local_Rprime": integrated_local,
    }


def test_mass_constraint_local_and_integrated_validation():
    results = [_diagnose(n) for n in N_VALUES]
    print("MASS_CONSTRAINT_LOCAL_INTEGRATED_VALIDATION="+json.dumps({
        "results": results,
        "diagnostic_feedback": False,
        "upstream_solver_modified": False,
    }, sort_keys=True))
    assert all(np.isfinite(r["spectral"]["relative_l2"]) for r in results)
