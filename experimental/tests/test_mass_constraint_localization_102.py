"""Localize the Misner-Sharp mass-constraint discrepancy at t=1.02.

Reuses the validated observational runs, then compares spectral and local
polynomial derivatives near the largest pointwise residual and checks the
integrated mass constraint. Upstream solver is not modified.
"""
import json
import numpy as np

from experimental.tests.test_spatial_resolution_convergence_102 import (
    _run, N_VALUES, DT0, TARGET_TIME,
)


def _local_derivative(x, y, i, window):
    """Derivative at x[i] from a scaled local polynomial least-squares fit."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    half = window // 2
    lo = max(0, min(i-half, len(x)-window))
    ids = np.arange(lo, lo+window)
    center = float(x[i])
    scale = float(np.max(np.abs(x[ids]-center)))
    z = (x[ids]-center)/max(scale, 1.e-300)
    degree = min(7, window-1)
    coeff = np.polynomial.polynomial.polyfit(z, y[ids], degree)
    return float(coeff[1]/max(scale, 1.e-300))


def _integrated_constraint(x, M, rhs):
    """Compare M(r)-M(0) with the radial integral of 4 pi e R^2 R'."""
    order = np.argsort(np.asarray(x, dtype=float))
    xs = np.asarray(x, dtype=float)[order]
    ms = np.asarray(M, dtype=float)[order]
    fs = np.asarray(rhs, dtype=float)[order]
    integ = np.zeros_like(xs)
    dx = np.diff(xs)
    integ[1:] = np.cumsum(0.5*(fs[:-1]+fs[1:])*dx)
    mass_change = ms-ms[0]
    residual = mass_change-integ
    denom = max(float(np.max(np.abs(mass_change))),
                float(np.max(np.abs(integ))), 1.e-300)
    k = int(np.argmax(np.abs(residual)))
    return {
        "relative_linf_global": float(np.max(np.abs(residual))/denom),
        "absolute_linf": float(np.max(np.abs(residual))),
        "max_radius": float(xs[k]),
        "mass_change_at_max": float(mass_change[k]),
        "integral_at_max": float(integ[k]),
        "endpoint_mass_change": float(mass_change[-1]),
        "endpoint_integral": float(integ[-1]),
        "endpoint_relative_error": float(abs(residual[-1])/max(abs(mass_change[-1]),abs(integ[-1]),1.e-300)),
    }


def _diagnose(n):
    run = _run(n, DT0)
    assert run["target_reached"] and run["all_terminal_fields_finite"]
    ns = __import__("experimental.solver_loader", fromlist=["load_solver_definitions"]).load_solver_definitions(n_cheb=n, dt0=DT0)
    x = np.asarray(run["x"], dtype=float)
    fields = run["final_fields"]
    M = np.asarray(fields["M"], dtype=float)
    R = np.asarray(fields["R"], dtype=float)
    e = np.asarray(fields["e"], dtype=float)
    D = np.asarray(ns.D, dtype=float)

    Mp_spec = D @ M
    Rp = D @ R
    rhs = 4.0*np.pi*e*R**2*Rp
    residual_spec = Mp_spec-rhs
    scale_spec = np.maximum(np.abs(Mp_spec)+np.abs(rhs), 1.e-30)
    rel_spec = np.abs(residual_spec)/scale_spec
    # The exact center is excluded only from pointwise relative error.
    rel_spec[-1] = 0.0
    candidate_ids = np.argsort(rel_spec)[-10:][::-1]
    local = {}
    for window in (9, 13, 17, 21):
        entries = []
        for i in candidate_ids[:5]:
            mp_local = _local_derivative(x, M, int(i), window)
            local_res = mp_local-rhs[int(i)]
            local_scale = max(abs(mp_local)+abs(rhs[int(i)]), 1.e-30)
            entries.append({
                "index": int(i), "r": float(x[int(i)]),
                "Mp_spectral": float(Mp_spec[int(i)]),
                "Mp_local_poly": mp_local,
                "rhs": float(rhs[int(i)]),
                "spectral_residual": float(residual_spec[int(i)]),
                "local_residual": float(local_res),
                "local_relative_residual": float(abs(local_res)/local_scale),
                "scale": float(local_scale),
                "e": float(e[int(i)]), "Rprime_spectral": float(Rp[int(i)]),
                "M": float(M[int(i)]),
            })
        local[str(window)] = entries

    integrated = _integrated_constraint(x, M, rhs)
    order = np.argsort(x)
    return {
        "N": n, "time": TARGET_TIME,
        "spectral_constraint": {
            "relative_l2": float(np.linalg.norm(residual_spec)/
                max(np.linalg.norm(Mp_spec)+np.linalg.norm(rhs),1.e-300)),
            "relative_linf_pointwise": float(np.max(rel_spec)),
            "max_relative_index": int(candidate_ids[0]),
            "max_relative_radius": float(x[int(candidate_ids[0])]),
            "max_relative_Mprime": float(Mp_spec[int(candidate_ids[0])]),
            "max_relative_rhs": float(rhs[int(candidate_ids[0])]),
            "max_relative_residual": float(residual_spec[int(candidate_ids[0])]),
            "max_relative_scale": float(scale_spec[int(candidate_ids[0])]),
            "top10_indices": [int(i) for i in candidate_ids],
        },
        "local_polynomial_reconstruction": local,
        "integrated_constraint": integrated,
        "profiles_near_spectral_max": {
            "indices": [int(i) for i in range(max(0,int(candidate_ids[0])-4), min(n+1,int(candidate_ids[0])+5))],
            "x": [float(x[i]) for i in range(max(0,int(candidate_ids[0])-4), min(n+1,int(candidate_ids[0])+5))],
            "e": [float(e[i]) for i in range(max(0,int(candidate_ids[0])-4), min(n+1,int(candidate_ids[0])+5))],
            "Rprime_spectral": [float(Rp[i]) for i in range(max(0,int(candidate_ids[0])-4), min(n+1,int(candidate_ids[0])+5))],
            "Mprime_spectral": [float(Mp_spec[i]) for i in range(max(0,int(candidate_ids[0])-4), min(n+1,int(candidate_ids[0])+5))],
            "rhs": [float(rhs[i]) for i in range(max(0,int(candidate_ids[0])-4), min(n+1,int(candidate_ids[0])+5))],
        },
        "all_finite": bool(np.all(np.isfinite(residual_spec)) and np.all(np.isfinite(rhs))),
        "diagnostic_feedback": False,
        "upstream_solver_modified": False,
    }


def test_mass_constraint_localization_at_102():
    results = [_diagnose(n) for n in N_VALUES]
    print("MASS_CONSTRAINT_LOCALIZATION_102="+json.dumps({
        "results": results,
        "method": "spectral D@M vs local polynomial derivative; cumulative trapezoidal mass integral",
        "diagnostic_feedback": False,
        "upstream_solver_modified": False,
    }, sort_keys=True))
    assert all(r["all_finite"] for r in results)
