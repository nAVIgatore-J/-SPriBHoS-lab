"""Radial localization of the Misner--Sharp residual at t0 and t=1.02.

Independent local-polynomial reconstructions of M_x and R_x are compared
against 4*pi*rho*R^2*R_x. Observational only; upstream is untouched.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.tests.test_spatial_resolution_convergence_102 import (
    _run, N_VALUES, DT0, TARGET_TIME,
)

BINS = ((0., 1.), (1., 5.), (5., 10.), (10., 20.),
        (20., 50.), (50., 100.), (100., 180.))


def _local_derivative(x, y, window):
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = np.empty_like(y)
    half = window//2
    for i in range(len(x)):
        lo = max(0, min(i-half, len(x)-window))
        xx, yy = x[lo:lo+window], y[lo:lo+window]
        scale = max(float(np.max(np.abs(xx-x[i]))), 1e-30)
        z = (xx-x[i])/scale
        coeff = np.polynomial.polynomial.polyfit(z, yy, min(8, window-1))
        out[i] = coeff[1]/scale
    return out


def _profile(x, M, R, e, window):
    Mp = _local_derivative(x, M, window)
    Rp = _local_derivative(x, R, window)
    rhs = 4*np.pi*e*R**2*Rp
    residual = Mp-rhs
    scale = np.maximum(np.abs(Mp)+np.abs(rhs), 1e-30)
    rel = np.abs(residual)/scale
    # Exclude two boundary nodes on each side from derivative quality metrics.
    core = np.zeros(len(x), dtype=bool)
    core[2:-2] = True
    bins = []
    for lo, hi in BINS:
        mask = core & (x >= lo) & (x < hi)
        if not np.any(mask):
            continue
        den = max(float(np.linalg.norm(Mp[mask])+np.linalg.norm(rhs[mask])),1e-300)
        j = np.flatnonzero(mask)[int(np.argmax(rel[mask]))]
        bins.append({
            "r_range": [lo, hi],
            "points": int(mask.sum()),
            "relative_l2": float(np.linalg.norm(residual[mask])/den),
            "relative_linf": float(np.max(rel[mask])),
            "max_residual_radius": float(x[j]),
            "max_residual": float(residual[j]),
            "max_Mprime": float(Mp[j]),
            "max_rhs": float(rhs[j]),
        })
    return {
        "window": window,
        "global_relative_l2": float(np.linalg.norm(residual[core])/
            max(np.linalg.norm(Mp[core])+np.linalg.norm(rhs[core]),1e-300)),
        "global_relative_linf": float(np.max(rel[core])),
        "bins": bins,
    }


def _initial(ns):
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2/3, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, R, U, A, M, G = ns.initial_conditions(ns.epsrr,de,dr,du,da,dm)
    return tuple(np.asarray(v,float) for v in (e,R,M))


def _diagnose(n):
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    x = np.asarray(ns.x,float)
    e0,R0,M0 = _initial(ns)
    run = _run(n,DT0)
    assert run["target_reached"] and run["all_terminal_fields_finite"]
    f = run["final_fields"]
    e1,R1,M1 = (np.asarray(f[k],float) for k in ("e","R","M"))
    return {
        "N":n,"target_time":TARGET_TIME,
        "initial":[_profile(x,M0,R0,e0,w) for w in (9,13,17)],
        "evolved":[_profile(x,M1,R1,e1,w) for w in (9,13,17)],
    }


def test_mass_constraint_radial_localization_t0_to_102():
    results=[_diagnose(n) for n in N_VALUES]
    print("MASS_CONSTRAINT_RADIAL_LOCALIZATION="+json.dumps({
        "bins":BINS,"results":results,"upstream_solver_modified":False,
        "interpretation_note":"local polynomial derivative diagnostic; not an exact solution error"
    },sort_keys=True))
    assert len(results)==3

# Trigger dedicated radial-localization workflow.
