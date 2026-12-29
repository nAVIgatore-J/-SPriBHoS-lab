"""Misner-Sharp radial mass constraint and compaction check at t=1.02.

Uses the established spatial-convergence runs as input. Diagnostics are
observational only; the upstream solver is not modified.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.tests.test_spatial_resolution_convergence_102 import (
    _run, N_VALUES, DT0, TARGET_TIME,
)


def _metrics(n):
    run = _run(n, DT0)
    assert run["target_reached"] and run["all_terminal_fields_finite"]
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    x = np.asarray(run["x"], dtype=float)
    f = run["final_fields"]
    M = np.asarray(f["M"], dtype=float)
    R = np.asarray(f["R"], dtype=float)
    e = np.asarray(f["e"], dtype=float)
    U = np.asarray(f["U"], dtype=float)
    D = np.asarray(ns.D, dtype=float)

    Mp = D @ M
    Rp = D @ R
    rhs = 4.0*np.pi*e*R**2*Rp
    residual = Mp-rhs
    scale = np.maximum(np.abs(Mp)+np.abs(rhs), 1.e-30)
    # Exclude only the exact center from pointwise relative error because
    # both sides vanish there by regularity; retain it in absolute norms.
    rel = np.abs(residual)/scale
    rel[-1] = 0.0
    efrw = np.asarray(ns.energy_FRW(TARGET_TIME), dtype=float)
    comp = 2.0*(M-(4.0*np.pi/3.0)*efrw*R**3)/np.where(R != 0, R, np.inf)
    comp[-1] = 0.0
    full = 2.0*M/np.where(R != 0, R, np.inf)
    full[-1] = 0.0
    imax = int(np.argmax(comp))
    # This is the actual upstream trigger and bracket construction.
    trigger = bool(np.max(comp) > 1.01)
    bracket = None
    bracket_signs = None
    if trigger:
        left = float(x[imax])
        right = float(x[imax] + ns.rmww/2.0)
        # Interpolate 2M/R on the actual solver grid, preserving its order.
        order = np.argsort(x)
        val = full-1.0
        bracket_signs = [
            float(np.interp(left, x[order], val[order])),
            float(np.interp(right, x[order], val[order])),
        ]
        bracket = [left, right]
    return {
        "N": n,
        "time": TARGET_TIME,
        "mass_constraint": {
            "relative_l2": float(np.linalg.norm(residual)/
                max(np.linalg.norm(Mp)+np.linalg.norm(rhs), 1.e-300)),
            "relative_linf_pointwise": float(np.max(rel)),
            "absolute_linf": float(np.max(np.abs(residual))),
            "max_abs_radius": float(x[int(np.argmax(np.abs(residual)))]),
            "Mp_linf": float(np.max(np.abs(Mp))),
            "rhs_linf": float(np.max(np.abs(rhs))),
        },
        "compaction": {
            "Cmax": float(np.max(comp)),
            "Cmax_radius": float(x[imax]),
            "threshold_1p01_crossed": trigger,
            "full_2M_over_R_max": float(np.max(full)),
            "upstream_bracket": bracket,
            "upstream_bracket_values_2M_over_R_minus_1": bracket_signs,
        },
        "Q_min": float(np.min(1.0+U**2-full)),
        "all_finite": bool(np.all(np.isfinite(residual)) and
                           np.all(np.isfinite(comp))),
    }


def test_mass_constraint_and_compaction_at_102():
    results = [_metrics(n) for n in N_VALUES]
    print("MASS_CONSTRAINT_COMPACTION_102="+json.dumps({
        "results": results,
        "diagnostic_feedback": False,
        "upstream_solver_modified": False,
    }, sort_keys=True))
    assert all(r["all_finite"] for r in results)
