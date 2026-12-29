"""Independent fit validation of timestep discrepancies in e(center) and Q(outer).

Reuses the matched-time N=2048 integrations. Density at the center is reconstructed
with radial parity e=h(r^2); Q near the outer boundary is reconstructed with
one-sided polynomial fits in r. Fit residuals and stencil sensitivity are reported
alongside cross-timestep differences. No solver feedback or upstream edits.
"""
import json
import numpy as np
from numpy.polynomial import polynomial as P

from experimental.tests.test_n2048_three_timestep_convergence import (
    N, TARGET_TIME, _run,
)

STENCILS = ((9, 6), (13, 8), (17, 10), (21, 12))


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _fit_scaled(x, y, degree):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    midpoint = 0.5 * (float(np.min(x)) + float(np.max(x)))
    halfspan = 0.5 * (float(np.max(x)) - float(np.min(x)))
    if halfspan <= 0.0:
        raise ValueError("Degenerate fit interval")
    z = (x - midpoint) / halfspan
    coeff = P.polyfit(z, y, degree)
    fitted = P.polyval(z, coeff)
    residual = y - fitted
    scale = max(float(np.max(np.abs(y))), 1.e-300)
    return coeff, midpoint, halfspan, {
        "residual_rms_relative": _finite(np.sqrt(np.mean(residual**2)) / scale),
        "residual_max_relative": _finite(np.max(np.abs(residual)) / scale),
    }


def _center_density_fit(x, density, window, degree):
    # Grid ordering is outer boundary -> center. Fit only positive radii.
    rr = np.asarray(x[-window:], dtype=float)
    ee = np.asarray(density[-window:], dtype=float)
    positive = rr > 0.0
    r = rr[positive]
    values = ee[positive]
    scale = float(np.max(r**2))
    z = r**2 / scale
    order = degree // 2
    coeff = P.polyfit(z, values, order)
    fitted = P.polyval(z, coeff)
    residual = values - fitted
    amplitude = max(float(np.max(np.abs(values))), 1.e-300)
    e0 = P.polyval(0.0, coeff)
    e_r2 = P.polyval(0.0, P.polyder(coeff)) / scale
    return {
        "window": window,
        "degree_in_r2": order,
        "e_center": _finite(e0),
        "e_second_derivative_center": _finite(2.0 * e_r2),
        "e_r2_coefficient": _finite(e_r2),
        "fit_residual_rms_relative": _finite(np.sqrt(np.mean(residual**2)) / amplitude),
        "fit_residual_max_relative": _finite(np.max(np.abs(residual)) / amplitude),
        "first_positive_radius": float(np.min(r)),
    }


def _outer_Q_fit(x, q, window, degree):
    xx = np.asarray(x[:window], dtype=float)
    qq = np.asarray(q[:window], dtype=float)
    coeff, midpoint, halfspan, residual = _fit_scaled(xx, qq, degree)
    z1 = (float(x[1]) - midpoint) / halfspan
    q1_fit = P.polyval(z1, coeff)
    dq1_dr = P.polyval(z1, P.polyder(coeff)) / halfspan
    return {
        "window": window,
        "degree": degree,
        "Q_boundary_fit": _finite(P.polyval((float(x[0])-midpoint)/halfspan, coeff)),
        "Q_node1_direct": float(q[1]),
        "Q_node1_fit": _finite(q1_fit),
        "Qprime_node1_fit": _finite(dq1_dr),
        "node1_fit_minus_direct": _finite(q1_fit - float(q[1])),
        **residual,
    }


def _fit_run(run):
    x = np.asarray(run["x"], dtype=float)
    e = np.asarray(run["fields"]["e"], dtype=float)
    q = np.asarray(run["fields"]["Q"], dtype=float)
    return {
        "dt0": run["dt0"],
        "center_density": [
            _center_density_fit(x, e, window, degree)
            for window, degree in STENCILS
        ],
        "outer_Q": [
            _outer_Q_fit(x, q, window, degree)
            for window, degree in STENCILS
        ],
    }


def _pairwise_fit_differences(fits):
    pairs = []
    for left, right in ((0, 1), (1, 2), (0, 2)):
        a, b = fits[left], fits[right]
        center = []
        outer = []
        for i, (window, _) in enumerate(STENCILS):
            ca, cb = a["center_density"][i], b["center_density"][i]
            qa, qb = a["outer_Q"][i], b["outer_Q"][i]
            center.append({
                "window": window,
                "delta_e_center": _finite(ca["e_center"] - cb["e_center"]),
                "delta_e_second_derivative_center": _finite(
                    ca["e_second_derivative_center"] -
                    cb["e_second_derivative_center"]),
            })
            outer.append({
                "window": window,
                "delta_Q_node1_fit": _finite(qa["Q_node1_fit"] - qb["Q_node1_fit"]),
                "delta_Qprime_node1_fit": _finite(
                    qa["Qprime_node1_fit"] - qb["Qprime_node1_fit"]),
            })
        pairs.append({
            "left_dt0": a["dt0"], "right_dt0": b["dt0"],
            "center_density_fit_differences": center,
            "outer_Q_fit_differences": outer,
        })
    return pairs


def test_n2048_extreme_discrepancy_fit_validation():
    dt_values = (1.e-3, 5.e-4, 2.5e-4)
    runs = [_run(value) for value in dt_values]
    assert all(r["target_reached"] and r["all_fields_finite"] for r in runs)
    fits = [_fit_run(run) for run in runs]
    result = {
        "N": N,
        "target_time": TARGET_TIME,
        "runs": [
            {"dt0": r["dt0"], "steps": r["steps"],
             "reached_time": r["reached_time"],
             "rho_min": r["rho_min"], "Q_min": r["Q_min"]}
            for r in runs
        ],
        "fit_results": fits,
        "pairwise_fit_differences": _pairwise_fit_differences(fits),
        "center_method": "parity-aware e=h(r^2), evaluated at r=0",
        "outer_method": "one-sided polynomial Q(r), evaluated at boundary and node 1",
        "stencils": [{"window": w, "degree": d} for w, d in STENCILS],
        "diagnostic_feedback": False,
        "upstream_solver_modified": False,
    }
    print("N2048_EXTREME_DISCREPANCY_FIT_VALIDATION=" +
          json.dumps(result, sort_keys=True))
    assert len(fits) == 3
    assert all(len(item["center_density"]) == len(STENCILS) for item in fits)
    assert all(len(item["outer_Q"]) == len(STENCILS) for item in fits)
