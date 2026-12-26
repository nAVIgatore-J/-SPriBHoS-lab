"""Analytic verification of the upstream Chebyshev differentiation matrix.

Diagnostic only. It imports the original matrix builder and does not modify
SPriBHoS equations, boundary conditions, or upstream files.
"""
import json
import numpy as np
from upstream.Dmatrix import chebymatrix


def test_n2048_chebyshev_derivatives_preserve_regular_center_profiles():
    n = 2048
    D, r = chebymatrix(n, 0.0, 180.0)

    # Regular spherical profiles: R~r, rho even, U odd, M~r^3.
    rho0, alpha = 0.03, 2.0e-6
    beta, gamma = 0.5, 1.0e-8
    profiles = {
        "R": (r, np.ones_like(r)),
        "rho_even": (rho0 + alpha*r**2, 2.0*alpha*r),
        "U_odd": (beta*r, np.full_like(r, beta)),
        "M_cubic": (gamma*r**3, 3.0*gamma*r**2),
    }
    diagnostics = {}
    for name, (field, exact) in profiles.items():
        numerical = D @ field
        error = np.abs(numerical - exact)
        diagnostics[name] = {
            "max_abs_error": float(np.max(error)),
            "center_numerical": float(numerical[-1]),
            "center_exact": float(exact[-1]),
            "near_center_numerical": [float(v) for v in numerical[-5:]],
            "near_center_exact": [float(v) for v in exact[-5:]],
        }
        assert np.all(np.isfinite(numerical)), name
        assert np.max(error) < 1.0e-7, (name, diagnostics[name])

    # The origin is the final grid point (r[-1] == 0).
    assert r[-1] == 0.0
    assert abs(diagnostics["R"]["center_numerical"] - 1.0) < 1.0e-8
    assert abs(diagnostics["rho_even"]["center_numerical"]) < 1.0e-8
    assert abs(diagnostics["U_odd"]["center_numerical"] - beta) < 1.0e-8
    assert abs(diagnostics["M_cubic"]["center_numerical"]) < 1.0e-8

    print("CHEBYSHEV_ANALYTIC_CENTER_CHECK=" + json.dumps(
        {"N": n, "r_center": float(r[-1]), "diagnostics": diagnostics},
        sort_keys=True))
