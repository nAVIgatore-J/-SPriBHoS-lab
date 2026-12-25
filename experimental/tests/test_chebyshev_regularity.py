"""Analytic regularity checks for the upstream Chebyshev differentiation matrix.

Diagnostic only. Does not import or modify the evolution solver.
"""
import json
import numpy as np
from upstream.Dmatrix import chebymatrix


def _case(n):
    D, r = chebymatrix(n, 0.0, 180.0)
    # Smooth spherical profiles with the expected parity/regularity at r=0.
    profiles = {
        "R=r": (r, np.ones_like(r)),
        "rho=1+0.2*r^2": (1.0 + 0.2*r**2, 0.4*r),
        "U=0.3*r": (0.3*r, np.full_like(r, 0.3)),
        "M=0.01*r^3": (0.01*r**3, 0.03*r**2),
    }
    out = {}
    for name, (f, exact) in profiles.items():
        numerical = D @ f
        err = numerical - exact
        out[name] = {
            "max_abs_error": float(np.max(np.abs(err))),
            "center_numeric": float(numerical[-1]),
            "center_exact": float(exact[-1]),
            "center_abs_error": float(abs(err[-1])),
            "inner5_numeric": numerical[-5:].tolist(),
            "inner5_exact": exact[-5:].tolist(),
            "outer_abs_error": float(abs(err[0])),
        }
    # Explicit center regularity checks for scalar-even rho and M~r^3.
    return {"N": n, "r_order": "descending: outer -> center",
            "r_center": float(r[-1]), "r_first_inner": float(r[-2]),
            "profiles": out}


def test_chebyshev_matrix_preserves_regular_spherical_profiles():
    results = [_case(128), _case(512), _case(2048)]
    print("CHEBYSHEV_REGULARITY="+json.dumps(results, sort_keys=True))
    for result in results:
        for name, values in result["profiles"].items():
            assert values["max_abs_error"] < 1e-7, (result["N"], name, values)
