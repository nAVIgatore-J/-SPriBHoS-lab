"""Compare global Chebyshev density gradients with local polynomial derivatives.

Diagnostic only: no upstream equation or boundary condition is changed.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _local_derivative(x, y, target_index, stencil_size, degree):
    # Convert NumPy-style negative indices, then center the stencil locally.
    target_index = int(target_index) % len(x)
    half = stencil_size // 2
    lo = max(0, target_index - half)
    hi = min(len(x), lo + stencil_size)
    lo = max(0, hi - stencil_size)
    ids = np.arange(lo, hi)
    if len(ids) <= degree:
        raise ValueError("Insufficient local stencil points")
    xx = np.asarray(x[ids], dtype=float)
    yy = np.asarray(y[ids], dtype=float)
    x0 = float(x[target_index])
    scale = float(np.max(np.abs(xx - x0)))
    z = (xx - x0) / scale
    coeff = np.polynomial.polynomial.polyfit(z, yy, degree)
    return float(coeff[1] / scale)


def _compare(x, rho, spectral, indices=(-2, -3, -4, -5)):
    result = []
    for idx in indices:
        if not (np.isfinite(rho[idx]) and np.isfinite(spectral[idx])):
            continue
        row = {"index": int(idx), "r": float(x[idx]),
               "rho": float(rho[idx]), "spectral": float(spectral[idx])}
        for size, degree in ((5, 3), (7, 4), (9, 6)):
            row[f"local_{degree}"] = _local_derivative(x, rho, idx, size, degree)
        result.append(row)
    return result


def test_n2048_compare_spectral_and_local_density_gradients():
    n = 2048
    ns = load_solver_definitions(n_cheb=n, dt0=1.e-3)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))

    original_dynamic = ns.system_dynamic_RK
    records = []
    calls = [0]

    def probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        calls[0] += 1
        near = _compare(ns.x, np.asarray(ep), np.asarray(devep))
        if calls[0] <= 12 or any(abs(row["spectral"]) > 0.1 for row in near):
            records.append({"rk_call": calls[0], "near_center": near})
        return original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    _bind(ns, system_dynamic_RK=probe)
    t = float(ns.t_initial)
    state = {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}
    for step in range(1, 9):
        dt = ns.dt0*np.sqrt(t)
        t_next = t + dt
        values = ns.computation(dt, t_next, state["R"], state["M"],
                                state["e"], state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {"U": uu, "R": rr, "M": mm, "e": ee, "A": aa, "G": gg}
        if not all(np.all(np.isfinite(v)) for v in state.values()):
            break
        t = t_next

    print("SPECTRAL_LOCAL_GRADIENT_COMPARISON=" + json.dumps(
        {"N": n, "records": records}, sort_keys=True))
    assert records
