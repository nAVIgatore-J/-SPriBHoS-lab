"""Robustness of outer-edge kinematics under nested local reconstructions.

The upstream solver is instrumented but unchanged. At each RK4 stage this
diagnostic reconstructs U_r, R_r and e_r with four independent one-sided
Chebyshev stencils, then differentiates V=U_r/R_r locally. No diagnostic
derivative is fed back into the evolution.
"""
import json
import numpy as np
from numpy.polynomial import chebyshev as C

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N = 4096
DT0 = 1.0e-3
CONFIGS = ((9, 6), (13, 8), (17, 10), (21, 12))
SAMPLE_STEPS = ((DT0, 2, "baseline"), (DT0/2.0, 4, "half_timestep"))


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _cheb_derivative_at(x, y, center, window, degree):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    lo = min(max(int(center)-window//2, 0), n-window)
    hi = lo+window
    xx, yy = x[lo:hi], y[lo:hi]
    if not (np.all(np.isfinite(xx)) and np.all(np.isfinite(yy))):
        return np.nan
    midpoint = 0.5*(float(np.min(xx))+float(np.max(xx)))
    scale = 0.5*(float(np.max(xx))-float(np.min(xx)))
    if not np.isfinite(scale) or scale <= 0:
        return np.nan
    z = (xx-midpoint)/scale
    z0 = (float(x[center])-midpoint)/scale
    coeff = C.chebfit(z, yy, degree)
    return float(C.chebval(z0, C.chebder(coeff))/scale)


def _local_edge_derivatives(x, y, window, degree):
    return np.asarray([
        _cheb_derivative_at(x, y, i, window, degree)
        for i in range(window)
    ], dtype=float)


def _run(dt0, number_steps):
    ns = load_solver_definitions(n_cheb=N, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    _bind(ns, x=x, D=D, vector_ones=np.ones(N+1, dtype=float))

    original = ns.system_dynamic_RK
    records = []
    calls = 0

    def probe(U, R, M, A, G, density, density_gradient, radius_gradient,
              velocity_gradient):
        nonlocal calls
        calls += 1
        U, R, M, A, G, density = [
            np.asarray(v, dtype=float)
            for v in (U, R, M, A, G, density)
        ]
        density_gradient = np.asarray(density_gradient, dtype=float)
        radius_gradient = np.asarray(radius_gradient, dtype=float)
        velocity_gradient = np.asarray(velocity_gradient, dtype=float)

        config_records = []
        for window, degree in CONFIGS:
            du_local = _local_edge_derivatives(x, U, window, degree)
            dr_local = _local_edge_derivatives(x, R, window, degree)
            de_local = _local_edge_derivatives(x, density, window, degree)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                v_local = du_local/dr_local
                b2_local = _cheb_derivative_at(
                    x[:window], v_local, 0, window, degree)
                local_grad_term = (ns.w/(1.0+ns.w))*(
                    de_local*G[:window]**2/(density[:window]*dr_local))
                spectral_grad_term = (ns.w/(1.0+ns.w))*(
                    density_gradient[:window]*G[:window]**2/
                    (density[:window]*radius_gradient[:window]))
                spectral_v = velocity_gradient[:window]/radius_gradient[:window]

            config_records.append({
                "window": window,
                "degree": degree,
                "local_V_outer": _finite(v_local[0]),
                "local_V_nodes": {
                    str(i): _finite(v_local[i])
                    for i in (0, 1, 2, 4, 8, 12, 16, 20) if i < window
                },
                "local_B2_prime_outer": _finite(b2_local),
                "spectral_V_outer": _finite(spectral_v[0]),
                "local_density_gradient_max": _finite(
                    np.nanmax(np.abs(local_grad_term))),
                "spectral_density_gradient_max": _finite(
                    np.nanmax(np.abs(spectral_grad_term))),
                "density_gradient_local_to_spectral_max_abs_diff": _finite(
                    np.nanmax(np.abs(local_grad_term-spectral_grad_term))),
            })

        records.append({
            "step": (calls-1)//4+1,
            "stage": ("k1", "k2", "k3", "k4")[(calls-1)%4],
            "configurations": config_records,
        })
        return original(U, R, M, A, G, density, density_gradient,
                        radius_gradient, velocity_gradient)

    _bind(ns, system_dynamic_RK=probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    steps = []
    for step in range(1, number_steps+1):
        dt = float(dt0*np.sqrt(t))
        tn = t+dt
        out = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                             state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = out
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step": step, "time": float(tn), "finite": bool(finite)})
        t = tn
        if not finite:
            break
    return {"dt0": float(dt0), "steps": steps, "stage_records": records}


def test_outer_local_stencil_robustness():
    runs = {
        label: _run(dt0, steps)
        for dt0, steps, label in SAMPLE_STEPS
    }
    result = {
        "N": N,
        "runs": runs,
        "local_reconstruction_configs": [
            {"window": w, "degree": d} for w, d in CONFIGS
        ],
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }
    print("OUTER_LOCAL_STENCIL_ROBUSTNESS="+json.dumps(result, sort_keys=True))
    assert len(runs["baseline"]["stage_records"]) == 8
    assert len(runs["half_timestep"]["stage_records"]) == 16
    assert all(step["finite"] for run in runs.values() for step in run["steps"])
    for run in runs.values():
        for stage in run["stage_records"]:
            assert len(stage["configurations"]) == len(CONFIGS)
            assert all(item["local_V_outer"] is not None
                       and item["local_B2_prime_outer"] is not None
                       for item in stage["configurations"])
