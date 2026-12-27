"""Compare spectral and local kinematics in the outer-boundary feedback loop.

At each RK4 stage, compare D@U/D@R with independent one-sided local
polynomial reconstructions of U_r and R_r near the outer edge. Then compare
the induced B2_r=d_r(U_r/R_r) and the density-gradient contribution to U_t.
The upstream RHS is called unchanged; all alternate derivatives are diagnostic
only and never fed back into the state.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N = 4096
DT0 = 1.0e-3
SAMPLE_STEPS = {"baseline": 2, "half_timestep": 4}
WINDOW = 13
DEGREE = 8
SAMPLE_NODES = (0, 1, 2, 4, 8, 12)


def _finite(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _local_derivative_at(x, y, i, window=WINDOW, degree=DEGREE):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    lo = min(max(i - window//2, 0), n-window)
    hi = lo + window
    xx, yy = x[lo:hi], y[lo:hi]
    if not (np.all(np.isfinite(xx)) and np.all(np.isfinite(yy))):
        return np.nan
    scale = float(np.max(np.abs(xx-x[i])))
    if scale <= 0 or not np.isfinite(scale):
        return np.nan
    z = (xx-x[i])/scale
    coeff = np.polynomial.polynomial.polyfit(z, yy, degree)
    return float(coeff[1]/scale)


def _local_derivative_edge_array(x, y, count=WINDOW):
    return np.asarray([_local_derivative_at(x, y, i) for i in range(count)])


def _initial(ns):
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D,
          vector_ones=np.ones(ns.N_cheb+1, dtype=float))
    return {"R": np.asarray(r), "M": np.asarray(m),
            "e": np.asarray(e), "U": np.asarray(u),
            "A": np.asarray(a), "G": np.asarray(g)}


def _run(dt0, number_steps):
    ns = load_solver_definitions(n_cheb=N, dt0=dt0)
    state = _initial(ns)
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    original = ns.system_dynamic_RK
    records = []
    calls = 0

    def probe(U, R, M, A, G, e, de, dR, dU):
        nonlocal calls
        calls += 1
        U = np.asarray(U, dtype=float)
        R = np.asarray(R, dtype=float)
        M = np.asarray(M, dtype=float)
        A = np.asarray(A, dtype=float)
        G = np.asarray(G, dtype=float)
        e = np.asarray(e, dtype=float)
        de = np.asarray(de, dtype=float)
        dR = np.asarray(dR, dtype=float)
        dU = np.asarray(dU, dtype=float)

        # Independent local reconstructions of U_r, R_r and e_r at the edge.
        local_du = _local_derivative_edge_array(x, U)
        local_dr = _local_derivative_edge_array(x, R)
        local_de = _local_derivative_edge_array(x, e)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            spectral_ratio = dU[:WINDOW] / dR[:WINDOW]
            local_ratio = local_du / local_dr
            spectral_b2_prime = _local_derivative_at(
                x[:WINDOW], spectral_ratio, 0)
            local_b2_prime = _local_derivative_at(
                x[:WINDOW], local_ratio, 0)

            # Reconstruct the U RHS decomposition exactly as upstream does.
            mass = np.zeros_like(R)
            mass[:-1] = M[:-1] / R[:-1]**2
            grad_actual = (ns.w/(1.0+ns.w)) * (
                de * G**2 / (e*dR))
            grad_local = (ns.w/(1.0+ns.w)) * (
                local_de * G[:WINDOW]**2 / (e[:WINDOW]*local_dr))
            pressure = 4.0*np.pi*R*ns.w*e
            total_actual = pressure + mass + grad_actual
            rhs_actual = -A*total_actual
            rhs_returned = np.asarray(original(
                U, R, M, A, G, e, de, dR, dU)[0], dtype=float)

        samples = {}
        for idx in SAMPLE_NODES:
            if idx >= WINDOW:
                continue
            samples[str(idx)] = {
                "spectral_Uprime_over_Rprime": _finite(spectral_ratio[idx]),
                "local_Uprime_over_Rprime": _finite(local_ratio[idx]),
                "spectral_density_gradient_term": _finite(grad_actual[idx]),
                "local_density_gradient_term": _finite(grad_local[idx]),
                "pressure_term": _finite(pressure[idx]),
                "mass_term": _finite(mass[idx]),
                "U_rhs_reconstruction_error": _finite(rhs_returned[idx]-rhs_actual[idx]),
            }

        records.append({
            "step": (calls-1)//4+1,
            "stage": ("k1", "k2", "k3", "k4")[(calls-1)%4],
            "dt0": float(dt0),
            "spectral_Uprime_over_Rprime_outer": _finite(spectral_ratio[0]),
            "local_Uprime_over_Rprime_outer": _finite(local_ratio[0]),
            "spectral_B2_prime_local_outer": _finite(spectral_b2_prime),
            "local_B2_prime_local_outer": _finite(local_b2_prime),
            "max_abs_spectral_density_gradient_first13": _finite(np.nanmax(np.abs(grad_actual[:WINDOW]))),
            "max_abs_local_density_gradient_first13": _finite(np.nanmax(np.abs(grad_local))),
            "max_abs_spectral_local_gradient_difference_first13": _finite(
                np.nanmax(np.abs(grad_actual[:WINDOW]-grad_local))),
            "max_abs_U_rhs_reconstruction_error_first13": _finite(
                np.nanmax(np.abs(rhs_returned[:WINDOW]-rhs_actual[:WINDOW]))),
            "samples": samples,
        })
        return original(U, R, M, A, G, e, de, dR, dU)

    _bind(ns, system_dynamic_RK=probe)
    t = float(ns.t_initial)
    steps = []
    for step in range(1, number_steps+1):
        dt = float(dt0*np.sqrt(t))
        tn = t+dt
        u, r, m, e, a, g, _ = ns.computation(
            dt, tn, state["R"], state["M"], state["e"],
            state["U"], state["A"], state["G"])
        state = {"U": np.asarray(u), "R": np.asarray(r),
                 "M": np.asarray(m), "e": np.asarray(e),
                 "A": np.asarray(a), "G": np.asarray(g)}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step": step, "time": float(tn), "finite": bool(finite)})
        t = tn
        if not finite:
            break
    return {"dt0": float(dt0), "steps": steps, "stage_records": records}


def test_outer_spectral_vs_local_kinematic_feedback():
    baseline = _run(DT0, SAMPLE_STEPS["baseline"])
    half = _run(DT0/2.0, SAMPLE_STEPS["half_timestep"])
    result = {
        "N": N,
        "baseline": baseline,
        "half_timestep": half,
        "local_reconstruction": {"window": WINDOW, "degree": DEGREE,
                                 "nodes": list(SAMPLE_NODES)},
        "comparison": "spectral D@U/D@R versus independent local polynomial U_r/R_r; spectral versus local density-gradient contribution in U RHS",
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }
    print("OUTER_SPECTRAL_VS_LOCAL_KINEMATIC_FEEDBACK="+json.dumps(result, sort_keys=True))
    assert len(baseline["stage_records"]) == 8
    assert len(half["stage_records"]) == 16
    assert all(s["finite"] for s in baseline["steps"]+half["steps"])
    for run in (baseline, half):
        for rec in run["stage_records"]:
            assert rec["spectral_B2_prime_local_outer"] is not None
            assert rec["local_B2_prime_local_outer"] is not None
    assert result["upstream_solver_modified"] is False
    assert result["diagnostic_feedback"] is False
