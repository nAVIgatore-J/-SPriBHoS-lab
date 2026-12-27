"""Decompose the outer Neumann compatibility residual into its kinematic pieces.

Observe the unmodified non-excision RHS at every RK4 stage.  The diagnostic
forms B = 2 U/R + (D U)/(D R), differentiates its two pieces locally at the
outer endpoint, and compares the analytic product-rule prediction for
D_r(e_t) with a local reconstruction of the returned density RHS.  It also
records the prediction under the imposed ideal condition e_r=0.  Nothing is
fed back into the solver.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N = 4096
DT0 = 1.0e-3
SAMPLE_STEPS = {"baseline": 2, "half_timestep": 4}


def _local_derivative_at_outer(x, y, window=13, degree=8):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xx, yy = x[:window], y[:window]
    if not (np.all(np.isfinite(xx)) and np.all(np.isfinite(yy))):
        return None
    scale = float(np.max(np.abs(xx - x[0])))
    if scale <= 0 or not np.isfinite(scale):
        return None
    z = (xx - x[0]) / scale
    coeff = np.polynomial.polynomial.polyfit(z, yy, degree)
    return float(coeff[1] / scale)


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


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
    original = ns.system_dynamic_RK
    records = []
    calls = 0

    def probe(U, R, M, A, G, e, de, dR, dU):
        nonlocal calls
        calls += 1
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            U = np.asarray(U, dtype=float)
            R = np.asarray(R, dtype=float)
            A = np.asarray(A, dtype=float)
            G = np.asarray(G, dtype=float)
            e = np.asarray(e, dtype=float)
            dR = np.asarray(dR, dtype=float)
            dU = np.asarray(dU, dtype=float)

            # Match the actual non-excision density RHS, including its
            # regularized center value (irrelevant to the outer fit).
            ratio_ur = U[:-1] / R[:-1]
            ratio_ur = np.insert(ratio_ur, len(ratio_ur), (dU/dR)[-1])
            B1 = 2.0 * ratio_ur
            B2 = dU / dR
            B = B1 + B2

            b1_prime = _local_derivative_at_outer(x, B1)
            b2_prime = _local_derivative_at_outer(x, B2)
            b_prime = _local_derivative_at_outer(x, B)
            e_prime_local = _local_derivative_at_outer(x, e)
            direct_ke = original(U, R, M, A, G, e, de, dR, dU)[3]
            direct_local = _local_derivative_at_outer(x, direct_ke)
            direct_spectral = _finite((np.asarray(ns.D) @ direct_ke)[0])

            B0 = _finite(B[0])
            prefactor = -(1.0 + ns.w) * A[0] * e[0]
            # Exact product-rule prediction using the locally reconstructed
            # derivative of e.  A(e) has A'/A = -w/(1+w) * e'/e.
            if None not in (b_prime, e_prime_local, B0):
                predicted_full = prefactor * (
                    b_prime + (e_prime_local / ((1.0 + ns.w) * e[0])) * B0
                )
                predicted_neumann = prefactor * b_prime
            else:
                predicted_full = None
                predicted_neumann = None

        records.append({
            "step": (calls-1)//4 + 1,
            "stage": ("k1", "k2", "k3", "k4")[(calls-1) % 4],
            "dt0": float(dt0),
            "B_outer": B0,
            "B1_prime_local_2U_over_R": b1_prime,
            "B2_prime_local_dU_over_dR": b2_prime,
            "B_prime_local_total": b_prime,
            "e_prime_local": e_prime_local,
            "imposed_e_prime_for_rhs": _finite(np.asarray(de)[0]),
            "e_t_prime_local_direct": direct_local,
            "e_t_prime_spectral_direct": direct_spectral,
            "e_t_prime_predicted_full_product_rule": _finite(predicted_full) if predicted_full is not None else None,
            "e_t_prime_predicted_ideal_neumann": _finite(predicted_neumann) if predicted_neumann is not None else None,
            "Rprime_outer": _finite(dR[0]),
            "Uprime_outer": _finite(dU[0]),
            "density_rhs_outer": _finite(direct_ke[0]),
        })
        return original(U, R, M, A, G, e, de, dR, dU)

    _bind(ns, system_dynamic_RK=probe)
    t = float(ns.t_initial)
    steps = []
    for step in range(1, number_steps+1):
        dt = float(dt0*np.sqrt(t))
        tn = t + dt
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


def test_outer_neumann_kinematic_decomposition():
    baseline = _run(DT0, SAMPLE_STEPS["baseline"])
    half = _run(DT0/2.0, SAMPLE_STEPS["half_timestep"])
    result = {
        "N": N,
        "baseline": baseline,
        "half_timestep": half,
        "identity": "e_t' = -(1+w) A e [B' + e' B/((1+w)e)], B=2U/R+(D U)/(D R)",
        "decomposition": "B'=d_r(2U/R)+d_r((D U)/(D R)); derivatives reconstructed locally at outer endpoint",
        "comparison": "direct local derivative of the upstream e RHS vs product-rule prediction",
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }
    print("OUTER_NEUMANN_KINEMATIC_DECOMPOSITION="+json.dumps(result, sort_keys=True))
    assert len(baseline["stage_records"]) == 8
    assert len(half["stage_records"]) == 16
    assert all(s["finite"] for s in baseline["steps"]+half["steps"])
    first = baseline["stage_records"][0]
    assert first["B_prime_local_total"] is not None
    assert first["e_t_prime_local_direct"] is not None
    assert result["upstream_solver_modified"] is False
    assert result["diagnostic_feedback"] is False
