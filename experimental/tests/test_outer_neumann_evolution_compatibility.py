"""Audit compatibility of the imposed outer Neumann condition with SPriBHoS evolution.

The non-excision solver overwrites deve[0]=0 at every RK stage. This diagnostic
measures (i) the unmodified spectral/local derivative of the density at the
outer endpoint, (ii) the imposed derivative passed to the RHS, and (iii) the
outer derivative of the density RHS, which tests whether the Neumann condition
is preserved by the evolution. No boundary condition or solver equation is
changed; diagnostics never feed back into the state.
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
    scale = float(np.max(np.abs(xx-x[0])))
    if scale <= 0 or not np.isfinite(scale):
        return None
    z = (xx-x[0])/scale
    coeff = np.polynomial.polynomial.polyfit(z, yy, degree)
    return float(coeff[1]/scale)


def _finite_value(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _initial(ns):
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D,
          vector_ones=np.ones(ns.N_cheb+1, dtype=float))
    return {"R": np.asarray(r), "M": np.asarray(m),
            "e": np.asarray(e), "U": np.asarray(u),
            "A": np.asarray(a), "G": np.asarray(g)}


def _boundary_profile(ns, e):
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    spectral = D @ np.asarray(e, dtype=float)
    return {
        "spectral_de_outer": _finite_value(spectral[0]),
        "local13_de_outer": _local_derivative_at_outer(x, e),
        "density_outer": _finite_value(e[0]),
        "spectral_de_center": _finite_value(spectral[-1]),
    }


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
        stage = ("k1", "k2", "k3", "k4")[(calls-1) % 4]
        # 'de' is the exact derivative array received by the upstream RHS:
        # computation()/system_RK have already imposed de[0]=0.
        raw_de = D @ np.asarray(e, dtype=float)
        kU, kR, kM, ke = original(U, R, M, A, G, e, de, dR, dU)
        dke = D @ np.asarray(ke, dtype=float)
        records.append({
            "step": (calls-1)//4 + 1,
            "stage": stage,
            "timestep": float(dt0),
            "raw_spectral_de_outer": _finite_value(raw_de[0]),
            "local13_de_outer": _local_derivative_at_outer(x, e),
            "imposed_de_outer": _finite_value(np.asarray(de)[0]),
            "outer_neumann_rhs_residual_spectral": _finite_value(dke[0]),
            "outer_neumann_rhs_residual_local13": _local_derivative_at_outer(x, ke),
            "density_rhs_outer": _finite_value(ke[0]),
            "Rprime_outer": _finite_value(np.asarray(dR)[0]),
            "Uprime_outer": _finite_value(np.asarray(dU)[0]),
        })
        return kU, kR, kM, ke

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
        steps.append({
            "step": step, "time": float(tn), "finite": bool(finite),
            "post_step_density_boundary": _boundary_profile(ns, state["e"]),
        })
        t = tn
        if not finite:
            break
    return {
        "dt0": float(dt0),
        "initial_density_boundary": _boundary_profile(ns, _initial(ns)["e"]),
        "steps": steps,
        "stage_records": records,
    }


def test_outer_neumann_evolution_compatibility():
    baseline = _run(DT0, SAMPLE_STEPS["baseline"])
    half = _run(DT0/2., SAMPLE_STEPS["half_timestep"])
    result = {
        "N": N,
        "baseline": baseline,
        "half_timestep": half,
        "boundary_condition_under_test": "deve[0]=0 imposed at every non-excision RK stage",
        "compatibility_quantity": "D @ (e_t) evaluated at outer node; a preserved Neumann condition requires this to vanish when D @ e is constrained to zero",
        "grid_convention": "x[0]=outer boundary; x[-1]=center",
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }
    print("OUTER_NEUMANN_EVOLUTION_COMPATIBILITY="+json.dumps(result, sort_keys=True))
    assert len(baseline["stage_records"]) == 8
    assert len(half["stage_records"]) == 16
    assert all(s["finite"] for s in baseline["steps"]+half["steps"])
    assert result["upstream_solver_modified"] is False
    assert result["diagnostic_feedback"] is False
