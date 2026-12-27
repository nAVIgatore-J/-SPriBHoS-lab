"""Matched-physical-time timestep sensitivity probe at N=4096.

The upstream solver is observed through a wrapper only. Each run starts from
identical initial data and advances to the same physical time. The final step
is clipped to land exactly on that time. No filtered profiles are fed back.
"""
import json
import numpy as np
from scipy.fft import dct

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


N_CHEB = 4096
BASE_DT0 = 1.0e-3
BASELINE_STEPS = 3
DT_FACTORS = (1.0, 0.5)


def _tail(v):
    a = np.asarray(v, dtype=float)
    if not np.all(np.isfinite(a)):
        return None
    c = dct(a, type=1)/(len(a)-1)
    c[0] *= .5
    c[-1] *= .5
    return float(np.linalg.norm(c[int(.9*len(c)):])/(np.linalg.norm(c)+1.e-300))


def _maxabs(v):
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.max(np.abs(a))) if a.size else None


def _ratio_probe(num, den, outer):
    n = len(num)
    a = np.asarray(num, dtype=float)
    b = np.asarray(den, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 1.e-300)
    region = np.zeros(n, dtype=bool)
    region[outer] = True
    valid &= region
    ratio = np.full(n, np.nan)
    ratio[valid] = a[valid]/b[valid]
    ids = np.flatnonzero(valid)
    if not ids.size:
        return {"max_abs": None, "min_abs_denominator": None,
                "index_max_ratio": None, "denominator_at_max_ratio": None}
    imax = int(ids[np.argmax(np.abs(ratio[ids]))])
    return {
        "max_abs": float(abs(ratio[imax])),
        "min_abs_denominator": float(np.min(np.abs(b[ids]))),
        "index_max_ratio": imax,
        "denominator_at_max_ratio": float(abs(b[imax])),
    }


def _q_stats(U, R, M):
    U = np.asarray(U, dtype=float)
    R = np.asarray(R, dtype=float)
    M = np.asarray(M, dtype=float)
    m_over_r = np.zeros_like(M)
    valid = np.abs(R) > 1.e-300
    m_over_r[valid] = M[valid]/R[valid]
    q = 1. + U**2 - 2.*m_over_r
    finite = np.isfinite(q)
    return {
        "q_min": float(np.min(q[finite])) if np.any(finite) else None,
        "q_nonpositive_count": int(np.count_nonzero(finite & (q <= 0))),
        "q_tail10": _tail(q),
        "U_tail10": _tail(U),
    }


def _initial_state(dt0):
    ns = load_solver_definitions(n_cheb=N_CHEB, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D,
          vector_ones=np.ones(N_CHEB+1, dtype=float))
    return ns, {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}


def _target_time():
    ns, _ = _initial_state(BASE_DT0)
    t = float(ns.t_initial)
    for _ in range(BASELINE_STEPS):
        t += BASE_DT0*np.sqrt(t)
    return t


def _run(dt0, target_time):
    ns, state = _initial_state(dt0)
    original = ns.system_dynamic_RK
    stage_records = []
    outer = slice(0, max(1, int(.1*(N_CHEB+1))))

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pressure = 4.*np.pi*np.asarray(Rp)*ns.w*np.asarray(ep)
            mass = np.asarray(Mp)[:-1]/np.asarray(Rp)[:-1]**2
            mass = np.insert(mass, len(mass), 0.)
            density_gradient = ((ns.w/(1.+ns.w)) *
                np.asarray(devep)*np.asarray(Gp)**2 /
                (np.asarray(ep)*np.asarray(devRp)))
            velocity_gradient = np.asarray(devUp)/np.asarray(devRp)
            u_pressure = -np.asarray(Ap)*pressure
            u_mass = -np.asarray(Ap)*mass
            u_density = -np.asarray(Ap)*density_gradient
            u_rhs = u_pressure+u_mass+u_density
            density_ratio = _ratio_probe(devep, devRp, outer)
            velocity_ratio = _ratio_probe(devUp, devRp, outer)
        stage_records.append({
            "step": len(stage_records)//4+1,
            "stage": ("k1", "k2", "k3", "k4")[len(stage_records)%4],
            "e_over_R_gradient_outer10": density_ratio,
            "U_over_R_gradient_outer10": velocity_ratio,
            "U_rhs_tail10": _tail(u_rhs),
            "U_pressure_outer10_max": _maxabs(u_pressure[outer]),
            "U_mass_outer10_max": _maxabs(u_mass[outer]),
            "U_density_gradient_outer10_max": _maxabs(u_density[outer]),
            "U_density_gradient_global_max": _maxabs(u_density),
        })
        return original(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    _bind(ns, system_dynamic_RK=dynamic_probe)
    t = float(ns.t_initial)
    steps = []
    while t < target_time - 1.e-14:
        dt = min(float(dt0*np.sqrt(t)), target_time-t)
        tn = t+dt
        record_start = len(stage_records)
        values = ns.computation(
            dt, tn, state["R"], state["M"], state["e"],
            state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {"U": uu, "R": rr, "M": mm, "e": ee, "A": aa, "G": gg}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({
            "step": len(steps)+1,
            "time": float(tn),
            "dt": float(dt),
            "all_fields_finite": bool(finite),
            "q": _q_stats(state["U"], state["R"], state["M"]),
            "stages": stage_records[record_start:],
        })
        t = tn
        if not finite:
            break
    return {
        "N": N_CHEB, "dt0": float(dt0), "target_time": float(target_time),
        "reached_target": bool(abs(t-target_time) <= 1.e-12),
        "actual_final_time": float(t), "step_count": len(steps),
        "all_steps_finite": bool(all(x["all_fields_finite"] for x in steps)),
        "steps": steps, "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }


def test_matched_time_timestep_sensitivity():
    target = _target_time()
    results = {
        str(factor): _run(BASE_DT0*factor, target)
        for factor in DT_FACTORS
    }
    print("MATCHED_TIME_TIMESTEP_SENSITIVITY="+json.dumps(results, sort_keys=True))
    assert set(results) == {"1.0", "0.5"}
    for result in results.values():
        assert result["N"] == N_CHEB
        assert abs(result["target_time"]-target) < 1.e-14
        assert result["step_count"] >= 1
        assert result["steps"][0]["stages"][0]["stage"] == "k1"
        assert result["upstream_solver_modified"] is False
        assert result["diagnostic_feedback"] is False
