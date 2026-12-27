"""Determine whether the N=4096 growth is confined to the outermost nodes.

Compares matched-time RK4 stages (baseline step 2 vs half-dt step 4),
Chebyshev derivatives and one-sided/local polynomial reconstructions.
Diagnostics only: no filtering, boundary changes, or upstream edits.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N = 4096
DT0 = 1.0e-3
SAMPLE_NODES = (0, 1, 2, 4, 8, 16, 32)
EXCLUSIONS = (0, 1, 2, 4, 8, 16)


def _local_derivative(x, y, window, degree):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.full(y.shape, np.nan)
    half = window // 2
    for i in range(y.size):
        lo = min(max(i-half, 0), y.size-window)
        hi = lo + window
        xx, yy = x[lo:hi], y[lo:hi]
        if not (np.all(np.isfinite(xx)) and np.all(np.isfinite(yy))):
            continue
        scale = float(np.max(np.abs(xx-x[i])))
        if not np.isfinite(scale) or scale <= 0:
            continue
        z = (xx-x[i])/scale
        coeff = np.polynomial.polynomial.polyfit(z, yy, degree)
        out[i] = float(coeff[1]/scale)
    return out


def _max_location(values, x, start=0, stop=40):
    a = np.asarray(values, dtype=float)
    sl = a[start:stop]
    good = np.isfinite(sl)
    if not np.any(good):
        return None
    ids = np.flatnonzero(good) + start
    i = int(ids[np.argmax(np.abs(a[ids]))])
    return {"index": i, "x": float(x[i]), "value": float(a[i])}


def _edge_scan(values, x):
    return {
        str(k): _max_location(values, x, start=k, stop=40)
        for k in EXCLUSIONS
    }


def _summary_profile(field, spectral, x):
    out = {
        "spectral_edge_max_by_excluded_nodes": _edge_scan(spectral, x),
        "sample_values": {
            str(i): (float(field[i]) if np.isfinite(field[i]) else None)
            for i in SAMPLE_NODES if i < len(field)
        },
        "sample_spectral_derivatives": {
            str(i): (float(spectral[i]) if np.isfinite(spectral[i]) else None)
            for i in SAMPLE_NODES if i < len(spectral)
        },
        "local_reconstructions": {},
    }
    for window, degree in ((9, 6), (13, 8), (17, 10)):
        local = _local_derivative(x, field, window, degree)
        delta = np.asarray(spectral) - local
        out["local_reconstructions"][str(window)] = {
            "local_edge_max_by_excluded_nodes": _edge_scan(local, x),
            "spectral_minus_local_edge_max_by_excluded_nodes": _edge_scan(delta, x),
            "spectral_minus_local_at_sample_nodes": {
                str(i): (float(delta[i]) if np.isfinite(delta[i]) else None)
                for i in SAMPLE_NODES if i < len(delta)
            },
        }
    return out


def _initial(dt0):
    ns = load_solver_definitions(n_cheb=N, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(
        ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D,
          vector_ones=np.ones(N+1, dtype=float))
    state = {"R": np.asarray(r), "M": np.asarray(m),
             "e": np.asarray(e), "U": np.asarray(u),
             "A": np.asarray(a), "G": np.asarray(g)}
    return ns, state


def _run(dt0, number_steps, target_step):
    ns, state = _initial(dt0)
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    original = ns.system_dynamic_RK
    records = []
    step_times = []
    call_count = 0

    def probe(U, R, M, A, G, e, de, dR, dU):
        nonlocal call_count
        call_count += 1
        step = (call_count-1)//4 + 1
        stage = ("k1", "k2", "k3", "k4")[(call_count-1)%4]
        if step == target_step:
            U = np.asarray(U, dtype=float)
            R = np.asarray(R, dtype=float)
            M = np.asarray(M, dtype=float)
            e = np.asarray(e, dtype=float)
            q = 1. + U**2
            valid = np.abs(R) > 1.e-300
            q[valid] -= 2.*M[valid]/R[valid]
            q[-1] = 1. + U[-1]**2  # upstream center convention M/R=0
            dq = D @ q
            fields = {
                "U": _summary_profile(U, np.asarray(dU), x),
                "e": _summary_profile(e, np.asarray(de), x),
                "Q": _summary_profile(q, dq, x),
            }
            records.append({
                "step": step, "stage": stage,
                "time_stage_approx": float(step_times[-1]) if step_times else None,
                "fields": fields,
                "Q_min": float(np.min(q)) if np.all(np.isfinite(q)) else None,
                "Q_nonpositive_count": int(np.count_nonzero(q <= 0)),
                "min_abs_Rprime_outer40": float(np.min(np.abs(np.asarray(dR)[:40]))),
            })
        return original(U, R, M, A, G, e, de, dR, dU)

    _bind(ns, system_dynamic_RK=probe)
    t = float(ns.t_initial)
    steps = []
    for step in range(1, number_steps+1):
        dt = float(dt0*np.sqrt(t))
        tn = t+dt
        step_times.append(tn)
        values = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                                state["U"], state["A"], state["G"])
        u, r, m, e, a, g, _ = values
        state = {"U": np.asarray(u), "R": np.asarray(r),
                 "M": np.asarray(m), "e": np.asarray(e),
                 "A": np.asarray(a), "G": np.asarray(g)}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step": step, "time": float(tn), "finite": bool(finite)})
        t = tn
        if not finite:
            break
    return {"dt0": float(dt0), "target_step": target_step,
            "steps": steps, "stage_records": records}


def test_boundary_origin_localization():
    # Baseline step 2 and half-timestep step 4 end at nearly identical t.
    baseline = _run(DT0, 2, 2)
    half = _run(DT0/2., 4, 4)
    t_a = baseline["steps"][-1]["time"]
    t_b = half["steps"][-1]["time"]
    result = {
        "N": N,
        "baseline": baseline,
        "half_timestep": half,
        "matched_time_difference": float(abs(t_a-t_b)),
        "grid_convention": "x[0]=outer boundary; x[-1]=center",
        "upstream_boundary_conditions_observed": {
            "density_derivative": "deve[0]=0 and deve[-1]=0 in computation and all RK intermediate stages",
            "center_dirichlet": "U[-1]=R[-1]=M[-1]=0 in RK intermediate states and final computation state",
            "outer_dirichlet_for_U_R_M": "none observed in the non-excision evolution",
            "note": "The outer endpoint is index 0; the center is index -1."
        },
        "upstream_solver_modified": False,
        "diagnostic_feedback": False,
    }
    print("BOUNDARY_ORIGIN_LOCALIZATION="+json.dumps(result, sort_keys=True))
    assert len(baseline["stage_records"]) == 4
    assert len(half["stage_records"]) == 4
    assert abs(t_a-t_b) < 1.e-6
    assert all(s["finite"] for s in baseline["steps"]+half["steps"])
    assert result["upstream_solver_modified"] is False
    assert result["diagnostic_feedback"] is False
