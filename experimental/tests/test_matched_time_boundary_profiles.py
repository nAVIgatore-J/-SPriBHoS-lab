"""Matched-time spatial profiles of U, U', density and Misner-Sharp mass residual.

Runs identical initial data and timestep at N=1024, 2048 and 4096.
The upstream solver is instrumented only; no upstream source is changed.
Profiles are sampled at all four RK stages at matched physical times.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _local_derivative_all(x, y, window=9, degree=6):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.full(y.shape, np.nan)
    half = window // 2
    for i in range(y.size):
        lo = min(max(i-half, 0), y.size-window)
        hi = lo + window
        xx, yy = x[lo:hi], y[lo:hi]
        if not (np.all(np.isfinite(xx)) and np.all(np.isfinite(yy)))):
            continue
        scale = float(np.max(np.abs(xx-x[i])))
        if scale <= 0 or not np.isfinite(scale):
            continue
        z = (xx-x[i])/scale
        c = np.polynomial.polynomial.polyfit(z, yy, degree)
        out[i] = float(c[1]/scale)
    return out


def _summary(a):
    a = np.asarray(a, dtype=float)
    ok = np.isfinite(a)
    if not ok.any():
        return {"finite": 0, "max_abs": None, "rms": None}
    v = a[ok]
    return {"finite": int(ok.sum()), "max_abs": float(np.max(np.abs(v))),
            "rms": float(np.sqrt(np.mean(v*v)))}


def _sample_indices(n):
    # Include the first/last 12 collocation points and matched fractional positions.
    ids = set(range(min(12, n+1)))
    ids.update(range(max(0, n-11), n+1))
    for f in (.01, .05, .10, .50, .90, .95, .99):
        ids.add(int(round(f*n)))
    return sorted(ids)


def _run(n, max_steps=3):
    ns = load_solver_definitions(n_cheb=n, dt0=1.e-3)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))

    ids = _sample_indices(n)
    original_dynamic = ns.system_dynamic_RK
    stage_profiles = []

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        call = len(stage_profiles)
        local_du = _local_derivative_all(ns.x, Up)
        spectral_du = np.asarray(devUp, dtype=float)
        dM = ns.D @ Mp
        rhs_mass = 4.*np.pi*np.asarray(ep)*np.asarray(Rp)**2*np.asarray(devRp)
        mass_res = dM-rhs_mass
        # Relative residual avoids interpreting a large absolute scale by itself.
        mass_scale = np.abs(dM)+np.abs(rhs_mass)+1.e-30
        rel_mass = mass_res/mass_scale
        profile = []
        for j in ids:
            profile.append({
                "j": int(j), "x": float(ns.x[j]),
                "U": float(Up[j]) if np.isfinite(Up[j]) else None,
                "Uprime_spectral": float(spectral_du[j]) if np.isfinite(spectral_du[j]) else None,
                "Uprime_local9": float(local_du[j]) if np.isfinite(local_du[j]) else None,
                "rho": float(ep[j]) if np.isfinite(ep[j]) else None,
                "R": float(Rp[j]) if np.isfinite(Rp[j]) else None,
                "M": float(Mp[j]) if np.isfinite(Mp[j]) else None,
                "mass_residual": float(mass_res[j]) if np.isfinite(mass_res[j]) else None,
                "mass_residual_relative": float(rel_mass[j]) if np.isfinite(rel_mass[j]) else None,
            })
        stage_profiles.append({
            "stage_call": call+1,
            "stage": ("k1", "k2", "k3", "k4")[call%4],
            "step": call//4+1,
            "Uprime_disagreement": _summary(spectral_du-local_du),
            "Uprime_spectral": _summary(spectral_du),
            "Uprime_local9": _summary(local_du),
            "rho": _summary(ep),
            "rho_nonpositive_count": int(np.count_nonzero(np.asarray(ep)<=0)),
            "mass_residual": _summary(mass_res),
            "mass_residual_relative": _summary(rel_mass),
            "outer_edge_max_Uprime_error": float(np.nanmax(np.abs((spectral_du-local_du)[:max(1,int(.01*(n+1)))]))),
            "inner_edge_max_Uprime_error": float(np.nanmax(np.abs((spectral_du-local_du)[-max(1,int(.01*(n+1))):]))),
            "profile": profile,
        })
        return original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    _bind(ns, system_dynamic_RK=dynamic_probe)
    state = {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}
    t = float(ns.t_initial)
    steps = []
    for step in range(1, max_steps+1):
        dt = float(ns.dt0*np.sqrt(t))
        tn = t+dt
        start = len(stage_profiles)
        values = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                                state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {"U": uu, "R": rr, "M": mm, "e": ee, "A": aa, "G": gg}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step": step, "t_start": t, "t_end": tn,
                      "all_fields_finite": bool(finite),
                      "stages": stage_profiles[start:]})
        t = tn
        if not finite:
            break
    return {"N": n, "sample_index_convention": "x[0]=outer radius; x[-1]=center",
            "matched_dt0": 1.e-3, "steps": steps}


def test_matched_time_boundary_profiles():
    results = {str(n): _run(n, 3) for n in (1024, 2048, 4096)}
    print("MATCHED_TIME_BOUNDARY_PROFILES="+json.dumps(results, sort_keys=True))
    assert set(results) == {"1024", "2048", "4096"}
    # The first RK step must be evaluated at the same physical time for all N.
    ends = [results[str(n)]["steps"][0]["t_end"] for n in (1024, 2048, 4096)]
    assert max(ends)-min(ends) < 1.e-14
