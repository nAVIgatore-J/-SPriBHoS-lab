"""Fine-timestep extension to t=1.02 with RK-stage regularity diagnostics.

Compares three fine timesteps at N=2048. Records positivity,
finite RHS, min |R'|, center parity fit, outer Q and kinematic B'.
Diagnostics are observational only; upstream solver is not modified.
"""
import json
import numpy as np
from numpy.polynomial import polynomial as P

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N_VALUES = (1024, 2048, 4096)
TARGET_TIME = 1.02
DT0 = 6.25e-5
STENCILS = (9, 13, 17, 21)


def _min_location(a, x):
    a = np.asarray(a, dtype=float)
    mask = np.isfinite(a)
    if not mask.any():
        return {"value": None, "index": None, "r": None}
    ids = np.flatnonzero(mask)
    i = int(ids[np.argmin(a[mask])])
    return {"value": float(a[i]), "index": i, "r": float(x[i])}


def _center_fit(x, y, window):
    r = np.asarray(x[-window:], dtype=float)
    v = np.asarray(y[-window:], dtype=float)
    mask = r > 0
    z = (r[mask] / max(float(np.max(r[mask])), 1.e-300))**2
    coeff = P.polyfit(z, v[mask], min(3, len(z)-1))
    fit = P.polyval(z, coeff)
    scale = max(float(np.max(np.abs(v[mask]))), 1.e-300)
    return {
        "window": window, "e0_fit": float(P.polyval(0., coeff)),
        "rms_rel_resid": float(np.sqrt(np.mean((v[mask]-fit)**2))/scale),
        "max_rel_resid": float(np.max(np.abs(v[mask]-fit))/scale),
    }


def _run(n, dt0):
    ns = load_solver_definitions(n_cheb=n, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))
    original_static = ns.system_static
    original_dynamic = ns.system_dynamic_RK
    records = []
    calls = {"static": 0, "dynamic": 0}

    def static_probe(epc, Mpc, Rpc, Upc, e_FRWc):
        calls["static"] += 1
        rho = np.asarray(epc, dtype=float)
        U = np.asarray(Upc, dtype=float)
        R = np.asarray(Rpc, dtype=float)
        M = np.asarray(Mpc, dtype=float)
        q = 1. + U**2 - 2.*np.divide(M, R, out=np.zeros_like(M), where=R != 0)
        records.append({
            "kind": "static", "call": calls["static"],
            "rho_min": _min_location(rho, x),
            "rho_nonpositive": int(np.count_nonzero(rho <= 0)),
            "Q_min": _min_location(q, x),
            "Q_nonpositive": int(np.count_nonzero(q <= 0)),
            "Q_outer": [float(v) for v in q[:3]],
            "center_e_fits": [_center_fit(x, rho, w) for w in STENCILS],
            "inputs_finite": bool(all(np.all(np.isfinite(v)) for v in (rho,U,R,M))),
        })
        return original_static(epc, Mpc, Rpc, Upc, e_FRWc)

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        calls["dynamic"] += 1
        U, R = np.asarray(Up), np.asarray(Rp)
        dU, dR = np.asarray(devUp), np.asarray(devRp)
        velocity = np.divide(dU, dR, out=np.full_like(dU, np.nan), where=dR != 0)
        velocity[-1] = dU[-1]/dR[-1] if dR[-1] != 0 else np.nan
        ur = np.divide(U, R, out=np.full_like(U, np.nan), where=R != 0)
        ur[-1] = velocity[-1]
        B = 2.*ur + velocity
        dB = np.asarray(ns.D) @ B
        result = original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)
        records.append({
            "kind": "dynamic", "call": calls["dynamic"],
            "min_abs_Rprime": float(np.nanmin(np.abs(dR))),
            "B_outer": float(B[0]), "Bprime_outer_spectral": float(dB[0]),
            "Bprime_center_spectral": float(dB[-1]),
            "rhs_finite": {k: bool(np.all(np.isfinite(v))) for k,v in
                           zip(("Ut","Rt","Mt","et"), result)},
            "G_finite": bool(np.all(np.isfinite(Gp))),
        })
        return result

    _bind(ns, system_static=static_probe, system_dynamic_RK=dynamic_probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t = float(ns.t_initial)
    steps = []
    first_event = None
    while t < TARGET_TIME - 1.e-14 and len(steps) < 500:
        dt = min(float(dt0*np.sqrt(t)), TARGET_TIME-t)
        tn = t + dt
        start = len(records)
        vals = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                              state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = vals
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        finite = {k: bool(np.all(np.isfinite(v))) for k,v in state.items()}
        stage_records = records[start:]
        if first_event is None:
            for rec in stage_records:
                events = []
                if rec.get("rho_nonpositive", 0): events.append("density_nonpositive")
                if rec.get("Q_nonpositive", 0): events.append("Q_nonpositive")
                if rec.get("G_finite") is False: events.append("G_nonfinite")
                if rec.get("rhs_finite") and not all(rec["rhs_finite"].values()):
                    events.append("rhs_nonfinite")
                if events:
                    first_event = {"time": tn, "events": events, "record": rec}
                    break
        steps.append({"time": tn, "dt": dt, "stages": stage_records,
                      "terminal_finite": finite,
                      "rho_min_post": _min_location(state["e"], x)})
        t = tn
        if not all(finite.values()):
            if first_event is None:
                first_event = {"time": t, "events": ["post_step_nonfinite"]}
            break
    q = 1. + state["U"]**2 - 2.*np.divide(
        state["M"], state["R"], out=np.zeros_like(state["M"]),
        where=state["R"] != 0)
    return {
        "N": n, "x": x.tolist(), "dt0": dt0, "reached_time": t, "target_reached": t >= TARGET_TIME-1.e-14,
        "steps": len(steps), "all_terminal_fields_finite": all(
            np.all(np.isfinite(v)) for v in state.values()),
        "rho_min_final": _min_location(state["e"], x),
        "Q_min_final": _min_location(q, x),
        "Q_outer_final": [float(v) for v in q[:3]],
        "center_e_fits_final": [_center_fit(x, state["e"], w) for w in STENCILS],
        "first_event": first_event, "step_records": steps,
        "final_fields": {k: v.tolist() for k,v in state.items()},
        "Q_final": q.tolist(), "diagnostic_feedback": False,
        "upstream_solver_modified": False,
    }


def _error(a, xa, b, xb):
    a, xa = np.asarray(a, dtype=float), np.asarray(xa, dtype=float)
    b, xb = np.asarray(b, dtype=float), np.asarray(xb, dtype=float)
    # Compare on the finer run's physical radial nodes, not by array index.
    if len(xa) >= len(xb):
        xref = xa
    else:
        xref = xb
    order_a = np.argsort(xa)
    order_b = np.argsort(xb)
    order_ref = np.argsort(xref)
    xref_sorted = xref[order_ref]
    aa = np.interp(xref_sorted, xa[order_a], a[order_a])
    bb = np.interp(xref_sorted, xb[order_b], b[order_b])
    delta = aa-bb
    scale_l2 = max(np.linalg.norm(aa), np.linalg.norm(bb), 1.e-300)
    scale_inf = max(np.max(np.abs(aa)), np.max(np.abs(bb)), 1.e-300)
    k = int(np.argmax(np.abs(delta)))
    return {
        "relative_l2_symmetric": float(np.linalg.norm(delta)/scale_l2),
        "relative_linf_symmetric": float(np.max(np.abs(delta))/scale_inf),
        "max_abs": float(np.max(np.abs(delta))),
        "max_abs_radius": float(xref_sorted[k]),
    }


def test_spatial_resolution_convergence_to_102():
    runs = [_run(n, DT0) for n in N_VALUES]
    comparisons = {}
    if all(r["target_reached"] and r["all_terminal_fields_finite"] for r in runs):
        for i, j in ((0, 1), (1, 2), (0, 2)):
            pair = "N" + str(N_VALUES[i]) + "_vs_N" + str(N_VALUES[j])
            comparisons[pair] = {
                name: _error(runs[i]["final_fields"][name], runs[i]["x"],
                             runs[j]["final_fields"][name], runs[j]["x"])
                for name in ("e", "U", "R", "M", "A", "G")
            }
            comparisons[pair]["Q"] = _error(runs[i]["Q_final"], runs[i]["x"], runs[j]["Q_final"], runs[j]["x"])
    result = {"N_values": N_VALUES, "dt0": DT0, "target_time": TARGET_TIME,
              "runs": [{k:v for k,v in r.items() if k not in ("final_fields","Q_final","step_records")} for r in runs],
              "spatial_profile_comparison": comparisons,
              "diagnostic_feedback": False, "upstream_solver_modified": False}
    print("SPATIAL_RESOLUTION_CONVERGENCE_102=" + json.dumps(result, sort_keys=True))
    assert len(runs) == 3
    assert all(r["target_reached"] for r in runs), "A resolution failed to reach t=1.02"
    assert all(r["all_terminal_fields_finite"] for r in runs), "A resolution ended with non-finite fields"
