"""Track the epsilon-dependent Misner--Sharp residual during evolution.

For each resolution, evolve epsilon=0, .025, .05, .1 to common sample times.
Subtract the epsilon=0 background residual and test whether the perturbative
residual retains its initial epsilon^4 scaling and spatial profile.
Observational only; no upstream solver changes or feedback.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions

N_VALUES = (1024, 2048)
EPS_VALUES = (0.0, 0.025, 0.05, 0.1)
DT0 = 6.25e-5
SAMPLE_TIMES = (1.0, 1.005, 1.01, 1.02)


def _residual(ns, state):
    D = np.asarray(ns.D, dtype=float)
    R = np.asarray(state["R"], dtype=float)
    M = np.asarray(state["M"], dtype=float)
    e = np.asarray(state["e"], dtype=float)
    Rp = D @ R
    return D @ M - 4.0*np.pi*e*R**2*Rp


def _qdot(ns, state):
    e, R, U, A, M, G = (np.asarray(state[k], dtype=float) for k in
                         ("e", "R", "U", "A", "M", "G"))
    ep, Up, Rp = ns.compute_derivatives(e, U, R)
    ep, Up, Rp = [np.asarray(v, dtype=float).copy() for v in (ep, Up, Rp)]
    ep[0] = ep[-1] = 0.0
    Ut, Rt, Mt, _ = ns.system_dynamic_RK(U, R, M, A, G, e, ep, Rp, Up)
    Ut, Rt, Mt = [np.asarray(v, dtype=float) for v in (Ut, Rt, Mt)]
    result = np.zeros_like(R)
    valid = slice(2, -2)
    result[valid] = (2.0*U[valid]*Ut[valid]
        - 2.0*Mt[valid]/R[valid]
        + 2.0*M[valid]*Rt[valid]/R[valid]**2)
    return result


def _evolve(n, epsilon):
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, R, U, A, M, G = ns.initial_conditions(epsilon, de, dr, du, da, dm)
    state = {k: np.asarray(v, dtype=float) for k, v in
             zip(("e", "R", "U", "A", "M", "G"), (e, R, U, A, M, G))}
    x = np.asarray(ns.x, dtype=float)
    snapshots = {1.0: {"residual": _residual(ns, state),
                       "qdot": _qdot(ns, state)}}
    t = float(ns.t_initial)
    sample_index = 1
    while t < SAMPLE_TIMES[-1] - 1.e-14:
        dt = min(DT0*np.sqrt(t), SAMPLE_TIMES[-1]-t)
        tn = t + dt
        vals = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                              state["U"], state["A"], state["G"])
        U1, R1, M1, e1, A1, G1, _ = vals
        state = {"U":np.asarray(U1), "R":np.asarray(R1), "M":np.asarray(M1),
                 "e":np.asarray(e1), "A":np.asarray(A1), "G":np.asarray(G1)}
        t = tn
        while sample_index < len(SAMPLE_TIMES) and t >= SAMPLE_TIMES[sample_index]-1.e-14:
            snapshots[SAMPLE_TIMES[sample_index]] = {
                "residual": _residual(ns, state),
                "qdot": _qdot(ns, state),
            }
            sample_index += 1
    return x, snapshots


def _norm(v, mask):
    return float(np.linalg.norm(np.asarray(v)[mask]))


def _diagnose_resolution(n):
    runs = {eps: _evolve(n, eps) for eps in EPS_VALUES}
    x = runs[0.0][0]
    core = np.zeros(len(x), dtype=bool)
    core[2:-2] = True
    rows = []
    for time in SAMPLE_TIMES:
        baseline = runs[0.0][1][time]["residual"]
        deltas = {eps: runs[eps][1][time]["residual"]-baseline
                  for eps in EPS_VALUES[1:]}
        norms = np.array([_norm(deltas[eps], core) for eps in EPS_VALUES[1:]])
        slope = float(np.polyfit(np.log(EPS_VALUES[1:]), np.log(norms), 1)[0])
        scaled = {eps: deltas[eps]/eps**4 for eps in EPS_VALUES[1:]}
        ref = scaled[0.025]
        profile = []
        for eps in EPS_VALUES[2:]:
            other = scaled[eps]
            cosine = float(np.dot(ref[core], other[core]) /
                max(np.linalg.norm(ref[core])*np.linalg.norm(other[core]),1e-300))
            rel = _norm(ref-other, core)/max(_norm(ref,core),1e-300)
            profile.append({"epsilon":eps,"scaled_profile_cosine":cosine,
                            "scaled_profile_relative_difference":rel})
        qdot_baseline = runs[0.0][1][time]["qdot"]
        qdot_deltas = {eps: runs[eps][1][time]["qdot"]-qdot_baseline
                       for eps in EPS_VALUES[1:]}
        qdot_norms = np.array([_norm(qdot_deltas[eps], core)
                               for eps in EPS_VALUES[1:]])
        qdot_slope = float(np.polyfit(
            np.log(EPS_VALUES[1:]), np.log(qdot_norms), 1)[0])
        qdot_scaled = {eps: qdot_deltas[eps]/eps**4
                       for eps in EPS_VALUES[1:]}
        qdot_ref = qdot_scaled[0.025]
        qdot_profiles = []
        for eps in EPS_VALUES[2:]:
            other = qdot_scaled[eps]
            cosine = float(np.dot(qdot_ref[core], other[core]) /
                max(np.linalg.norm(qdot_ref[core])*np.linalg.norm(other[core]),1e-300))
            rel = _norm(qdot_ref-other, core)/max(_norm(qdot_ref,core),1e-300)
            qdot_profiles.append({"epsilon":eps,"scaled_profile_cosine":cosine,
                                  "scaled_profile_relative_difference":rel})
        residual_qdot_shape = {}
        for eps in EPS_VALUES[1:]:
            a, b = deltas[eps][core], qdot_deltas[eps][core]
            residual_qdot_shape[str(eps)] = float(
                np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-300))
        rows.append({
            "time":time,
            "epsilon_delta_residual_l2":{str(eps):_norm(deltas[eps],core)
                                         for eps in EPS_VALUES[1:]},
            "epsilon_scaling_slope":slope,
            "baseline_epsilon0_residual_l2":_norm(baseline,core),
            "scaled_profile_comparisons":profile,
            "qdot_epsilon_delta_l2": {
                str(eps):_norm(qdot_deltas[eps],core) for eps in EPS_VALUES[1:]},
            "qdot_epsilon_scaling_slope":qdot_slope,
            "qdot_scaled_profile_comparisons":qdot_profiles,
            "residual_qdot_spatial_cosine":residual_qdot_shape,
        })
    return {"N":n,"samples":rows}


def test_mass_constraint_residual_epsilon_transport():
    results=[_diagnose_resolution(n) for n in N_VALUES]
    print("MASS_CONSTRAINT_RESIDUAL_EPSILON_TRANSPORT="+json.dumps({
        "results":results,
        "epsilon_values":EPS_VALUES,
        "sample_times":SAMPLE_TIMES,
        "interpretation":("epsilon scaling of both the Misner-Sharp residual and "
                          "instantaneous analytic Qdot, each after subtracting its "
                          "epsilon=0 background; spatial cosine is descriptive only"),
        "upstream_solver_modified":False,
        "diagnostic_feedback":False,
    },sort_keys=True))
    assert len(results)==len(N_VALUES)
    assert all(np.isfinite(s["epsilon_scaling_slope"]) and
               np.isfinite(s["qdot_epsilon_scaling_slope"])
               for r in results for s in r["samples"])
