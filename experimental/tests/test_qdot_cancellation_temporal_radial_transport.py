"""Temporal and radial transport of Qdot cancellation versus Misner-Sharp residual.

At common evolved snapshots, compare baseline-subtracted Qdot term cancellation
with the baseline-subtracted radial mass-constraint residual in fixed x bins.
All norms are unweighted collocation-sample L2 norms; observational only.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions

N_VALUES = (1024, 2048)
EPS_VALUES = (0.0, 0.025, 0.05, 0.1)
DT0 = 6.25e-5
SAMPLE_TIMES = (1.0, 1.005, 1.010, 1.020)
RADIAL_BINS = ((5.0, 10.0), (10.0, 20.0), (20.0, 50.0),
               (50.0, 100.0), (100.0, 180.0))


def _initial(ns, eps):
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, R, U, A, M, G = ns.initial_conditions(eps, de, dr, du, da, dm)
    return {k: np.asarray(v, dtype=float) for k, v in
            zip(("e", "R", "U", "A", "M", "G"), (e, R, U, A, M, G))}


def _terms(ns, s):
    e, R, U, A, M, G = (s[k] for k in ("e", "R", "U", "A", "M", "G"))
    ep, Up, Rp = ns.compute_derivatives(e, U, R)
    ep, Up, Rp = [np.asarray(v, dtype=float).copy() for v in (ep, Up, Rp)]
    ep[0] = ep[-1] = 0.0
    Ut, Rt, Mt, _ = ns.system_dynamic_RK(U, R, M, A, G, e, ep, Rp, Up)
    Ut, Rt, Mt = [np.asarray(v, dtype=float) for v in (Ut, Rt, Mt)]
    out = [np.zeros_like(R) for _ in range(3)]
    valid = slice(2, -2)
    out[0][valid] = 2.0*U[valid]*Ut[valid]
    out[1][valid] = -2.0*Mt[valid]/R[valid]
    out[2][valid] = 2.0*M[valid]*Rt[valid]/R[valid]**2
    return out


def _mass_residual(ns, s):
    D = np.asarray(ns.D, dtype=float)
    R, M, e = s["R"], s["M"], s["e"]
    Rp = D @ R
    return D @ M - 4.0*np.pi*e*R**2*Rp


def _evolve(n, eps):
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    state = _initial(ns, eps)
    snapshots = {1.0: {"terms": _terms(ns, state),
                       "mass_residual": _mass_residual(ns, state)}}
    t = float(ns.t_initial)
    sample_index = 1
    while t < SAMPLE_TIMES[-1] - 1.e-14:
        dt = min(DT0*np.sqrt(t), SAMPLE_TIMES[-1]-t)
        tn = t + dt
        vals = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                              state["U"], state["A"], state["G"])
        U, R, M, e, A, G, _ = vals
        state = {"U":np.asarray(U), "R":np.asarray(R), "M":np.asarray(M),
                 "e":np.asarray(e), "A":np.asarray(A), "G":np.asarray(G)}
        t = tn
        while sample_index < len(SAMPLE_TIMES) and t >= SAMPLE_TIMES[sample_index]-1.e-14:
            snapshots[SAMPLE_TIMES[sample_index]] = {
                "terms": _terms(ns, state),
                "mass_residual": _mass_residual(ns, state)}
            sample_index += 1
    return np.asarray(ns.x, dtype=float), snapshots


def _norm(a, mask):
    return float(np.linalg.norm(np.asarray(a)[mask]))


def _cos(a, b, mask):
    aa, bb = np.asarray(a)[mask], np.asarray(b)[mask]
    return float(np.dot(aa, bb)/max(np.linalg.norm(aa)*np.linalg.norm(bb), 1.e-300))


def _diagnose(n):
    runs = {eps: _evolve(n, eps) for eps in EPS_VALUES}
    x = runs[0.0][0]
    masks = {}
    core = np.zeros(len(x), dtype=bool)
    core[2:-2] = True
    masks["all_interior"] = core
    for lo, hi in RADIAL_BINS:
        m = (x >= lo) & (x < hi)
        m[:2] = False
        m[-2:] = False
        masks[f"{lo:g}_{hi:g}"] = m

    samples = []
    for time in SAMPLE_TIMES:
        base_terms = runs[0.0][1][time]["terms"]
        base_residual = runs[0.0][1][time]["mass_residual"]
        deltas = {}
        for eps in EPS_VALUES[1:]:
            cur_terms = runs[eps][1][time]["terms"]
            deltas[eps] = [cur_terms[j]-base_terms[j] for j in range(3)]
        residual_delta = {
            eps: runs[eps][1][time]["mass_residual"]-base_residual
            for eps in EPS_VALUES[1:]}
        by_epsilon = {}
        for eps in EPS_VALUES[1:]:
            pieces = deltas[eps]
            net = sum(pieces)
            by_epsilon[str(eps)] = {}
            for label, mask in masks.items():
                n1, n2, n3 = (_norm(p, mask) for p in pieces)
                net_norm = _norm(net, mask)
                res_norm = _norm(residual_delta[eps], mask)
                by_epsilon[str(eps)][label] = {
                    "T1_l2":n1, "T2_l2":n2, "T3_l2":n3,
                    "qdot_net_l2":net_norm,
                    "T2_T3_cosine":_cos(pieces[1], pieces[2], mask),
                    "T2_plus_T3_l2_over_sum":_norm(pieces[1]+pieces[2], mask) /
                        max(n2+n3, 1.e-300),
                    "sum_term_norms_over_qdot_net":(n1+n2+n3)/max(net_norm,1.e-300),
                    "mass_residual_delta_l2":res_norm,
                    "qdot_net_mass_residual_cosine":_cos(net,residual_delta[eps],mask),
                }
        samples.append({"time":time,"by_epsilon":by_epsilon})
    return {"N":n,"samples":samples}


def test_qdot_cancellation_temporal_radial_transport():
    results = [_diagnose(n) for n in N_VALUES]
    print("QDOT_CANCELLATION_TEMPORAL_RADIAL_TRANSPORT="+json.dumps({
        "results":results, "epsilon_values":EPS_VALUES,
        "sample_times":SAMPLE_TIMES, "radial_bins_x":RADIAL_BINS,
        "norm_definition":"unweighted collocation-sample L2",
        "mass_constraint":"D_x M - 4*pi*e*R^2*D_x R",
        "qdot_definition":"2*U*Ut - 2*Mt/R + 2*M*Rt/R^2",
        "baseline_subtraction":"each epsilon result minus epsilon=0 at same time",
        "upstream_solver_modified":False, "diagnostic_feedback":False,
    }, sort_keys=True))
    assert len(results) == len(N_VALUES)
    for result in results:
        assert len(result["samples"]) == len(SAMPLE_TIMES)
        for sample in result["samples"]:
            for eps_data in sample["by_epsilon"].values():
                for metrics in eps_data.values():
                    assert np.isfinite(metrics["qdot_net_l2"])
                    assert np.isfinite(metrics["mass_residual_delta_l2"])
                    assert np.isfinite(metrics["qdot_net_mass_residual_cosine"])
