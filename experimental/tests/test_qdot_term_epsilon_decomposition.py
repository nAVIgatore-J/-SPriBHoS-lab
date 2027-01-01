"""Decompose the epsilon-dependent instantaneous Qdot into signed terms.

This is observational only: it reuses the upstream RHS and never modifies it.
Each term and the assembled Qdot are baseline-subtracted at epsilon=0.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions

N_VALUES = (1024, 2048)
EPS_VALUES = (0.0, 0.025, 0.05, 0.1)
DT0 = 6.25e-5
SAMPLE_TIMES = (1.0, 1.005, 1.01, 1.02)


def _qdot_terms(ns, state):
    e, R, U, A, M, G = (np.asarray(state[k], dtype=float) for k in
                         ("e", "R", "U", "A", "M", "G"))
    ep, Up, Rp = ns.compute_derivatives(e, U, R)
    ep, Up, Rp = [np.asarray(v, dtype=float).copy() for v in (ep, Up, Rp)]
    ep[0] = ep[-1] = 0.0
    Ut, Rt, Mt, _ = ns.system_dynamic_RK(U, R, M, A, G, e, ep, Rp, Up)
    Ut, Rt, Mt = [np.asarray(v, dtype=float) for v in (Ut, Rt, Mt)]
    terms = [np.zeros_like(R) for _ in range(3)]
    valid = slice(2, -2)
    terms[0][valid] = 2.0*U[valid]*Ut[valid]
    terms[1][valid] = -2.0*Mt[valid]/R[valid]
    terms[2][valid] = 2.0*M[valid]*Rt[valid]/R[valid]**2
    return terms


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
    snapshots = {1.0: _qdot_terms(ns, state)}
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
            snapshots[SAMPLE_TIMES[sample_index]] = _qdot_terms(ns, state)
            sample_index += 1
    return x, snapshots


def _norm(v, mask):
    return float(np.linalg.norm(np.asarray(v)[mask]))


def _diagnose(n):
    runs = {eps: _evolve(n, eps) for eps in EPS_VALUES}
    x = runs[0.0][0]
    core = np.zeros(len(x), dtype=bool)
    core[2:-2] = True
    rows = []
    for time in SAMPLE_TIMES:
        baseline = runs[0.0][1][time]
        deltas = {
            eps: [runs[eps][1][time][j]-baseline[j] for j in range(3)]
            for eps in EPS_VALUES[1:]
        }
        nets = {eps: sum(deltas[eps]) for eps in EPS_VALUES[1:]}
        term_slopes = []
        for j in range(3):
            values = np.array([_norm(deltas[eps][j], core)
                               for eps in EPS_VALUES[1:]])
            term_slopes.append(float(np.polyfit(
                np.log(EPS_VALUES[1:]), np.log(np.maximum(values,1.e-300)), 1)[0]))
        net_values = np.array([_norm(nets[eps], core) for eps in EPS_VALUES[1:]])
        net_slope = float(np.polyfit(
            np.log(EPS_VALUES[1:]), np.log(np.maximum(net_values,1.e-300)), 1)[0])
        per_epsilon = {}
        for eps in EPS_VALUES[1:]:
            pieces = deltas[eps]
            net = nets[eps]
            net2 = max(float(np.dot(net[core],net[core])),1.e-300)
            norms = [_norm(v,core) for v in pieces]
            projections = [float(np.dot(v[core],net[core])/net2) for v in pieces]
            pairwise = {
                "T1_T2_cosine": float(np.dot(pieces[0][core],pieces[1][core]) /
                    max(np.linalg.norm(pieces[0][core])*np.linalg.norm(pieces[1][core]),1.e-300)),
                "T1_T3_cosine": float(np.dot(pieces[0][core],pieces[2][core]) /
                    max(np.linalg.norm(pieces[0][core])*np.linalg.norm(pieces[2][core]),1.e-300)),
                "T2_T3_cosine": float(np.dot(pieces[1][core],pieces[2][core]) /
                    max(np.linalg.norm(pieces[1][core])*np.linalg.norm(pieces[2][core]),1.e-300)),
            }
            per_epsilon[str(eps)] = {
                "term_l2": norms,
                "net_l2": _norm(net,core),
                "sum_term_norms_over_net_norm": sum(norms)/max(_norm(net,core),1.e-300),
                "signed_projections_onto_net": projections,
                "pairwise_cosines": pairwise,
                "assembly_closure_relative": _norm(sum(pieces)-net,core) /
                    max(_norm(net,core),1.e-300),
            }
        rows.append({"time":time,"term_epsilon_slopes":term_slopes,
                     "net_epsilon_slope":net_slope,"epsilon":per_epsilon})
    return {"N":n,"samples":rows}


def test_qdot_term_epsilon_decomposition():
    results = [_diagnose(n) for n in N_VALUES]
    print("QDOT_TERM_EPSILON_DECOMPOSITION="+json.dumps({
        "results":results,
        "term_order":["T1=2*U*Ut","T2=-2*Mt/R","T3=2*M*Rt/R^2"],
        "epsilon_values":EPS_VALUES,"sample_times":SAMPLE_TIMES,
        "upstream_solver_modified":False,"diagnostic_feedback":False,
    },sort_keys=True))
    assert len(results) == len(N_VALUES)
    assert all(np.isfinite(s["net_epsilon_slope"]) and
               all(np.isfinite(v) for v in s["term_epsilon_slopes"])
               for r in results for s in r["samples"])
