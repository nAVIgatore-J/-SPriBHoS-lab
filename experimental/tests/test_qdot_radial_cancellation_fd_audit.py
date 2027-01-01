"""Radial localization of signed Qdot cancellation and independent FD check.

The analytic chain-rule Qdot is compared with a forward finite difference of
Q=U^2-2M/R after one RK4 step. The experiment is observational only.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions

N_VALUES = (1024, 2048)
EPS_VALUES = (0.0, 0.025, 0.05, 0.1)
FD_STEPS = (1.0e-4, 5.0e-5, 2.5e-5)
RADIAL_BINS = ((5.0, 10.0), (10.0, 20.0), (20.0, 50.0),
               (50.0, 100.0), (100.0, 180.0))


def _initial(ns, eps):
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, R, U, A, M, G = ns.initial_conditions(eps, de, dr, du, da, dm)
    state = {k: np.asarray(v, dtype=float) for k, v in
             zip(("e", "R", "U", "A", "M", "G"), (e, R, U, A, M, G))}
    return state


def _analytic(ns, s):
    e, R, U, A, M, G = (s[k] for k in ("e", "R", "U", "A", "M", "G"))
    ep, Up, Rp = ns.compute_derivatives(e, U, R)
    ep, Up, Rp = [np.asarray(v, dtype=float).copy() for v in (ep, Up, Rp)]
    ep[0] = ep[-1] = 0.0
    Ut, Rt, Mt, _ = ns.system_dynamic_RK(U, R, M, A, G, e, ep, Rp, Up)
    pieces = [np.zeros_like(R) for _ in range(3)]
    valid = slice(2, -2)
    pieces[0][valid] = 2*U[valid]*Ut[valid]
    pieces[1][valid] = -2*Mt[valid]/R[valid]
    pieces[2][valid] = 2*M[valid]*Rt[valid]/R[valid]**2
    return pieces


def _Q(s):
    return s["U"]**2 - 2.0*s["M"]/s["R"]


def _advance(ns, s, h):
    vals = ns.computation(h, float(ns.t_initial)+h, s["R"], s["M"],
                          s["e"], s["U"], s["A"], s["G"])
    U, R, M, e, A, G, _ = vals
    return {"U":np.asarray(U), "R":np.asarray(R), "M":np.asarray(M),
            "e":np.asarray(e), "A":np.asarray(A), "G":np.asarray(G)}


def _norm(a, mask):
    return float(np.linalg.norm(np.asarray(a)[mask]))


def _cos(a, b, mask):
    aa, bb = np.asarray(a)[mask], np.asarray(b)[mask]
    return float(np.dot(aa, bb)/max(np.linalg.norm(aa)*np.linalg.norm(bb), 1.e-300))


def _run(n):
    ns = load_solver_definitions(n_cheb=n, dt0=min(FD_STEPS))
    x = np.asarray(ns.x, dtype=float)
    states = {eps:_initial(ns, eps) for eps in EPS_VALUES}
    analytic = {eps:_analytic(ns, states[eps]) for eps in EPS_VALUES}
    base_terms = analytic[0.0]
    deltas = {eps:[analytic[eps][j]-base_terms[j] for j in range(3)]
              for eps in EPS_VALUES[1:]}
    masks = {}
    core = np.zeros(len(x), dtype=bool)
    core[2:-2] = True
    masks["all_interior"] = core
    for lo, hi in RADIAL_BINS:
        m = (x >= lo) & (x < hi)
        m[:2] = False
        m[-2:] = False
        masks[f"{lo:g}_{hi:g}"] = m

    radial = {}
    for eps in EPS_VALUES[1:]:
        pieces = deltas[eps]
        net = sum(pieces)
        radial[str(eps)] = {}
        for label, mask in masks.items():
            n2, n3, nn = (_norm(pieces[j], mask) for j in (1, 2))
            radial[str(eps)][label] = {
                "T1_l2":_norm(pieces[0], mask),
                "T2_l2":n2, "T3_l2":n3, "net_l2":_norm(net, mask),
                "T2_T3_cosine":_cos(pieces[1], pieces[2], mask),
                "sum_term_norms_over_net":sum(_norm(p, mask) for p in pieces) /
                    max(_norm(net, mask), 1.e-300),
                "T2_plus_T3_l2_over_sum":_norm(pieces[1]+pieces[2], mask) /
                    max(n2+n3, 1.e-300),
            }

    fd = {}
    for h in FD_STEPS:
        qdot_fd = {}
        for eps in EPS_VALUES:
            s0 = states[eps]
            s1 = _advance(ns, s0, h)
            qdot_fd[eps] = (_Q(s1)-_Q(s0))/h
        analytic_delta = sum(deltas[0.025])
        fd_delta = qdot_fd[0.025]-qdot_fd[0.0]
        fd[str(h)] = {
            "fd_delta_l2":_norm(fd_delta, core),
            "analytic_delta_l2":_norm(analytic_delta, core),
            "relative_difference_to_analytic":_norm(fd_delta-analytic_delta, core) /
                max(_norm(analytic_delta, core), 1.e-300),
            "spatial_cosine_to_analytic":_cos(fd_delta, analytic_delta, core),
        }
    return {"N":n, "radial_cancellation":radial,
            "finite_difference_check_epsilon_0.025":fd}


def test_qdot_radial_cancellation_and_fd_validation():
    results = [_run(n) for n in N_VALUES]
    print("QDOT_RADIAL_CANCELLATION_FD_AUDIT="+json.dumps({
        "results":results,
        "Q_definition":"U^2-2M/R",
        "finite_difference":"forward difference after one RK4 computation step",
        "radial_bins":RADIAL_BINS,
        "upstream_solver_modified":False,
        "diagnostic_feedback":False,
    }, sort_keys=True))
    assert len(results) == len(N_VALUES)
    for r in results:
        for values in r["finite_difference_check_epsilon_0.025"].values():
            assert np.isfinite(values["relative_difference_to_analytic"])
