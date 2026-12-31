"""First-step propagation and Misner--Sharp residual audit (diagnostic revision 2).

The upstream solver is loaded unchanged. The only intervention is a diagnostic
replacement of the initial lapse A by system_static(A) before one RK4 step.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions

INTERVALS = {1024: 1.0e-3, 2048: 2.5e-4, 4096: 6.25e-5}


def _state(ns):
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww
    )
    return tuple(np.asarray(v, dtype=float).copy() for v in
                 ns.initial_conditions(ns.epsrr, de, dr, du, da, dm))


def _interior_mask(x):
    q = (x-np.min(x))/max(float(np.max(x)-np.min(x)), 1.0e-300)
    return (q >= 0.05) & (q <= 0.95)


def _norm_delta(a, b, mask):
    aa, bb = np.asarray(a)[mask], np.asarray(b)[mask]
    return {
        "delta_l2": float(np.linalg.norm(aa-bb)),
        "relative_l2": float(np.linalg.norm(aa-bb) /
                             max(np.linalg.norm(aa), np.linalg.norm(bb), 1e-300)),
        "delta_linf": float(np.max(np.abs(aa-bb))),
    }


def _rhs(ns, state, A, G):
    e, R, U, _, M, _ = state
    ep, Up, Rp = ns.compute_derivatives(e, U, R)
    ep, Up, Rp = [np.asarray(v, dtype=float).copy() for v in (ep, Up, Rp)]
    ep[0] = ep[-1] = 0.0
    values = ns.system_dynamic_RK(U, R, M, A, G, e, ep, Rp, Up)
    return tuple(np.asarray(v, dtype=float) for v in values)


def _diagnostics(ns, state, t):
    e, R, U, A, M, G = state
    Dm = np.asarray(ns.D @ M, dtype=float)
    Dr = np.asarray(ns.D @ R, dtype=float)
    residual = Dm - 4.0*np.pi*e*R**2*Dr
    valid = _interior_mask(np.asarray(ns.x))
    # Avoid interpreting the coordinate centre and imposed outer boundary.
    compact = np.asarray(ns.compact_function(M, R, ns.energy_FRW(t)), dtype=float)
    return {
        "misner_sharp_residual_l2": float(np.linalg.norm(residual[valid])),
        "misner_sharp_residual_relative_l2": float(
            np.linalg.norm(residual[valid]) /
            max(np.linalg.norm(Dm[valid]),
                np.linalg.norm((4.0*np.pi*e*R**2*Dr)[valid]), 1e-300)
        ),
        "misner_sharp_residual_linf": float(np.max(np.abs(residual[valid]))),
        "compaction_l2": float(np.linalg.norm(compact[valid])),
        "finite": bool(np.all(np.isfinite(residual)) and
                       np.all(np.isfinite(compact))),
    }


def _one_step(ns, state, dt, A, G):
    e, R, U, _, M, _ = state
    ep, up, rp = ns.compute_derivatives(e, U, R)
    ep, rp, up = [np.asarray(v, dtype=float).copy() for v in (ep, rp, up)]
    ep[0] = ep[-1] = 0.0
    U1, R1, M1, e1 = ns.system_RK(
        U.copy(), R.copy(), M.copy(), A.copy(), G.copy(), e.copy(),
        ep, rp, up, dt, float(ns.t_initial)+dt
    )
    U1, R1, M1, e1 = [np.asarray(v, dtype=float).copy()
                      for v in (U1, R1, M1, e1)]
    U1[-1] = R1[-1] = M1[-1] = 0.0
    A1, G1 = ns.system_static(e1, M1, R1, U1,
                              ns.energy_FRW(float(ns.t_initial)+dt))
    return (e1, R1, U1, np.asarray(A1, dtype=float),
            M1, np.asarray(G1, dtype=float))


def test_geometric_tangent_first_step_constraint_audit():
    rows = []
    for n, dt in INTERVALS.items():
        ns = load_solver_definitions(n_cheb=n, dt0=1.0e-4)
        state = _state(ns)
        e, R, U, A0, M, G0 = state
        Aalg, Galg = ns.system_static(
            e, M, R, U, ns.energy_FRW(float(ns.t_initial))
        )
        Aalg = np.asarray(Aalg, dtype=float)
        Galg = np.asarray(Galg, dtype=float)
        mask = _interior_mask(np.asarray(ns.x))

        rhs_original = _rhs(ns, state, A0, G0)
        rhs_projected = _rhs(ns, state, Aalg, Galg)
        rhs_names = ("Ut", "Rt", "Mt", "et")
        rhs_delta = {
            name: _norm_delta(a, b, mask)
            for name, a, b in zip(rhs_names, rhs_original, rhs_projected)
        }

        initial_diag = _diagnostics(ns, state, float(ns.t_initial))
        original_end = _one_step(ns, state, dt, A0, G0)
        projected_state = (e.copy(), R.copy(), U.copy(), Aalg.copy(),
                           M.copy(), Galg.copy())
        projected_end = _one_step(ns, projected_state, dt, Aalg, Galg)
        endpoint_names = ("rho", "R", "U", "A", "M", "G")
        endpoint_delta = {
            name: _norm_delta(a, b, mask)
            for name, a, b in zip(endpoint_names, original_end, projected_end)
        }
        original_diag = _diagnostics(
            ns, original_end, float(ns.t_initial)+dt
        )
        projected_diag = _diagnostics(
            ns, projected_end, float(ns.t_initial)+dt
        )

        # Compare Qdot at the endpoint using each endpoint's own static A,G.
        def qdot(endpoint):
            ee, rr, uu, aa, mm, gg = endpoint
            ep, up, rp = ns.compute_derivatives(ee, uu, rr)
            ep, up, rp = [np.asarray(v, dtype=float).copy()
                          for v in (ep, up, rp)]
            ep[0] = ep[-1] = 0.0
            ut, rt, mt, _ = ns.system_dynamic_RK(
                uu, rr, mm, aa, gg, ee, ep, rp, up
            )
            valid = slice(2, -2)
            q = 2.0*uu*np.asarray(ut)
            q[valid] += -2.0*np.asarray(mt)[valid]/rr[valid]
            q[valid] += 2.0*mm[valid]*np.asarray(rt)[valid]/rr[valid]**2
            q[:2] = q[-2:] = 0.0
            return q

        q_original, q_projected = qdot(original_end), qdot(projected_end)
        rows.append({
            "N_cheb": n,
            "dt": dt,
            "initial_A_relative_mismatch": float(
                np.linalg.norm(A0-Aalg) /
                max(np.linalg.norm(A0), np.linalg.norm(Aalg), 1e-300)
            ),
            "initial_G_relative_mismatch": float(
                np.linalg.norm(G0-Galg) /
                max(np.linalg.norm(G0), np.linalg.norm(Galg), 1e-300)
            ),
            "initial_rhs_original_vs_reprojected": rhs_delta,
            "initial_constraint": initial_diag,
            "one_step_endpoint_differences": endpoint_delta,
            "endpoint_constraint_original": original_diag,
            "endpoint_constraint_reprojected": projected_diag,
            "endpoint_qdot_difference": _norm_delta(q_original, q_projected, mask),
            "all_finite": bool(
                initial_diag["finite"] and original_diag["finite"] and
                projected_diag["finite"] and
                all(np.all(np.isfinite(v)) for v in
                    (*rhs_original, *rhs_projected, *original_end, *projected_end))
            ),
        })

    report = {
        "experiment": "initial lapse mismatch: first RHS and one-step propagation",
        "intervals": INTERVALS,
        "constraint": "D_x M - 4*pi*rho*R^2*D_x R (G=1 convention used by upstream)",
        "region": "physical-coordinate 5--95% interior",
        "upstream_solver_modified": False,
        "source_sha256": load_solver_definitions(n_cheb=1024).__source_sha256__,
        "results": rows,
    }
    print("GEOMETRIC_TANGENT_FIRST_STEP_CONSTRAINT_AUDIT="+
          json.dumps(report, sort_keys=True))
    assert all(row["all_finite"] for row in rows)


if __name__ == "__main__":
    test_geometric_tangent_first_step_constraint_audit()
