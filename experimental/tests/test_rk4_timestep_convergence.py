"""Fixed-physical-time RK4 stage and timestep-convergence diagnostic.

The upstream solver is loaded unchanged. This test only wraps the existing
static/dynamic RHS functions and records stage diagnostics.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _local_edge_derivative(x, y, index=0, size=9, degree=6):
    xx = np.asarray(x[:size], dtype=float)
    yy = np.asarray(y[:size], dtype=float)
    origin = float(xx[0])
    scale = float(np.max(np.abs(xx - origin)))
    z = (xx - origin) / scale
    coeff = np.polynomial.polynomial.polyfit(z, yy, degree)
    z_eval = (float(x[index]) - origin) / scale
    derivative_coeff = np.polynomial.polynomial.polyder(coeff)
    return float(np.polynomial.polynomial.polyval(z_eval, derivative_coeff) / scale)


def _finite_summary(values):
    a = np.asarray(values, dtype=float)
    finite = np.isfinite(a)
    return {
        "finite": int(finite.sum()),
        "total": int(a.size),
        "min": float(np.min(a[finite])) if finite.any() else None,
        "max": float(np.max(a[finite])) if finite.any() else None,
    }


def _run(dt0, n=4096, target_time=1.003):
    ns = load_solver_definitions(n_cheb=n, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0 / 3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp * kb, amp * kbd, ns.rmww
    )
    e, R, U, A, M, G = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D,
          vector_ones=np.ones(n + 1, dtype=np.float64))

    original_dynamic = ns.system_dynamic_RK
    original_static = ns.system_static
    stage_records = []
    static_records = []

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        # The solver calls this in the exact RK4 order k1, k2, k3, k4.
        call = len(stage_records) + 1
        dM = ns.D @ Mp
        ids = (0, 1, 2, 4, 8)
        mass_residual = dM - 4.0 * np.pi * ep * Rp**2 * devRp
        record = {
            "stage_call": call,
            "stage": ("k1", "k2", "k3", "k4")[(call - 1) % 4],
            "time_level": int((call - 1) // 4 + 1),
            "dU_spectral_outer": float(devUp[0]),
            "dU_local9_outer": _local_edge_derivative(ns.x, Up),
            "dU_spectral_j1": float(devUp[1]),
            "dU_local9_j1": _local_edge_derivative(ns.x, Up, index=1),
            "rho_finite": int(np.isfinite(ep).sum()),
            "devR_finite": int(np.isfinite(devRp).sum()),
            "max_abs_mass_residual_sampled": float(
                np.nanmax(np.abs(mass_residual[list(ids)]))
            ),
            "outer_state": {
                "U": float(Up[0]), "R": float(Rp[0]),
                "M": float(Mp[0]), "rho": float(ep[0]),
                "dR": float(devRp[0]), "G": float(Gp[0]),
            },
        }
        stage_records.append(record)
        return original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    def static_probe(epc, Mpc, Rpc, Upc, e_FRWc):
        fraction = np.zeros_like(Mpc, dtype=float)
        fraction[:-1] = Mpc[:-1] / Rpc[:-1]
        radicand = 1.0 + Upc**2 - 2.0 * fraction
        static_records.append({
            "call": len(static_records) + 1,
            "radicand_min": float(np.nanmin(radicand)),
            "radicand_negative_count": int(np.count_nonzero(radicand < 0)),
            "rho_nonpositive_count": int(np.count_nonzero(epc <= 0)),
            "rho_finite": int(np.isfinite(epc).sum()),
        })
        return original_static(epc, Mpc, Rpc, Upc, e_FRWc)

    _bind(ns, system_dynamic_RK=dynamic_probe, system_static=static_probe)
    state = {"R": R, "M": M, "e": e, "U": U, "A": A, "G": G}
    t = float(ns.t_initial)
    steps = 0
    step_records = []

    while t < target_time - 1.0e-14 and steps < 100:
        dt = min(float(ns.dt0 * np.sqrt(t)), target_time - t)
        tn = t + dt
        stage_start = len(stage_records)
        static_start = len(static_records)
        values = ns.computation(
            dt, tn, state["R"], state["M"], state["e"],
            state["U"], state["A"], state["G"]
        )
        U1, R1, M1, e1, A1, G1, _ = values
        state = {"U": U1, "R": R1, "M": M1, "e": e1, "A": A1, "G": G1}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        step_records.append({
            "step": steps + 1, "t_start": t, "t_end": tn, "dt": dt,
            "all_fields_finite": bool(finite),
            "rk_stages": stage_records[stage_start:],
            "static_checks": static_records[static_start:],
            "field_finiteness": {
                k: int(np.isfinite(v).sum()) for k, v in state.items()
            },
        })
        t = tn
        steps += 1
        if not finite:
            break

    return {
        "N": n, "dt0": float(dt0), "target_time": target_time,
        "reached_time": t, "steps": steps,
        "terminated_nonfinite": not all(np.all(np.isfinite(v)) for v in state.values()),
        "stage_count": len(stage_records),
        "steps_detail": step_records,
        "final_fields": {k: _finite_summary(v) for k, v in state.items()},
    }


def test_rk4_stage_timestep_convergence():
    # Same initial data and same physical end time; only dt0 changes.
    results = [_run(dt0) for dt0 in (1.0e-3, 5.0e-4, 2.5e-4)]
    print("RK4_TIMESTEP_CONVERGENCE=" + json.dumps(results, sort_keys=True))
    assert [r["dt0"] for r in results] == [1.0e-3, 5.0e-4, 2.5e-4]
    assert all(r["stage_count"] >= 4 for r in results)
