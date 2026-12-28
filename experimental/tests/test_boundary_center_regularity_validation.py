"""Independent boundary/center regularity validation at matched physical time."""
import json
import numpy as np
from numpy.polynomial import polynomial as P
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N = 4096
TARGET_TIME = 1.0020004996252499
RUNS = ((1.0e-3, 2, "baseline"), (5.0e-4, 4, "half_timestep"))
STENCILS = ((9, 6), (13, 8), (17, 10), (21, 12))


def _finite(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _fit_derivative(x, y, degree, x_eval):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mid = 0.5*(x.min()+x.max())
    scale = 0.5*(x.max()-x.min())
    z, ze = (x-mid)/scale, (np.asarray(x_eval, dtype=float)-mid)/scale
    c = P.polyfit(z, y, degree)
    return P.polyval(ze, P.polyder(c))/scale


def _outer_reconstruction(x, U, R, e, G):
    rows = []
    for window, degree in STENCILS:
        xx = x[:window]
        du = _fit_derivative(xx, U[:window], degree, xx)
        dr = _fit_derivative(xx, R[:window], degree, xx)
        de = _fit_derivative(xx, e[:window], degree, xx)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            v = du/dr
            B = 2.0*U[:window]/R[:window]+v
            bp = _fit_derivative(xx, B, degree, np.array([x[0]]))[0]
            grad_term = 0.25*de*G[:window]**2/(e[:window]*dr)
        rows.append({
            "window": window, "degree": degree,
            "V_outer": _finite(v[0]), "Bprime_outer": _finite(bp),
            "density_gradient_term_outer": _finite(grad_term[0]),
            "V_nodes": {str(i): _finite(v[i]) for i in (0,1,2,4,8) if i < window},
        })
    return rows


def _center_parity_fit(x, U, R, e, window, degree):
    sl = slice(len(x)-window, len(x))
    r_all = np.asarray(x[sl], dtype=float)
    U_all, R_all, e_all = np.asarray(U[sl]), np.asarray(R[sl]), np.asarray(e[sl])
    positive = r_all > 0
    r = r_all[positive]
    scale = float(np.max(r*r))
    z = (r*r)/scale
    order = degree//2
    # Regular radial parity: U=r f(r^2), R=r g(r^2), e=h(r^2).
    cf = P.polyfit(z, U_all[positive]/r, order)
    cg = P.polyfit(z, R_all[positive]/r, order)
    ch = P.polyfit(z, e_all[positive], order)

    def radial_derivative(c, zz):
        return P.polyval(zz, c)+2.0*zz*P.polyval(zz, P.polyder(c))

    du = radial_derivative(cf, z)
    dr = radial_derivative(cg, z)
    v = du/dr
    B = 2.0*P.polyval(z, cf)/P.polyval(z, cg)+v
    cb = P.polyfit(z, B, order)
    b0 = P.polyval(0.0, cb)
    b2 = P.polyval(0.0, P.polyder(cb))/scale
    r_near = float(np.min(r))
    z_near = r_near*r_near/scale
    bprime_near = 2.0*r_near*P.polyval(z_near, P.polyder(cb))/scale
    eprime_near = 2.0*r_near*P.polyval(z_near, P.polyder(ch))/scale
    return {
        "window": window, "degree": degree,
        "V_center_limit": _finite(P.polyval(0.0, cf)/P.polyval(0.0, cg)),
        "B_center": _finite(b0), "B_r2_coefficient": _finite(b2),
        "Bprime_first_positive_node": _finite(bprime_near),
        "eprime_first_positive_node": _finite(eprime_near),
        "V_first_positive_node": _finite(v[-1]),
        "Rprime_min_fit": _finite(np.min(np.abs(dr))),
    }


def _run(dt0, number_steps):
    ns = load_solver_definitions(n_cheb=N, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    _bind(ns, x=x, D=np.asarray(ns.D, dtype=float),
          vector_ones=np.ones(N+1, dtype=float))
    original = ns.system_dynamic_RK
    calls, final_record = 0, None

    def probe(U, R, M, A, G, density, density_gradient, radius_gradient,
              velocity_gradient):
        nonlocal calls, final_record
        calls += 1
        if calls == 4*number_steps:
            U, R, G, density = [np.asarray(v, dtype=float)
                                for v in (U, R, G, density)]
            final_record = {
                "outer": _outer_reconstruction(x, U, R, density, G),
                "center": [_center_parity_fit(x, U, R, density, w, d)
                           for w, d in STENCILS],
            }
        return original(U, R, M, A, G, density, density_gradient,
                        radius_gradient, velocity_gradient)

    _bind(ns, system_dynamic_RK=probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t, steps = float(ns.t_initial), []
    for step in range(number_steps):
        dt = min(float(dt0*np.sqrt(t)), TARGET_TIME-t)
        tn = t+dt
        out = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                             state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = out
        state = {"U": np.asarray(uu), "R": np.asarray(rr), "M": np.asarray(mm),
                 "e": np.asarray(ee), "A": np.asarray(aa), "G": np.asarray(gg)}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step": step+1, "time": float(tn), "finite": bool(finite)})
        t = tn
        if not finite:
            break
    return {"dt0": dt0, "steps": steps, "diagnostics": final_record}


def test_boundary_center_regularity_validation():
    results = {label: _run(dt0, steps) for dt0, steps, label in RUNS}
    payload = {
        "N": N, "target_time": TARGET_TIME, "runs": results,
        "outer_method": "nested one-sided polynomial fits in r",
        "center_method": "parity-aware U/r=f(r^2), R/r=g(r^2), e=h(r^2)",
        "upstream_solver_modified": False, "diagnostic_feedback": False,
    }
    print("BOUNDARY_CENTER_REGULARITY_VALIDATION="+json.dumps(payload, sort_keys=True))
    for run in results.values():
        assert run["steps"] and all(s["finite"] for s in run["steps"])
        assert run["diagnostics"] is not None
        assert len(run["diagnostics"]["outer"]) == len(STENCILS)
        assert len(run["diagnostics"]["center"]) == len(STENCILS)
