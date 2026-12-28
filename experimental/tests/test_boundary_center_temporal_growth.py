"""Stage-by-stage temporal ordering of outer and center deformations.

The upstream solver is instrumented but never changed. Each RK4 RHS call is
sampled before the original RHS executes. Outer derivatives use independent
one-sided polynomial fits; center limits use regular radial parity fits.
"""
import json
import numpy as np
from numpy.polynomial import polynomial as P
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind

N = 4096
TARGET_TIME = 1.0020004996252499
RUNS = ((1.0e-3, 2, "baseline"), (5.0e-4, 4, "half_timestep"))
STENCILS = ((13, 8), (17, 10), (21, 12))


def _f(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _derivative(x, y, degree, at):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mid = 0.5*(x.min()+x.max())
    scale = 0.5*(x.max()-x.min())
    z, za = (x-mid)/scale, (np.asarray(at, float)-mid)/scale
    c = P.polyfit(z, y, degree)
    return P.polyval(za, P.polyder(c))/scale


def _outer(x, U, R, e, G):
    out = []
    for window, degree in STENCILS:
        xx = x[:window]
        du = _derivative(xx, U[:window], degree, xx)
        dr = _derivative(xx, R[:window], degree, xx)
        de = _derivative(xx, e[:window], degree, xx)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            V = du/dr
            B = 2.0*U[:window]/R[:window]+V
            bp = _derivative(xx, B, degree, np.array([x[0]]))[0]
            grad = 0.25*de*G[:window]**2/(e[:window]*dr)
        out.append({
            "window": window, "V": _f(V[0]), "Bprime": _f(bp),
            "density_gradient_term": _f(grad[0]),
            "V_node1": _f(V[1]), "V_node2": _f(V[2]),
            "V_node4": _f(V[4]), "V_node8": _f(V[8]),
        })
    return out


def _center(x, U, R, e):
    out = []
    for window, degree in STENCILS:
        sl = slice(len(x)-window, len(x))
        rr = np.asarray(x[sl], float)
        uu, rad, ee = np.asarray(U[sl]), np.asarray(R[sl]), np.asarray(e[sl])
        keep = rr > 0
        r = rr[keep]
        zscale = float(np.max(r*r))
        z = r*r/zscale
        order = degree//2
        # Enforce regularity: U=r f(r^2), R=r g(r^2), e=h(r^2).
        cf = P.polyfit(z, uu[keep]/r, order)
        cg = P.polyfit(z, rad[keep]/r, order)
        ch = P.polyfit(z, ee[keep], order)

        def radial_derivative(c, zz):
            return P.polyval(zz, c)+2.0*zz*P.polyval(zz, P.polyder(c))

        V = radial_derivative(cf, z)/radial_derivative(cg, z)
        B = 2.0*P.polyval(z, cf)/P.polyval(z, cg)+V
        cb = P.polyfit(z, B, order)
        rnear = float(np.min(r))
        znear = rnear*rnear/zscale
        bprime = 2.0*rnear*P.polyval(znear, P.polyder(cb))/zscale
        eprime = 2.0*rnear*P.polyval(znear, P.polyder(ch))/zscale
        out.append({
            "window": window,
            "V_center": _f(P.polyval(0.0, cf)/P.polyval(0.0, cg)),
            "B_center": _f(P.polyval(0.0, cb)),
            "Bprime_first_positive": _f(bprime),
            "eprime_first_positive": _f(eprime),
            "V_first_positive": _f(V[-1]),
            "min_abs_Rprime_fit": _f(np.min(np.abs(radial_derivative(cg, z)))),
        })
    return out


def _sample(x, U, R, e, G):
    return {"outer": _outer(x, U, R, e, G),
            "center": _center(x, U, R, e)}


def _run(dt0, nsteps):
    ns = load_solver_definitions(n_cheb=N, dt0=dt0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, float)
    _bind(ns, x=x, D=np.asarray(ns.D, float),
          vector_ones=np.ones(N+1, dtype=float))
    initial = _sample(x, u, r, e, g)
    original = ns.system_dynamic_RK
    calls, stages = 0, []

    def probe(U, R, M, A, G, density, density_gradient, radius_gradient,
              velocity_gradient):
        nonlocal calls
        calls += 1
        step = (calls-1)//4 + 1
        stage = (calls-1)%4 + 1
        record = _sample(x, U, R, density, G)
        stages.append({"step": step, "stage": "k"+str(stage),
                       "outer": record["outer"], "center": record["center"]})
        return original(U, R, M, A, G, density, density_gradient,
                        radius_gradient, velocity_gradient)

    _bind(ns, system_dynamic_RK=probe)
    state = {"R": np.asarray(r), "M": np.asarray(m), "e": np.asarray(e),
             "U": np.asarray(u), "A": np.asarray(a), "G": np.asarray(g)}
    t, steps = float(ns.t_initial), []
    for step in range(nsteps):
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
    return {"dt0": dt0, "initial": initial, "steps": steps, "stages": stages}


def test_boundary_center_temporal_growth():
    results = {label: _run(dt0, nsteps) for dt0, nsteps, label in RUNS}
    payload = {
        "N": N, "target_time": TARGET_TIME, "runs": results,
        "outer_method": "one-sided polynomial fits, windows 13/17/21",
        "center_method": "parity-aware fits U/r=f(r^2), R/r=g(r^2), e=h(r^2)",
        "sampling": "every RK4 RHS stage k1-k4",
        "upstream_solver_modified": False, "diagnostic_feedback": False,
    }
    print("BOUNDARY_CENTER_TEMPORAL_GROWTH="+json.dumps(payload, sort_keys=True))
    for run in results.values():
        assert run["steps"] and all(s["finite"] for s in run["steps"])
        assert len(run["stages"]) == 4*len(run["steps"])
