"""Diagnose first invalid state at N=1024 and N=2048 without checkpoint validation."""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _initial(n):
    ns = load_solver_definitions(n_cheb=n, dt0=1.0e-3)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D,
          vector_ones=np.ones(n+1, dtype=np.float64))
    return ns, {"e":e.copy(), "R":r.copy(), "U":u.copy(),
                "A":a.copy(), "M":m.copy(), "G":g.copy()}


def _stats(v):
    v=np.asarray(v)
    finite=np.isfinite(v)
    return {"finite":int(finite.sum()),"size":int(v.size),
            "nan":int(np.isnan(v).sum()),"min_finite":float(np.min(v[finite])) if finite.any() else None,
            "max_finite":float(np.max(v[finite])) if finite.any() else None,
            "first_bad":np.flatnonzero(~finite)[:8].tolist()}


def test_diagnose_first_invalid_resolution():
    out={}
    for n in (1024,2048):
        ns,s=_initial(n)
        x=np.asarray(ns.x)
        initial_rad=1+s["U"]**2-2*np.divide(s["M"],s["R"],out=np.zeros_like(s["M"]),where=s["R"]!=0)
        row={"grid":_stats(x),"initial":{k:_stats(v) for k,v in s.items()},
             "initial_G_radicand":_stats(initial_rad),
             "steps":[]}
        t=float(ns.t_initial)
        for step in range(1,9):
            dt=ns.dt0*np.sqrt(t)
            t_next=t+dt
            u,r,m,e,a,g,efrw=ns.computation(dt,t_next,s["R"],s["M"],s["e"],s["U"],s["A"],s["G"])
            s={"U":u.copy(),"R":r.copy(),"M":m.copy(),"e":e.copy(),"A":a.copy(),"G":g.copy()}
            row["steps"].append({"step":step,"time":t_next,
              "fields":{k:_stats(v) for k,v in s.items()},
              "density_nonpositive":int(np.sum(np.asarray(e)<=0)),
              "geometry_radicand":_stats(1+u**2-2*np.divide(m,r,out=np.zeros_like(m),where=r!=0))})
            t=t_next
            if any(not np.all(np.isfinite(v)) for v in s.values()):
                break
        out[str(n)]=row
    print("FIRST_INVALID_DIAGNOSTICS="+json.dumps(out,sort_keys=True))
