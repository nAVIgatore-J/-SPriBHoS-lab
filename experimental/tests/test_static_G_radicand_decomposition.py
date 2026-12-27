"""Diagnose the algebraic origin and conditioning of G=sqrt(Q).

No upstream equations are modified. The wrapper observes calls to the original
system_static and records Q=1+U^2-2M/R, its two contributions, and the
linearized sensitivity of G. No filtered values are fed back to the solver.
"""
import json
import numpy as np
from scipy.fft import dct

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _modal_tail(v):
    v = np.asarray(v, dtype=float)
    if not np.all(np.isfinite(v)):
        return None
    c = dct(v, type=1)/(len(v)-1)
    c[0] *= .5
    c[-1] *= .5
    return float(np.linalg.norm(c[int(.9*len(c)):])/(np.linalg.norm(c)+1.e-300))


def _region_max(v, sl):
    a = np.asarray(v)[sl]
    a = a[np.isfinite(a)]
    return float(np.max(np.abs(a))) if a.size else None


def _observe(ns, U, R, M):
    q_u = np.asarray(U)**2
    m_over_r = np.zeros_like(np.asarray(M), dtype=float)
    valid = np.abs(R) > 1.e-300
    m_over_r[valid] = np.asarray(M)[valid]/np.asarray(R)[valid]
    q_m = -2.*m_over_r
    q = 1.+q_u+q_m
    finite = np.isfinite(q)
    positive = finite & (q > 0)
    out = {
        "q_min": float(np.min(q[finite])) if np.any(finite) else None,
        "q_nonpositive_count": int(np.count_nonzero(finite & (q <= 0))),
        "q_tail10": _modal_tail(q) if np.all(finite) else None,
        "u2_tail10": _modal_tail(q_u),
        "minus2m_over_r_tail10": _modal_tail(q_m),
        "q_outer10_max_abs": _region_max(q, slice(0, max(1,int(.1*len(q))))),
        "q_inner10_max_abs": _region_max(q, slice(int(.9*len(q)),len(q))),
    }
    if np.all(positive):
        g = np.sqrt(q)
        dU = ns.D @ np.asarray(U)
        dMR = ns.D @ m_over_r
        dG_actual = ns.D @ g
        # Differential identity: dG = [U dU - d(M/R)]/G.
        term_u = np.asarray(U)*dU/g
        term_m = -dMR/g
        predicted = term_u+term_m
        err = dG_actual-predicted
        outer=slice(0,max(1,int(.1*len(q))))
        inner=slice(int(.9*len(q)),len(q))
        middle=slice(int(.1*len(q)),max(int(.1*len(q))+1,int(.9*len(q))))
        out.update({
            "g_min": float(np.min(g)),
            "g_outer10_min": float(np.min(g[outer])),
            "g_inner10_min": float(np.min(g[inner])),
            "dG_actual_max_abs": float(np.max(np.abs(dG_actual))),
            "dG_linearized_max_abs": float(np.max(np.abs(predicted))),
            "dG_identity_error_max_abs": float(np.max(np.abs(err))),
            "dG_identity_error_middle_max_abs": _region_max(err,middle),
            "term_U_outer10_max_abs": _region_max(term_u,outer),
            "term_M_outer10_max_abs": _region_max(term_m,outer),
            "term_U_inner10_max_abs": _region_max(term_u,inner),
            "term_M_inner10_max_abs": _region_max(term_m,inner),
            "dG_outer10_max_abs": _region_max(dG_actual,outer),
            "dG_middle_max_abs": _region_max(dG_actual,middle),
            "dG_inner10_max_abs": _region_max(dG_actual,inner),
        })
    else:
        out["g_min"] = None
    return out


def _run(n, max_steps=3):
    ns=load_solver_definitions(n_cheb=n,dt0=1.e-3)
    kb=ns.curvature_profile(ns.x,ns.rmww)
    kbd=ns.derivative_curvature_profile(ns.x,ns.rmww)
    amp=ns.A_versus_threshold(ns.x,ns.w,2./3.,ns.rmww)
    de,du,da,dm,dr=ns.initial_perturbation_magnitudes(amp*kb,amp*kbd,ns.rmww)
    e,r,u,a,m,g=ns.initial_conditions(ns.epsrr,de,dr,du,da,dm)
    _bind(ns,x=ns.x,D=ns.D,vector_ones=np.ones(n+1,dtype=float))
    records=[]
    original_static=ns.system_static
    call_counter={"value":0}
    def static_probe(epc,Mpc,Rpc,Upc,e_FRWc):
        result=original_static(epc,Mpc,Rpc,Upc,e_FRWc)
        call_counter["value"]+=1
        rec=_observe(ns,Upc,Rpc,Mpc)
        rec["static_call"]=call_counter["value"]
        rec["stage_in_step"]=("k2","k3","k4","post_RK")[((call_counter["value"]-1)%4)]
        rec["step"]=(call_counter["value"]-1)//4+1
        records.append(rec)
        return result
    _bind(ns,system_static=static_probe)
    state={"R":r,"M":m,"e":e,"U":u,"A":a,"G":g}
    initial=_observe(ns,u,r,m)
    t=float(ns.t_initial)
    steps=[]
    for step in range(1,max_steps+1):
        dt=float(ns.dt0*np.sqrt(t)); tn=t+dt
        before=len(records)
        values=ns.computation(dt,tn,state["R"],state["M"],state["e"],state["U"],state["A"],state["G"])
        uu,rr,mm,ee,aa,gg,_=values
        state={"U":uu,"R":rr,"M":mm,"e":ee,"A":aa,"G":gg}
        finite=all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step":step,"time":tn,"all_fields_finite":bool(finite),
                      "static_calls":records[before:]})
        t=tn
        if not finite: break
    return {"N":n,"initial":initial,"steps":steps,
            "upstream_solver_modified":False,"diagnostic_feedback":False}


def test_static_G_radicand_decomposition():
    results={str(n):_run(n,3) for n in (1024,2048,4096)}
    print("STATIC_G_RADICAND_DECOMPOSITION="+json.dumps(results,sort_keys=True))
    assert set(results)=={"1024","2048","4096"}
    for n in (1024,2048,4096):
        assert results[str(n)]["initial"]["q_min"] is not None
        assert results[str(n)]["initial"]["q_min"] > 0
