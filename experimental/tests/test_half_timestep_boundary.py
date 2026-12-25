"""Test whether halving dt delays the N=2048 boundary-localized RK4 instability.

This is diagnostic only: upstream equations and boundary conditions are untouched.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _stats(a):
    a=np.asarray(a,dtype=float); finite=np.isfinite(a)
    return {"size":int(a.size),"finite":int(finite.sum()),"nan":int(np.isnan(a).sum()),
            "min":float(np.min(a[finite])) if finite.any() else None,
            "max":float(np.max(a[finite])) if finite.any() else None}


def _hot(a,x,count=5):
    a=np.asarray(a,dtype=float); x=np.asarray(x,dtype=float)
    ids=np.flatnonzero(np.isfinite(a))
    if not ids.size: return []
    ids=ids[np.argsort(np.abs(a[ids]))[::-1][:count]]
    return [{"i":int(i),"r":float(x[i]),"value":float(a[i])} for i in ids]


def _run(dt0,max_steps=16):
    n=2048
    ns=load_solver_definitions(n_cheb=n,dt0=dt0)
    kb=ns.curvature_profile(ns.x,ns.rmww)
    kbd=ns.derivative_curvature_profile(ns.x,ns.rmww)
    amp=ns.A_versus_threshold(ns.x,ns.w,2./3.,ns.rmww)
    de,du,da,dm,dr=ns.initial_perturbation_magnitudes(amp*kb,amp*kbd,ns.rmww)
    e,r,u,a,m,g=ns.initial_conditions(ns.epsrr,de,dr,du,da,dm)
    _bind(ns,x=ns.x,D=ns.D,vector_ones=np.ones(n+1,dtype=float))
    original_dynamic=ns.system_dynamic_RK
    events=[]; calls=[0]

    def dynamic_probe(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp):
        calls[0]+=1
        with np.errstate(divide="ignore",invalid="ignore"):
            term=np.divide(devep*Gp**2,ep*devRp)
        out=original_dynamic(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp)
        events.append({"rk_call":calls[0],"rho":_stats(ep),
          "dev_rho":_stats(devep),"dev_R":_stats(devRp),"dev_R_hotspots":_hot(devRp,ns.x),
          "center_profile":{"indices":[2048,2047,2046,2045,2044],"r":ns.x[-5:].tolist(),
            "rho":np.asarray(ep[-5:],dtype=float).tolist(),
            "dev_rho":np.asarray(devep[-5:],dtype=float).tolist(),
            "R":np.asarray(Rp[-5:],dtype=float).tolist(),
            "dev_R":np.asarray(devRp[-5:],dtype=float).tolist(),
            "U":np.asarray(Up[-5:],dtype=float).tolist(),
            "dev_U":np.asarray(devUp[-5:],dtype=float).tolist(),
            "G":np.asarray(Gp[-5:],dtype=float).tolist()},
          "pressure_term":_stats(term),
          "dev_rho_hotspots":_hot(devep,ns.x),
          "pressure_hotspots":_hot(term,ns.x),
          "dev_R_abs_min":float(np.min(np.abs(devRp[np.isfinite(devRp)]))) if np.any(np.isfinite(devRp)) else None,
          "stage_outputs":{k:_stats(v) for k,v in zip(("Ut","Rt","Mt","et"),out)}})
        return out

    _bind(ns,system_dynamic_RK=dynamic_probe)
    t=float(ns.t_initial); state={"R":r,"M":m,"e":e,"U":u,"A":a,"G":g}; steps=[]
    for step in range(1,max_steps+1):
        dt=ns.dt0*np.sqrt(t); tn=t+dt; first=len(events)
        values=ns.computation(dt,tn,state["R"],state["M"],state["e"],state["U"],state["A"],state["G"])
        uu,rr,mm,ee,aa,gg,_=values
        state={"U":uu,"R":rr,"M":mm,"e":ee,"A":aa,"G":gg}
        rho=np.asarray(ee,dtype=float)
        valid=np.flatnonzero(np.isfinite(rho))
        rho_min=float(rho[valid[np.argmin(rho[valid])]]) if valid.size else None
        rho_min_index=int(valid[np.argmin(rho[valid])]) if valid.size else None
        steps.append({"step":step,"time":tn,"dt":dt,
          "stages":events[first:],
          "final":{k:_stats(v) for k,v in state.items()},
          "rho_min":rho_min,"rho_min_index":rho_min_index,
          "all_state_finite":all(np.all(np.isfinite(v)) for v in state.values())})
        t=tn
        if any(not np.all(np.isfinite(v)) for v in state.values()): break
    return {"N":n,"dt0":dt0,"steps":steps}


def test_n2048_half_timestep_comparison():
    result={"baseline_dt0_1e-3":_run(1.e-3,8),
            "half_dt0_5e-4":_run(5.e-4,16)}
    print("HALF_TIMESTEP_COMPARISON="+json.dumps(result,sort_keys=True))
