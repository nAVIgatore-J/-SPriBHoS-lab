"""Instrument RK4 stages and localize spatial derivative pathologies."""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _stats(a):
    a=np.asarray(a,dtype=float)
    finite=np.isfinite(a)
    return {"size":int(a.size),"finite":int(finite.sum()),"nan":int(np.isnan(a).sum()),
            "min":float(np.min(a[finite])) if finite.any() else None,
            "max":float(np.max(a[finite])) if finite.any() else None,
            "first_nonfinite":np.flatnonzero(~finite)[:8].tolist()}


def _locations(a,x,count=8):
    a=np.asarray(a,dtype=float); x=np.asarray(x,dtype=float)
    n=min(a.size,x.size); valid=np.isfinite(a[:n]) & np.isfinite(x[:n])
    ids=np.flatnonzero(valid)
    if not ids.size: return []
    order=ids[np.argsort(np.abs(a[ids]))[::-1][:count]]
    out=[]
    for i in order:
        lo=max(0,int(i)-1); hi=min(n,int(i)+2)
        out.append({"i":int(i),"r":float(x[i]),"value":float(a[i]),
          "neighbors":[{"i":j,"r":float(x[j]),"value":float(a[j]) if np.isfinite(a[j]) else None} for j in range(lo,hi)]})
    return out


def _run(n,max_steps=8):
    ns=load_solver_definitions(n_cheb=n,dt0=1.e-3)
    kb=ns.curvature_profile(ns.x,ns.rmww); kbd=ns.derivative_curvature_profile(ns.x,ns.rmww)
    amp=ns.A_versus_threshold(ns.x,ns.w,2./3.,ns.rmww)
    de,du,da,dm,dr=ns.initial_perturbation_magnitudes(amp*kb,amp*kbd,ns.rmww)
    e,r,u,a,m,g=ns.initial_conditions(ns.epsrr,de,dr,du,da,dm)
    _bind(ns,x=ns.x,D=ns.D,vector_ones=np.ones(n+1,dtype=float))
    original_static=ns.system_static; original_dynamic=ns.system_dynamic_RK
    events=[]; static_count=[0]; dynamic_count=[0]

    def static_probe(epc,Mpc,Rpc,Upc,e_FRWc):
        static_count[0]+=1
        frac=np.empty_like(Mpc,dtype=float); frac[:-1]=Mpc[:-1]/Rpc[:-1]; frac[-1]=0.
        rad=1.+Upc**2-2.*frac; rho=np.asarray(epc,dtype=float)
        events.append({"kind":"static","call":static_count[0],"rho":_stats(rho),
          "A_ratio":_stats(np.divide(e_FRWc,epc)),"radicand":_stats(rad),
          "rho_nonpositive":_locations(-np.minimum(rho,0.),ns.x,12),
          "radicand_negative":_locations(-np.minimum(rad,0.),ns.x,8),
          "R_nonpositive_indices":np.flatnonzero(np.asarray(Rpc)<=0)[:12].tolist()})
        return original_static(epc,Mpc,Rpc,Upc,e_FRWc)

    def dynamic_probe(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp):
        dynamic_count[0]+=1
        term=np.divide(devep*Gp**2,ep*devRp)
        result=original_dynamic(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp)
        events.append({"kind":"dynamic","call":dynamic_count[0],"rho":_stats(ep),
          "dev_rho":_stats(devep),"dev_R":_stats(devRp),
          "dev_rho_hotspots":_locations(devep,ns.x,10),
          "pressure_term_hotspots":_locations(term,ns.x,10),
          "dev_R_abs_min_positive":float(np.min(np.abs(devRp[np.nonzero(devRp)]))) if np.any(devRp) else 0.,
          "pressure_gradient_term":_stats(term),
          "outputs":{k:_stats(v) for k,v in zip(("Ut","Rt","Mt","et"),result)}})
        return result

    _bind(ns,system_static=static_probe,system_dynamic_RK=dynamic_probe)
    t=float(ns.t_initial); state={"R":r,"M":m,"e":e,"U":u,"A":a,"G":g}; steps=[]
    for step in range(1,max_steps+1):
        dt=ns.dt0*np.sqrt(t); tn=t+dt; before=len(events)
        values=ns.computation(dt,tn,state["R"],state["M"],state["e"],state["U"],state["A"],state["G"])
        uu,rr,mm,ee,aa,gg,_=values
        state={"U":uu,"R":rr,"M":mm,"e":ee,"A":aa,"G":gg}
        steps.append({"step":step,"time":tn,"events":events[before:],
                      "final_fields":{k:_stats(v) for k,v in state.items()}})
        t=tn
        if any(not np.all(np.isfinite(v)) for v in state.values()): break
    return {"N":n,"radial_order":"x[0]=outer radius; x[-1]=center","steps":steps}


def test_instrument_rk4_internal_stages():
    result={"1024":_run(1024,8),"2048":_run(2048,8)}
    print("RK4_STAGE_LOCALIZATION="+json.dumps(result,sort_keys=True))
