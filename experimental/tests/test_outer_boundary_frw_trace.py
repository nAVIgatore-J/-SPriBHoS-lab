"""Outer-boundary cancellation and FRW-consistency trace.

Records the separate large terms U^2 and 2M/R at index 0 and nearby
Chebyshev nodes at each RK static evaluation. Also compares with exact FRW
values at the same time. No upstream modifications.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _run(n, steps=4):
    ns=load_solver_definitions(n_cheb=n,dt0=1.e-3)
    kb=ns.curvature_profile(ns.x,ns.rmww)
    kbd=ns.derivative_curvature_profile(ns.x,ns.rmww)
    amp=ns.A_versus_threshold(ns.x,ns.w,2./3.,ns.rmww)
    de,du,da,dm,dr=ns.initial_perturbation_magnitudes(amp*kb,amp*kbd,ns.rmww)
    e,r,u,a,m,g=ns.initial_conditions(ns.epsrr,de,dr,du,da,dm)
    _bind(ns,x=ns.x,D=ns.D,vector_ones=np.ones(n+1,dtype=np.float64))
    original=ns.system_static
    records=[]
    def probe(epc,Mpc,Rpc,Upc,efrw):
        idxs=[0,1,2,3,4,8,16]
        row={"call":len(records)+1,"N":n,"nodes":[]}
        for j in idxs:
            if j>=len(Rpc)-1: continue
            ratio=2.*Mpc[j]/Rpc[j]
            rad=1.+Upc[j]**2-ratio
            # FRW reference for same areal radius and time
            rho_bg=float(efrw[j])
            H2=(8.*np.pi/3.)*rho_bg
            Ufrw2=H2*Rpc[j]**2
            twoM_R_frw=H2*Rpc[j]**2
            row["nodes"].append({
                "index":j,"r":float(ns.x[j]),
                "U":float(Upc[j]),"U2":float(Upc[j]**2),
                "M":float(Mpc[j]),"R":float(Rpc[j]),
                "twoM_over_R":float(ratio),"radicand":float(rad),
                "U2_minus_2M_R":float(Upc[j]**2-ratio),
                "frw_U2":float(Ufrw2),"frw_twoM_over_R":float(twoM_R_frw),
                "frw_rad_expected":1.0,
            })
        records.append(row)
        return original(epc,Mpc,Rpc,Upc,efrw)
    _bind(ns,system_static=probe)
    t=float(ns.t_initial)
    state={"R":r,"M":m,"e":e,"U":u,"A":a,"G":g}
    for step in range(1,steps+1):
        dt=ns.dt0*np.sqrt(t); tn=t+dt
        vals=ns.computation(dt,tn,state["R"],state["M"],state["e"],state["U"],state["A"],state["G"])
        uu,rr,mm,ee,aa,gg,_=vals
        state={"U":uu,"R":rr,"M":mm,"e":ee,"A":aa,"G":gg}
        if not all(np.all(np.isfinite(v)) for v in state.values()): break
        t=tn
    return {"N":n,"records":records}

def test_outer_boundary_frw_cancellation_trace():
    out=[_run(2048,7),_run(4096,4)]
    print("OUTER_BOUNDARY_FRW_TRACE="+json.dumps(out,sort_keys=True))
    assert len(out)==2
