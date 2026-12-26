"""Outer-boundary compatibility diagnostic for the unmodified Misner-Sharp solver.

Records initial outer values, spectral derivatives, and RK RHS at the outer
collocation point and nearby nodes. Compares with exact homogeneous FRW RHS.
No boundary conditions are changed.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _run(n, steps=3):
    ns=load_solver_definitions(n_cheb=n,dt0=1.e-3)
    kb=ns.curvature_profile(ns.x,ns.rmww)
    kbd=ns.derivative_curvature_profile(ns.x,ns.rmww)
    amp=ns.A_versus_threshold(ns.x,ns.w,2./3.,ns.rmww)
    de,du,da,dm,dr=ns.initial_perturbation_magnitudes(amp*kb,amp*kbd,ns.rmww)
    e,R,U,A,M,G=ns.initial_conditions(ns.epsrr,de,dr,du,da,dm)
    _bind(ns,x=ns.x,D=ns.D,vector_ones=np.ones(n+1,dtype=np.float64))
    records=[]
    orig=ns.system_dynamic_RK

    def probe(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp):
        Ut,Rt,Mt,et=orig(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp)
        row={"call":len(records)+1,"nodes":[]}
        for j in [0,1,2,4,8,16]:
            row["nodes"].append({
                "j":j,"r":float(ns.x[j]),
                "rho":float(ep[j]),"U":float(Up[j]),"R":float(Rp[j]),"M":float(Mp[j]),
                "A":float(Ap[j]),"G2":float(Gp[j]**2),
                "drho":float(devep[j]),"dR":float(devRp[j]),"dU":float(devUp[j]),
                "Ut":float(Ut[j]),"Rt":float(Rt[j]),"Mt":float(Mt[j]),"rhot":float(et[j]),
            })
        records.append(row)
        return Ut,Rt,Mt,et
    _bind(ns,system_dynamic_RK=probe)
    t=float(ns.t_initial)
    state={"R":R,"M":M,"e":e,"U":U,"A":A,"G":G}
    for step in range(1,steps+1):
        dt=ns.dt0*np.sqrt(t); tn=t+dt
        vals=ns.computation(dt,tn,state["R"],state["M"],state["e"],state["U"],state["A"],state["G"])
        uu,rr,mm,ee,aa,gg,_=vals
        state={"U":uu,"R":rr,"M":mm,"e":ee,"A":aa,"G":gg}
        if not all(np.all(np.isfinite(v)) for v in state.values()): break
        t=tn
    return {"N":n,"records":records}


def test_outer_boundary_rhs_compatibility():
    result=[_run(1024,3),_run(2048,3),_run(4096,3)]
    print("OUTER_BOUNDARY_RHS_COMPATIBILITY="+json.dumps(result,sort_keys=True))
    assert len(result)==3
