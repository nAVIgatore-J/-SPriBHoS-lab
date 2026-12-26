"""Outer-edge spectral/local derivative and Misner-Sharp constraint diagnostics."""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _local_edge_derivative(x, y, size, degree):
    xx=np.asarray(x[:size],float)
    yy=np.asarray(y[:size],float)
    x0=float(xx[0])
    scale=float(np.max(np.abs(xx-x0)))
    z=(xx-x0)/scale
    coeff=np.polynomial.polynomial.polyfit(z,yy,degree)
    return float(coeff[1]/scale)


def _run(n, steps=3):
    ns=load_solver_definitions(n_cheb=n,dt0=1.e-3)
    kb=ns.curvature_profile(ns.x,ns.rmww)
    kbd=ns.derivative_curvature_profile(ns.x,ns.rmww)
    amp=ns.A_versus_threshold(ns.x,ns.w,2./3.,ns.rmww)
    de,du,da,dm,dr=ns.initial_perturbation_magnitudes(amp*kb,amp*kbd,ns.rmww)
    e,R,U,A,M,G=ns.initial_conditions(ns.epsrr,de,dr,du,da,dm)
    _bind(ns,x=ns.x,D=ns.D,vector_ones=np.ones(n+1,dtype=np.float64))
    original=ns.system_dynamic_RK
    records=[]
    def probe(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp):
        Ut,Rt,Mt,et=original(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp)
        row={"call":len(records)+1,"outer":[]}
        for j in [0,1,2,4,8]:
            if j>=len(Up)-1: continue
            row["outer"].append({
                "j":j,"r":float(ns.x[j]),"U":float(Up[j]),
                "spectral_dU":float(devUp[j]),
                "local_dU_5_3":_local_edge_derivative(ns.x,Up,5,3),
                "local_dU_7_4":_local_edge_derivative(ns.x,Up,7,4),
                "local_dU_9_6":_local_edge_derivative(ns.x,Up,9,6),
                "R":float(Rp[j]),"M":float(Mp[j]),"rho":float(ep[j]),
                "G2_passed":float(Gp[j]**2),
                "G2_rebuilt":float(1.+Up[j]**2-2.*Mp[j]/Rp[j]),
                "G2_residual":float(Gp[j]**2-(1.+Up[j]**2-2.*Mp[j]/Rp[j])),
                "dR":float(devRp[j]),
                "mass_constraint_residual_coordinate":float((ns.D@Mp)[j]-4.*np.pi*ep[j]*Rp[j]**2*devRp[j]),
                "mass_constraint_residual_proper":float((ns.D@Mp)[j]/devRp[j]-4.*np.pi*Gp[j]*ep[j]*Rp[j]**2),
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


def test_outer_edge_derivative_and_constraints():
    result=[_run(n,3) for n in (1024,2048,4096)]
    print("OUTER_EDGE_DERIVATIVE_CONSTRAINTS="+json.dumps(result,sort_keys=True))
    assert len(result)==3
