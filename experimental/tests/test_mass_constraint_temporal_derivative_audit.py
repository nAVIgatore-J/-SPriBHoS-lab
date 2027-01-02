"""Independent temporal derivative audit for the Misner-Sharp constraint.

Compare d/dt[D M - 4*pi*e*R^2*D R] assembled from the evolution RHS
against forward finite differences of the constraint after an independent RK4
step. Snapshots are landed exactly on requested times. Diagnostic only.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions

N_VALUES = (1024, 2048)
EPS_VALUES = (0.025, 0.05, 0.1)
DT0 = 6.25e-5
SAMPLE_TIMES = (1.0, 1.005, 1.010, 1.020)
FD_STEPS = (1.0e-4, 5.0e-5, 2.5e-5)


def _initial(ns, eps):
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, R, U, A, M, G = ns.initial_conditions(eps, de, dr, du, da, dm)
    return {k:np.asarray(v,dtype=float) for k,v in
            zip(("e","R","U","A","M","G"),(e,R,U,A,M,G))}


def _residual(ns, s):
    D=np.asarray(ns.D,dtype=float)
    R,M,e=s["R"],s["M"],s["e"]
    return D@M-4.0*np.pi*e*R**2*(D@R)


def _rhs_constraint_derivative(ns,s):
    D=np.asarray(ns.D,dtype=float)
    e,R,U,A,M,G=(s[k] for k in ("e","R","U","A","M","G"))
    ep,Up,Rp=ns.compute_derivatives(e,U,R)
    ep,Up,Rp=[np.asarray(v,dtype=float).copy() for v in (ep,Up,Rp)]
    ep[0]=ep[-1]=0.0
    Ut,Rt,Mt,et=ns.system_dynamic_RK(U,R,M,A,G,e,ep,Rp,Up)
    Rt=np.asarray(Rt,dtype=float); Mt=np.asarray(Mt,dtype=float)
    et=np.asarray(et,dtype=float)
    R_x=D@R
    Rt_x=D@Rt
    # C = D M - 4*pi*e*R^2*D R
    # C_t = D Mt - 4*pi*(et*R^2*R_x + 2*e*R*Rt*R_x + e*R^2*D Rt)
    return D@Mt-4.0*np.pi*(et*R**2*R_x+2.0*e*R*Rt*R_x+e*R**2*Rt_x)


def _step(ns,s,t,dt):
    vals=ns.computation(dt,t+dt,s["R"],s["M"],s["e"],s["U"],s["A"],s["G"])
    U,R,M,e,A,G,_=vals
    return {k:np.asarray(v,dtype=float) for k,v in
            zip(("U","R","M","e","A","G"),(U,R,M,e,A,G))}


def _snapshots(n,eps):
    ns=load_solver_definitions(n_cheb=n,dt0=DT0)
    state=_initial(ns,eps)
    t=float(ns.t_initial)
    snapshots={1.0:{k:v.copy() for k,v in state.items()}}
    for target in SAMPLE_TIMES[1:]:
        while t < target-1.e-14:
            dt=min(DT0*np.sqrt(t),target-t)
            state=_step(ns,state,t,dt)
            t+=dt
        snapshots[target]={k:v.copy() for k,v in state.items()}
    return ns,np.asarray(ns.x,dtype=float),snapshots


def _metrics(a,b,mask):
    aa=np.asarray(a)[mask]; bb=np.asarray(b)[mask]
    na=float(np.linalg.norm(aa)); nb=float(np.linalg.norm(bb))
    return {
        "relative_l2":float(np.linalg.norm(aa-bb)/max(na,nb,1.e-300)),
        "cosine":float(np.dot(aa,bb)/max(na*nb,1.e-300)),
        "analytic_l2":na,"finite_difference_l2":nb,
    }


def _diagnose(n):
    runs={eps:_snapshots(n,eps) for eps in (0.0,)+EPS_VALUES}
    ns,x,_=runs[0.0]
    mask=np.zeros(len(x),dtype=bool); mask[2:-2]=True
    rows=[]
    for time in SAMPLE_TIMES:
        base_state=runs[0.0][2][time]
        base_cdot=_rhs_constraint_derivative(ns,base_state)
        base_c=_residual(ns,base_state)
        by_eps={}
        for eps in EPS_VALUES:
            state=runs[eps][2][time]
            analytic=_rhs_constraint_derivative(ns,state)-base_cdot
            fd_results={}
            for h in FD_STEPS:
                advanced=_step(ns,state,time,h)
                fd_base_state=_step(ns,base_state,time,h)
                # Subtract the epsilon=0 baseline before dividing by h.
                # This avoids subtracting two separately amplified FD quotients.
                delta_c_now=_residual(ns,state)-base_c
                delta_c_next=_residual(ns,advanced)-_residual(ns,fd_base_state)
                fd_delta=(delta_c_next-delta_c_now)/h
                fd_results[str(h)]=_metrics(analytic,fd_delta,mask)
            by_eps[str(eps)]={
                "analytic_delta_cdot_l2":float(np.linalg.norm(analytic[mask])),
                "fd_comparisons":fd_results,
            }
        rows.append({"time":time,"by_epsilon":by_eps})
    return {"N":n,"samples":rows}


def test_mass_constraint_temporal_derivative_identity():
    results=[_diagnose(n) for n in N_VALUES]
    print("MASS_CONSTRAINT_TEMPORAL_DERIVATIVE_AUDIT="+json.dumps({
        "results":results,"sample_times":SAMPLE_TIMES,
        "epsilon_values":EPS_VALUES,"finite_difference_steps":FD_STEPS,
        "constraint":"D_x M - 4*pi*e*R^2*D_x R",
        "analytic_derivative":"D_x Mt - 4*pi*(et*R^2*D_xR + 2*e*R*Rt*D_xR + e*R^2*D_xRt)",
        "baseline_subtraction":"epsilon minus zero at same exact sample time",
        "norm":"unweighted collocation-sample L2 on indices 2:-2",
        "upstream_solver_modified":False,"diagnostic_feedback":False,
    },sort_keys=True))
    assert len(results)==len(N_VALUES)
    for result in results:
        assert len(result["samples"])==len(SAMPLE_TIMES)
        for sample in result["samples"]:
            for eps in sample["by_epsilon"].values():
                for metrics in eps["fd_comparisons"].values():
                    assert np.isfinite(metrics["relative_l2"])
                    assert np.isfinite(metrics["cosine"])
