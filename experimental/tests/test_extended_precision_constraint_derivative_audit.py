"""Evolved-time constraint derivative audit with extended-precision assembly.

The evolution remains float64. Only the diagnostic constraint assembly and
baseline-subtracted temporal difference are evaluated in np.longdouble to
test whether cancellation in C(t+h)-C(t) dominated the earlier audit.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions

N_VALUES=(1024,2048)
EPS_VALUES=(0.025,0.05,0.1)
DT0=6.25e-5
TIMES=(1.0,1.005,1.02)
H_VALUES=(1.0e-3,5.0e-4,2.5e-4,1.25e-4)


def _initial(ns,eps):
    kb=ns.curvature_profile(ns.x,ns.rmww)
    kbd=ns.derivative_curvature_profile(ns.x,ns.rmww)
    amp=ns.A_versus_threshold(ns.x,ns.w,2.0/3.0,ns.rmww)
    de,du,da,dm,dr=ns.initial_perturbation_magnitudes(amp*kb,amp*kbd,ns.rmww)
    vals=ns.initial_conditions(eps,de,dr,du,da,dm)
    return {k:np.asarray(v,dtype=float) for k,v in
            zip(("e","R","U","A","M","G"),vals)}


def _step(ns,s,t,h):
    vals=ns.computation(h,t+h,s["R"],s["M"],s["e"],s["U"],s["A"],s["G"])
    U,R,M,e,A,G,_=vals
    return {k:np.asarray(v,dtype=float) for k,v in
            zip(("U","R","M","e","A","G"),(U,R,M,e,A,G))}


def _residual_ld(ns,s):
    ld=np.longdouble
    D=np.asarray(ns.D,dtype=ld)
    R=np.asarray(s["R"],dtype=ld)
    M=np.asarray(s["M"],dtype=ld)
    e=np.asarray(s["e"],dtype=ld)
    return D@M-ld(4)*np.arccos(ld(-1))*e*R**2*(D@R)


def _analytic(ns,s):
    e,R,U,A,M,G=(s[k] for k in ("e","R","U","A","M","G"))
    ep,Up,Rp=ns.compute_derivatives(e,U,R)
    ep,Up,Rp=[np.asarray(v,dtype=float).copy() for v in (ep,Up,Rp)]
    ep[0]=ep[-1]=0.0
    Ut,Rt,Mt,et=ns.system_dynamic_RK(U,R,M,A,G,e,ep,Rp,Up)
    ld=np.longdouble
    D=np.asarray(ns.D,dtype=ld)
    e,R,M=(np.asarray(v,dtype=ld) for v in (e,R,M))
    et,Rt,Mt=(np.asarray(v,dtype=ld) for v in (et,Rt,Mt))
    pi=np.arccos(ld(-1))
    return D@Mt-ld(4)*pi*(et*R**2*(D@R)+ld(2)*e*R*Rt*(D@R)+e*R**2*(D@Rt))


def _snapshots(n,eps):
    ns=load_solver_definitions(n_cheb=n,dt0=DT0)
    s=_initial(ns,eps)
    t=float(ns.t_initial)
    out={TIMES[0]:{k:v.copy() for k,v in s.items()}}
    for target in TIMES[1:]:
        while t<target-1e-14:
            h=min(DT0*np.sqrt(t),target-t)
            s=_step(ns,s,t,h)
            t+=h
        out[target]={k:v.copy() for k,v in s.items()}
    return ns,out


def _metrics(a,b,mask):
    a=np.asarray(a,dtype=np.longdouble)[mask]
    b=np.asarray(b,dtype=np.longdouble)[mask]
    na=np.sqrt(np.sum(a*a,dtype=np.longdouble))
    nb=np.sqrt(np.sum(b*b,dtype=np.longdouble))
    err=np.sqrt(np.sum((a-b)**2,dtype=np.longdouble))
    cos=np.sum(a*b,dtype=np.longdouble)/max(na*nb,np.longdouble("1e-300"))
    return {"relative_l2":float(err/max(na,nb,np.longdouble("1e-300"))),
            "cosine":float(cos),"analytic_l2":float(na),"fd_l2":float(nb)}


def _run(n):
    runs={eps:_snapshots(n,eps) for eps in (0.0,)+EPS_VALUES}
    ns=runs[0.0][0]
    mask=np.zeros(len(ns.x),dtype=bool);mask[2:-2]=True
    rows=[]
    for t in TIMES:
        base=runs[0.0][1][t]
        base_c=_residual_ld(ns,base)
        base_dot=_analytic(ns,base)
        for eps in EPS_VALUES:
            s=runs[eps][1][t]
            analytic=_analytic(ns,s)-base_dot
            now=_residual_ld(ns,s)-base_c
            for h in H_VALUES:
                adv=_step(ns,s,t,h)
                adv_base=_step(ns,base,t,h)
                nxt=_residual_ld(ns,adv)-_residual_ld(ns,adv_base)
                fd=(nxt-now)/np.longdouble(h)
                rows.append({"time":t,"epsilon":eps,"h":h,
                             **_metrics(analytic,fd,mask)})
    return {"N":n,"rows":rows,"evolution_precision":"float64",
            "constraint_diagnostic_precision":"numpy.longdouble"}


def test_extended_precision_constraint_temporal_derivative():
    results=[_run(n) for n in N_VALUES]
    print("EXTENDED_PRECISION_CONSTRAINT_DOT_AUDIT="+json.dumps({
        "results":results,"times":TIMES,"epsilons":EPS_VALUES,"h_values":H_VALUES,
        "upstream_solver_modified":False,
        "interpretation_note":"longdouble applies only to diagnostic assembly, not evolution",
    },sort_keys=True))
    assert len(results)==len(N_VALUES)
    for result in results:
        assert len(result["rows"])==len(TIMES)*len(EPS_VALUES)*len(H_VALUES)
        for row in result["rows"]:
            assert np.isfinite(row["relative_l2"]) and np.isfinite(row["cosine"])
