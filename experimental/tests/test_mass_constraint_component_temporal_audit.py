"""Component-wise baseline-subtracted temporal audit of the Misner-Sharp constraint.

At t=1, compare the two large pieces of Delta C independently:
Delta(D_x M) and Delta(4 pi e R^2 D_x R). This isolates which side
produces the factor-six mismatch seen in the assembled Delta Cdot.
Evolution remains float64; diagnostics use longdouble.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions

N_VALUES=(1024,2048)
EPS_VALUES=(0.05,0.1)
DT0=6.25e-5
H_VALUES=(1.0e-3,5.0e-4,2.5e-4,1.25e-4)


def _initial(ns,eps):
    kb=ns.curvature_profile(ns.x,ns.rmww)
    kbd=ns.derivative_curvature_profile(ns.x,ns.rmww)
    amp=ns.A_versus_threshold(ns.x,ns.w,2.0/3.0,ns.rmww)
    de,du,da,dm,dr=ns.initial_perturbation_magnitudes(amp*kb,amp*kbd,ns.rmww)
    vals=ns.initial_conditions(eps,de,dr,du,da,dm)
    return {k:np.asarray(v,dtype=float) for k,v in
            zip(("e","R","U","A","M","G"),vals)}


def _rhs(ns,s):
    e,R,U,A,M,G=(s[k] for k in ("e","R","U","A","M","G"))
    ep,Up,Rp=ns.compute_derivatives(e,U,R)
    ep,Up,Rp=[np.asarray(v,dtype=float).copy() for v in (ep,Up,Rp)]
    ep[0]=ep[-1]=0.0
    Ut,Rt,Mt,et=ns.system_dynamic_RK(U,R,M,A,G,e,ep,Rp,Up)
    return {"e":np.asarray(et,dtype=float),"R":np.asarray(Rt,dtype=float),
            "M":np.asarray(Mt,dtype=float)}


def _step(ns,s,h):
    vals=ns.computation(h,float(ns.t_initial)+h,s["R"],s["M"],s["e"],
                        s["U"],s["A"],s["G"])
    U,R,M,e,A,G,_=vals
    return {k:np.asarray(v,dtype=float) for k,v in
            zip(("U","R","M","e","A","G"),(U,R,M,e,A,G))}


def _parts(ns,s):
    ld=np.longdouble
    D=np.asarray(ns.D,dtype=ld)
    e,R,M=(np.asarray(s[k],dtype=ld) for k in ("e","R","M"))
    return D@M, ld(4)*np.arccos(ld(-1))*e*R**2*(D@R)


def _dot_parts(ns,s):
    ld=np.longdouble
    D=np.asarray(ns.D,dtype=ld)
    e,R=(np.asarray(s[k],dtype=ld) for k in ("e","R"))
    rhs=_rhs(ns,s)
    et,Rt,Mt=(np.asarray(rhs[k],dtype=ld) for k in ("e","R","M"))
    ep,Up,Rp=ns.compute_derivatives(s["e"],s["U"],s["R"])
    ep,Up,Rp=[np.asarray(v,dtype=float).copy() for v in (ep,Up,Rp)]
    ep[0]=ep[-1]=0.0
    _,_,_,et_raw=ns.system_dynamic_RK(s["U"],s["R"],s["M"],s["A"],s["G"],s["e"],ep,Rp,Up)
    # Derivative of the product e R^2 D(R), assembled in extended precision.
    return D@Mt, ld(4)*np.arccos(ld(-1))*(
        et*R**2*(D@R)+ld(2)*e*R*Rt*(D@R)+e*R**2*(D@Rt))


def _metric(a,b,mask):
    a=np.asarray(a,dtype=np.longdouble)[mask]
    b=np.asarray(b,dtype=np.longdouble)[mask]
    na=np.sqrt(np.sum(a*a,dtype=np.longdouble))
    nb=np.sqrt(np.sum(b*b,dtype=np.longdouble))
    return {"analytic_l2":float(na),"fd_l2":float(nb),
            "relative_l2":float(np.sqrt(np.sum((a-b)**2,dtype=np.longdouble))/max(na,nb,np.longdouble("1e-300"))),
            "cosine":float(np.sum(a*b,dtype=np.longdouble)/max(na*nb,np.longdouble("1e-300")))}


def _run(n):
    ns=load_solver_definitions(n_cheb=n,dt0=DT0)
    states={eps:_initial(ns,eps) for eps in (0.0,)+EPS_VALUES}
    base=states[0.0]
    base_dot=_dot_parts(ns,base)
    base_parts=_parts(ns,base)
    mask=np.zeros(len(ns.x),dtype=bool); mask[2:-2]=True
    rows=[]
    for eps in EPS_VALUES:
        s=states[eps]
        dot=_dot_parts(ns,s)
        analytic_dm=dot[0]-base_dot[0]
        analytic_prod=dot[1]-base_dot[1]
        now_parts=_parts(ns,s)
        delta_dm=now_parts[0]-base_parts[0]
        delta_prod=now_parts[1]-base_parts[1]
        for h in H_VALUES:
            adv=_step(ns,s,h); adv0=_step(ns,base,h)
            p1=_parts(ns,adv); p0=_parts(ns,adv0)
            fd_dm=((p1[0]-p0[0])-delta_dm)/np.longdouble(h)
            fd_prod=((p1[1]-p0[1])-delta_prod)/np.longdouble(h)
            rows.append({"epsilon":eps,"h":h,
                         "D_M_component":_metric(analytic_dm,fd_dm,mask),
                         "product_component":_metric(analytic_prod,fd_prod,mask),
                         "analytic_net_l2":float(np.sqrt(np.sum((analytic_dm-analytic_prod)[mask]**2,dtype=np.longdouble))),
                         "fd_net_l2":float(np.sqrt(np.sum((fd_dm-fd_prod)[mask]**2,dtype=np.longdouble)))})
    return {"N":n,"rows":rows}


def test_mass_constraint_component_temporal_audit():
    results=[_run(n) for n in N_VALUES]
    print("MASS_CONSTRAINT_COMPONENT_TEMPORAL_AUDIT="+json.dumps({
        "results":results,"times":[1.0],"epsilons":EPS_VALUES,"h_values":H_VALUES,
        "norm":"unweighted collocation-sample L2 on indices 2:-2",
        "evolution_precision":"float64","diagnostic_precision":"numpy.longdouble",
        "upstream_solver_modified":False},sort_keys=True))
    assert len(results)==len(N_VALUES)
    for result in results:
        assert len(result["rows"])==len(EPS_VALUES)*len(H_VALUES)
        for row in result["rows"]:
            assert np.isfinite(row["D_M_component"]["relative_l2"])
            assert np.isfinite(row["product_component"]["relative_l2"])
