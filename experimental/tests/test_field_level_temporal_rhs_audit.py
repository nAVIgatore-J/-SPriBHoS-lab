"""Field-level temporal RHS validation before recomposing the Misner-Sharp constraint.

Forward differences of e, R, M and their spatially differentiated/product
quantities are compared independently with the instantaneous RHS. Diagnostic
only: no upstream solver changes and no pass/fail claim about physical validity.
"""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions

N_VALUES = (1024, 2048)
EPSILON = 0.1
H_VALUES = (1.0e-3, 5.0e-4, 2.5e-4, 1.25e-4)


def _initial(ns):
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, R, U, A, M, G = ns.initial_conditions(EPSILON, de, dr, du, da, dm)
    return {k:np.asarray(v,dtype=float) for k,v in
            zip(("e","R","U","A","M","G"), (e,R,U,A,M,G))}


def _rhs(ns, s):
    e,R,U,A,M,G=(s[k] for k in ("e","R","U","A","M","G"))
    ep,Up,Rp=ns.compute_derivatives(e,U,R)
    ep,Up,Rp=[np.asarray(v,dtype=float).copy() for v in (ep,Up,Rp)]
    ep[0]=ep[-1]=0.0
    Ut,Rt,Mt,et=ns.system_dynamic_RK(U,R,M,A,G,e,ep,Rp,Up)
    return {k:np.asarray(v,dtype=float) for k,v in
            zip(("U","R","M","e"),(Ut,Rt,Mt,et))}


def _step(ns,s,h):
    vals=ns.computation(h,float(ns.t_initial)+h,s["R"],s["M"],s["e"],
                        s["U"],s["A"],s["G"])
    U,R,M,e,A,G,_=vals
    return {k:np.asarray(v,dtype=float) for k,v in
            zip(("U","R","M","e","A","G"),(U,R,M,e,A,G))}


def _rel(a,b,mask):
    aa=np.asarray(a)[mask]; bb=np.asarray(b)[mask]
    return float(np.linalg.norm(aa-bb)/max(np.linalg.norm(aa),np.linalg.norm(bb),1e-300))


def _cos(a,b,mask):
    aa=np.asarray(a)[mask]; bb=np.asarray(b)[mask]
    return float(np.dot(aa,bb)/max(np.linalg.norm(aa)*np.linalg.norm(bb),1e-300))


def _run(n):
    ns=load_solver_definitions(n_cheb=n,dt0=min(H_VALUES))
    s=_initial(ns)
    rhs=_rhs(ns,s)
    D=np.asarray(ns.D,dtype=float)
    mask=np.zeros(len(ns.x),dtype=bool); mask[2:-2]=True
    Rx=D@s["R"]
    Rt_x=D@rhs["R"]
    product_rhs=(rhs["e"]*s["R"]**2*Rx
                 +2*s["e"]*s["R"]*rhs["R"]*Rx
                 +s["e"]*s["R"]**2*Rt_x)
    rows=[]
    for h in H_VALUES:
        advanced=_step(ns,s,h)
        fd={k:(advanced[k]-s[k])/h for k in ("e","R","M")}
        # Independently validate the spatial derivative of Mdot.
        fd_D_M=(D@advanced["M"]-D@s["M"])/h
        # Independently validate the derivative of e*R^2*D(R).
        P0=s["e"]*s["R"]**2*(D@s["R"])
        P1=advanced["e"]*advanced["R"]**2*(D@advanced["R"])
        fd_P=(P1-P0)/h
        rows.append({
            "h":h,
            "fields":{k:{"relative_l2":_rel(rhs[k],fd[k],mask),
                         "cosine":_cos(rhs[k],fd[k],mask),
                         "rhs_l2":float(np.linalg.norm(rhs[k][mask])),
                         "fd_l2":float(np.linalg.norm(fd[k][mask]))}
                      for k in ("e","R","M")},
            "D_Mdot":{"relative_l2":_rel(D@rhs["M"],fd_D_M,mask),
                      "cosine":_cos(D@rhs["M"],fd_D_M,mask)},
            "product_e_R2_D_R":{"relative_l2":_rel(product_rhs,fd_P,mask),
                                "cosine":_cos(product_rhs,fd_P,mask),
                                "rhs_l2":float(np.linalg.norm(product_rhs[mask])),
                                "fd_l2":float(np.linalg.norm(fd_P[mask]))},
        })
    return {"N":n,"epsilon":EPSILON,"source_sha256":ns.__source_sha256__,"steps":rows}


def test_field_level_temporal_rhs_validation():
    results=[_run(n) for n in N_VALUES]
    print("FIELD_LEVEL_TEMPORAL_RHS_AUDIT="+json.dumps({
        "results":results,
        "method":"one RK4 step; forward differences compared separately to instantaneous RHS",
        "norm":"unweighted collocation-sample L2 on indices 2:-2",
        "upstream_solver_modified":False,
        "diagnostic_feedback":False,
    },sort_keys=True))
    assert len(results)==len(N_VALUES)
    for result in results:
        assert len(result["steps"])==len(H_VALUES)
        for step in result["steps"]:
            for item in step["fields"].values():
                assert np.isfinite(item["relative_l2"]) and np.isfinite(item["cosine"])
            assert np.isfinite(step["D_Mdot"]["relative_l2"])
            assert np.isfinite(step["product_e_R2_D_R"]["relative_l2"])
