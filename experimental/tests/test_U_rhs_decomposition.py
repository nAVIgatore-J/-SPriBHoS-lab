"""Decompose the upstream U and density RHS terms at every RK4 stage.

The upstream solver is observed through wrappers only. No filtered or modified
profiles are fed back into the evolution.
"""
import json
import numpy as np
from scipy.fft import dct

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _tail(v):
    a=np.asarray(v,dtype=float)
    if not np.all(np.isfinite(a)):
        return None
    c=dct(a,type=1)/(len(a)-1)
    c[0]*=.5
    c[-1]*=.5
    return float(np.linalg.norm(c[int(.9*len(c)):])/(np.linalg.norm(c)+1.e-300))


def _max(v, sl):
    a=np.asarray(v,dtype=float)[sl]
    a=a[np.isfinite(a)]
    return float(np.max(np.abs(a))) if a.size else None


def _stats(v):
    a=np.asarray(v,dtype=float)
    n=len(a)
    outer=slice(0,max(1,int(.1*n)))
    middle=slice(max(1,int(.1*n)),max(2,int(.9*n)))
    inner=slice(int(.9*n),n)
    return {
        "finite":bool(np.all(np.isfinite(a))),
        "tail10":_tail(a),
        "max_abs":_max(a,slice(None)),
        "outer10_max_abs":_max(a,outer),
        "middle_max_abs":_max(a,middle),
        "inner10_max_abs":_max(a,inner),
    }


def _run(n,max_steps=3):
    ns=load_solver_definitions(n_cheb=n,dt0=1.e-3)
    kb=ns.curvature_profile(ns.x,ns.rmww)
    kbd=ns.derivative_curvature_profile(ns.x,ns.rmww)
    amp=ns.A_versus_threshold(ns.x,ns.w,2./3.,ns.rmww)
    de,du,da,dm,dr=ns.initial_perturbation_magnitudes(amp*kb,amp*kbd,ns.rmww)
    e,r,u,a,m,g=ns.initial_conditions(ns.epsrr,de,dr,du,da,dm)
    _bind(ns,x=ns.x,D=ns.D,vector_ones=np.ones(n+1,dtype=float))

    original=ns.system_dynamic_RK
    records=[]
    def dynamic_probe(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp):
        # Exact algebraic terms from the unmodified upstream RHS.
        with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
            pressure=4.*np.pi*Rp*ns.w*ep
            # Match the upstream center regularization exactly:
            # mass fraction uses M/R^2 except at the center, where it is set to 0.
            mass_fraction=np.asarray(Mp)[:-1]/np.asarray(Rp)[:-1]**2
            mass_fraction=np.insert(mass_fraction,len(mass_fraction),0.)
            gradient=(ns.w/(1.+ns.w))*(np.asarray(devep)*np.asarray(Gp)**2)/(np.asarray(ep)*np.asarray(devRp))
            velocity_gradient=np.asarray(devUp)/np.asarray(devRp)
            u_pressure=-np.asarray(Ap)*pressure
            u_mass=-np.asarray(Ap)*mass_fraction
            u_gradient=-np.asarray(Ap)*gradient
            u_rhs=u_pressure+u_mass+u_gradient
            # Upstream replaces U/R at the center with the limiting derivative U'/R'.
            ratio_ur=np.asarray(Up)[:-1]/np.asarray(Rp)[:-1]
            ratio_ur=np.insert(ratio_ur,len(ratio_ur),velocity_gradient[-1])
            e_expansion=-np.asarray(Ap)*np.asarray(ep)*(1.+ns.w)*(2.*ratio_ur)
            e_velocity_gradient=-np.asarray(Ap)*np.asarray(ep)*(1.+ns.w)*velocity_gradient
            e_rhs=e_expansion+e_velocity_gradient
        call=len(records)
        terms={
            "U":np.asarray(Up),
            "U_rhs":u_rhs,
            "U_pressure":u_pressure,
            "U_mass":u_mass,
            "U_density_gradient":u_gradient,
            "e_rhs":e_rhs,
            "e_expansion_2U_over_R":e_expansion,
            "e_velocity_gradient_dU_dR":e_velocity_gradient,
            "density_gradient_over_radius_gradient":np.asarray(devep)/np.asarray(devRp),
            "velocity_gradient_over_radius_gradient":np.asarray(devUp)/np.asarray(devRp),
            "devU":np.asarray(devUp),
            "devR":np.asarray(devRp),
            "devE":np.asarray(devep),
        }
        records.append({
            "step":call//4+1,
            "stage":("k1","k2","k3","k4")[call%4],
            "terms":{k:_stats(v) for k,v in terms.items()},
            "term_balance_outer10":{
                "pressure":_max(u_pressure,slice(0,max(1,int(.1*n)))),
                "mass":_max(u_mass,slice(0,max(1,int(.1*n)))),
                "density_gradient":_max(u_gradient,slice(0,max(1,int(.1*n)))),
            },
        })
        return original(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp)

    _bind(ns,system_dynamic_RK=dynamic_probe)
    state={"R":r,"M":m,"e":e,"U":u,"A":a,"G":g}
    t=float(ns.t_initial)
    steps=[]
    for step in range(1,max_steps+1):
        dt=float(ns.dt0*np.sqrt(t))
        tn=t+dt
        start=len(records)
        values=ns.computation(dt,tn,state["R"],state["M"],state["e"],state["U"],state["A"],state["G"])
        uu,rr,mm,ee,aa,gg,_=values
        state={"U":uu,"R":rr,"M":mm,"e":ee,"A":aa,"G":gg}
        finite=all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step":step,"time":tn,"all_fields_finite":bool(finite),
                      "stages":records[start:]})
        t=tn
        if not finite:
            break
    return {"N":n,"steps":steps,"upstream_solver_modified":False,
            "diagnostic_feedback":False}


def test_U_rhs_decomposition():
    results={str(n):_run(n,3) for n in (1024,2048,4096)}
    print("U_RHS_DECOMPOSITION="+json.dumps(results,sort_keys=True))
    assert set(results)=={"1024","2048","4096"}
    for n in (1024,2048,4096):
        assert len(results[str(n)]["steps"])>=1
        first=results[str(n)]["steps"][0]["stages"][0]["terms"]
        assert first["U_rhs"]["finite"]
        assert first["e_rhs"]["finite"]
