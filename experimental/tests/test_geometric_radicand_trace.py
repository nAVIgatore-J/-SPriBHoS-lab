"""Trace the geometric radicand used to compute G at every RK static stage."""
import json
import numpy as np
from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


def _run(n, steps=4):
    ns = load_solver_definitions(n_cheb=n, dt0=1.e-3)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=np.float64))
    original = ns.system_static
    records = []

    def probe(epc, Mpc, Rpc, Upc, efrw):
        fraction = np.insert(np.asarray(Mpc)[:-1]/np.asarray(Rpc)[:-1], len(Mpc)-1, 0.)
        rad = 1. + np.asarray(Upc)**2 - 2.*fraction
        finite = np.isfinite(rad)
        imin = int(np.argmin(np.where(finite, rad, np.inf)))
        records.append({
            "call": len(records)+1, "N": n,
            "rad_min": float(rad[imin]) if np.isfinite(rad[imin]) else None,
            "index_min": imin, "r_at_min": float(ns.x[imin]),
            "rad_index1": float(rad[1]) if np.isfinite(rad[1]) else None,
            "r_index1": float(ns.x[1]),
            "rho_index1": float(epc[1]) if np.isfinite(epc[1]) else None,
            "U_index1": float(Upc[1]) if np.isfinite(Upc[1]) else None,
            "M_index1": float(Mpc[1]) if np.isfinite(Mpc[1]) else None,
            "R_index1": float(Rpc[1]) if np.isfinite(Rpc[1]) else None,
            "fraction_index1": float(fraction[1]) if np.isfinite(fraction[1]) else None,
            "rad_finite_count": int(finite.sum()),
        })
        return original(epc, Mpc, Rpc, Upc, efrw)

    _bind(ns, system_static=probe)
    t = float(ns.t_initial)
    state = {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}
    completed = []
    for step in range(1, steps+1):
        dt=ns.dt0*np.sqrt(t); tn=t+dt
        vals=ns.computation(dt,tn,state["R"],state["M"],state["e"],state["U"],state["A"],state["G"])
        uu,rr,mm,ee,aa,gg,_=vals
        state={"U":uu,"R":rr,"M":mm,"e":ee,"A":aa,"G":gg}
        completed.append({"step":step,"time":float(tn),
                          "all_fields_finite":all(np.all(np.isfinite(v)) for v in state.values()),
                          "rho_min":float(np.min(ee[np.isfinite(ee)])) if np.any(np.isfinite(ee)) else None})
        if not all(np.all(np.isfinite(v)) for v in state.values()):
            break
        t=tn
    return {"N":n,"completed":completed,"static_stage_radicands":records}


def test_trace_geometric_radicand():
    result=[_run(2048,7),_run(4096,4)]
    print("GEOMETRIC_RADICAND_TRACE="+json.dumps(result,sort_keys=True))
    assert len(result)==2
