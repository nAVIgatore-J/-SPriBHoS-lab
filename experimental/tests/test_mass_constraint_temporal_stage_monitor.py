"""Stage-by-stage temporal monitoring of the Misner-Sharp mass constraint.

At N=1024, 2048 and 4096, evaluates M' - 4*pi*e*R^2*R'
at every RK4 dynamic stage up to t=1.02. Local-stencil and integrated
checks are sampled at selected stages. Diagnostics do not feed back into
the solver; upstream code is unchanged.
"""
import json
import numpy as np

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind
from experimental.tests.test_spatial_resolution_convergence_102 import (
    N_VALUES, DT0, TARGET_TIME,
)
from experimental.tests.test_mass_constraint_local_integrated_validation import (
    _local_derivative, _integrated_constraint,
)

WINDOWS = (9, 13, 17, 21)
LOCAL_SAMPLE_EVERY = 40  # dynamic calls; includes initial and near-final samples


def _constraint_record(x, D, M, R, e, include_local):
    Mp = D @ M
    Rp = D @ R
    rhs = 4.0*np.pi*e*R**2*Rp
    residual = Mp-rhs
    scale = np.abs(Mp)+np.abs(rhs)
    global_scale = max(float(np.max(scale)), 1.e-300)
    # A relative pointwise metric with a declared floor avoids magnifying
    # roundoff where both sides vanish at the regular center.
    floor = 1.e-8*global_scale
    mask = scale >= floor
    rel = np.abs(residual[mask])/np.maximum(scale[mask], 1.e-300)
    result = {
        "relative_l2": float(np.linalg.norm(residual)/
            max(np.linalg.norm(Mp)+np.linalg.norm(rhs),1.e-300)),
        "absolute_linf": float(np.max(np.abs(residual))),
        "relative_linf_above_1e-8_global_scale": float(np.max(rel)) if rel.size else None,
        "active_point_count": int(np.count_nonzero(mask)),
        "global_scale_linf": global_scale,
        "max_absolute_radius": float(x[int(np.argmax(np.abs(residual)))]),
        "min_Q": float(np.min(1.0+np.asarray(M*0.0)+0.0)), # overwritten by caller
    }
    if include_local:
        local = {}
        for w in WINDOWS:
            Mpl = _local_derivative(x, M, w)
            Rpl = _local_derivative(x, R, w)
            rhsl = 4.0*np.pi*e*R**2*Rpl
            resl = Mpl-rhsl
            scl = np.abs(Mpl)+np.abs(rhsl)
            active = scl >= 1.e-8*max(float(np.max(scl)),1.e-300)
            local[str(w)] = {
                "relative_l2": float(np.linalg.norm(resl)/
                    max(np.linalg.norm(Mpl)+np.linalg.norm(rhsl),1.e-300)),
                "relative_linf_above_floor": float(np.max(
                    np.abs(resl[active])/np.maximum(scl[active],1.e-300))) if np.any(active) else None,
            }
        result["local_stencils"] = local
        result["integrated_spectral_Rprime"] = _integrated_constraint(x,M,e,R,Rp)
        result["integrated_local_Rprime"] = {
            str(w): _integrated_constraint(x,M,e,R,_local_derivative(x,R,w))
            for w in WINDOWS
        }
    return result


def _run(n):
    ns = load_solver_definitions(n_cheb=n, dt0=DT0)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2.0/3.0, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e0, r0, u0, a0, m0, g0 = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    x = np.asarray(ns.x, dtype=float)
    D = np.asarray(ns.D, dtype=float)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1,dtype=float))
    original_dynamic = ns.system_dynamic_RK
    stage_records = []
    call_count = [0]
    current = {"step": 0, "time": float(ns.t_initial), "dt": None}

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        call_count[0] += 1
        U = np.asarray(Up,dtype=float)
        R = np.asarray(Rp,dtype=float)
        M = np.asarray(Mp,dtype=float)
        e = np.asarray(ep,dtype=float)
        q = 1.0+U**2-2.0*np.divide(M,R,out=np.zeros_like(M),where=R!=0)
        sample_local = (call_count[0] == 1 or
                        call_count[0] % LOCAL_SAMPLE_EVERY == 0)
        metric = _constraint_record(x,D,M,R,e,sample_local)
        metric.update({
            "step": current["step"], "stage_call": call_count[0],
            "stage_in_step": ((call_count[0]-1)%4)+1,
            "time_label": current["time"], "dt": current["dt"],
            "Q_min": float(np.min(q)),
            "density_min": float(np.min(e)),
            "min_abs_Rprime": float(np.min(np.abs(np.asarray(devRp,dtype=float)))),
            "all_inputs_finite": bool(all(np.all(np.isfinite(v)) for v in (U,R,M,e))),
        })
        stage_records.append(metric)
        return original_dynamic(Up,Rp,Mp,Ap,Gp,ep,devep,devRp,devUp)

    _bind(ns,system_dynamic_RK=dynamic_probe)
    state={"R":np.asarray(r0),"M":np.asarray(m0),"e":np.asarray(e0),
           "U":np.asarray(u0),"A":np.asarray(a0),"G":np.asarray(g0)}
    t=float(ns.t_initial)
    post_steps=[]
    while t < TARGET_TIME-1.e-14 and len(post_steps)<500:
        dt=min(float(DT0*np.sqrt(t)),TARGET_TIME-t)
        tn=t+dt
        current.update({"step":len(post_steps)+1,"time":tn,"dt":dt})
        start=len(stage_records)
        vals=ns.computation(dt,tn,state["R"],state["M"],state["e"],
                            state["U"],state["A"],state["G"])
        uu,rr,mm,ee,aa,gg,_=vals
        state={"U":np.asarray(uu),"R":np.asarray(rr),"M":np.asarray(mm),
               "e":np.asarray(ee),"A":np.asarray(aa),"G":np.asarray(gg)}
        finite=all(np.all(np.isfinite(v)) for v in state.values())
        q=1.0+state["U"]**2-2.0*np.divide(
            state["M"],state["R"],out=np.zeros_like(state["M"]),where=state["R"]!=0)
        # Post-step diagnostic is sampled at every completed step.
        post_metric=_constraint_record(x,D,state["M"],state["R"],state["e"],False)
        post_metric.update({"step":len(post_steps)+1,"time":tn,
            "Q_min":float(np.min(q)),"density_min":float(np.min(state["e"])),
            "all_fields_finite":bool(finite)})
        post_steps.append(post_metric)
        t=tn
        if not finite:
            break

    # Include a final detailed local/integrated record, independent of stage cadence.
    final_detailed=_constraint_record(x,D,state["M"],state["R"],state["e"],True)
    return {
        "N":n,"dt0":DT0,"target_time":TARGET_TIME,"reached_time":t,
        "target_reached":bool(t>=TARGET_TIME-1.e-14),
        "steps":len(post_steps),"dynamic_stage_calls":call_count[0],
        "all_terminal_fields_finite":bool(all(np.all(np.isfinite(v)) for v in state.values())),
        "stage_records":stage_records,"post_step_records":post_steps,
        "final_detailed":final_detailed,
        "diagnostic_feedback":False,"upstream_solver_modified":False,
    }


def _series_summary(records,key):
    vals=[r[key] for r in records if r.get(key) is not None and np.isfinite(r[key])]
    if not vals:
        return None
    return {"min":float(min(vals)),"max":float(max(vals)),
            "first":float(vals[0]),"last":float(vals[-1])}


def test_mass_constraint_temporal_stage_monitor():
    runs=[_run(n) for n in N_VALUES]
    summaries=[]
    for run in runs:
        stages=run["stage_records"]
        posts=run["post_step_records"]
        summaries.append({
            "N":run["N"],"target_reached":run["target_reached"],
            "reached_time":run["reached_time"],"steps":run["steps"],
            "dynamic_stage_calls":run["dynamic_stage_calls"],
            "all_terminal_fields_finite":run["all_terminal_fields_finite"],
            "stage_relative_l2":_series_summary(stages,"relative_l2"),
            "stage_absolute_linf":_series_summary(stages,"absolute_linf"),
            "stage_relative_linf_above_floor":_series_summary(
                stages,"relative_linf_above_1e-8_global_scale"),
            "post_step_relative_l2":_series_summary(posts,"relative_l2"),
            "post_step_absolute_linf":_series_summary(posts,"absolute_linf"),
            "post_step_min_Q":_series_summary(posts,"Q_min"),
            "final_detailed":run["final_detailed"],
            "stage_records":stages,"post_step_records":posts,
        })
    result={"N_values":list(N_VALUES),"dt0":DT0,"target_time":TARGET_TIME,
            "runs":summaries,"diagnostic_feedback":False,
            "upstream_solver_modified":False}
    print("MASS_CONSTRAINT_TEMPORAL_STAGE_MONITOR="+json.dumps(result,sort_keys=True))
    assert all(r["target_reached"] for r in runs)
    assert all(r["all_terminal_fields_finite"] for r in runs)
