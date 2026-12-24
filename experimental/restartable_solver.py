"""Experimental restartable driver; upstream SPriBHoS source remains untouched."""
from __future__ import annotations
from pathlib import Path
import numpy as np

try:
    from .checkpointing import load_checkpoint, save_checkpoint
    from .restart_state import validate_solver_state
    from .solver_loader import load_solver_definitions
except ImportError:
    from checkpointing import load_checkpoint, save_checkpoint
    from restart_state import validate_solver_state
    from solver_loader import load_solver_definitions

FIELDS = ("R", "M", "e", "U", "A", "G")
HISTORY = ("Mhorizon", "rhorizon", "store_time")


def _bind(ns, **values):
    """Synchronize driver attributes with globals used by upstream functions."""
    ns.__dict__.update(values)
    # All upstream functions were exec-compiled in this shared globals dict.
    ns.search.__globals__.update(values)


def _hist(ns):
    return {k: np.asarray(getattr(ns, k), dtype=float) for k in HISTORY}


def _metadata(ns, phase, state, params):
    m = {"phase": phase, "time": float(state["t"]), "step": int(state["step"]),
         "parameters": params, "source_sha": ns.__source_sha256__}
    if phase == "pre_excision":
        m.update(Cmax=float(state.get("Cmax", 0.0)),
                 threshold_crossed=bool(state.get("threshold_crossed", False)),
                 pos_max=int(state.get("pos_max", -1)))
    else:
        for k in ("r_horizon", "r_i_excision", "derebc", "past_position_horizon"):
            m[k] = float(state[k])
    return m


def _save(path, ns, state, params):
    phase = state["phase"]
    arrays = {k: np.asarray(state[k]) for k in FIELDS}
    if phase == "pre_excision":
        arrays.update(x=np.asarray(ns.x), D=np.asarray(ns.D))
    else:
        arrays.update(x_excision=np.asarray(ns.x_excision),
                      D_excision=np.asarray(ns.Dexcision))
    arrays.update(_hist(ns))
    meta = _metadata(ns, phase, state, params)
    validate_solver_state(meta, arrays)
    return save_checkpoint(path, metadata=meta, arrays=arrays)


def _transition(ns, s):
    ns.Dexcision, ns.x_excision = ns.chebymatrix(
        ns.N_cheb, s["r_i_excision"], ns.b)
    oldx = ns.x
    for k in FIELDS:
        fn = ns.interpolate.interp1d(oldx, s[k], kind="cubic",
                                     fill_value="extrapolate")
        s[k] = np.asarray(fn(ns.x_excision))
    ns.derebc = float(np.dot(ns.Dexcision, s["e"])[-1])
    _bind(ns, Dexcision=ns.Dexcision, x_excision=ns.x_excision,
          derebc=ns.derebc)
    s["derebc"] = ns.derebc
    s["past_position_horizon"] = s["r_horizon"]
    s["phase"] = "excision"
    return s


def _params(ns, threshold):
    return {"threshold": float(threshold), "N_cheb": int(ns.N_cheb),
            "dt0": float(ns.dt0), "t_final": float(ns.t_final),
            "t_max": float(ns.t_max), "Cmaxlimit": float(ns.Cmaxlimit),
            "subs_boundary": float(ns.subs_boundary), "ddrr": float(ns.ddrr),
            "rm_N": float(ns.rm_N)}


def start_run(checkpoint, *, max_steps=1, threshold=2.0/3.0, n_cheb=None, dt0=None, stop_time=None):
    ns = load_solver_definitions(n_cheb=n_cheb, dt0=dt0)
    p = _params(ns, threshold)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, threshold, ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    ns.Mhorizon, ns.rhorizon, ns.store_time = [], [], []
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(ns.N_cheb+1, dtype=np.float64),
          Mhorizon=ns.Mhorizon, rhorizon=ns.rhorizon, store_time=ns.store_time)
    s = dict(R=r, M=m, e=e, U=u, A=a, G=g, t=float(ns.t_initial),
             step=0, Cmax=0.0, threshold_crossed=False, phase="pre_excision")
    return _advance(checkpoint, ns, s, p, max_steps, stop_time=stop_time)


def resume_run(checkpoint, *, max_steps=1):
    meta, arrays = load_checkpoint(checkpoint)
    ns = load_solver_definitions(n_cheb=int(meta["parameters"]["N_cheb"]),
                                 dt0=float(meta["parameters"]["dt0"]))
    validate_solver_state(meta, arrays)
    if meta["source_sha"] != ns.__source_sha256__:
        raise ValueError("Checkpoint source SHA differs from loaded upstream source")
    p = dict(meta["parameters"])
    for k in ("N_cheb", "dt0", "t_final", "t_max", "Cmaxlimit",
              "subs_boundary", "ddrr", "rm_N"):
        if getattr(ns, k) != p[k]:
            raise ValueError(f"Solver parameter mismatch: {k}")
    ns.Mhorizon = list(arrays["Mhorizon"])
    ns.rhorizon = list(arrays["rhorizon"])
    ns.store_time = list(arrays["store_time"])
    s = {k: np.array(arrays[k], copy=True) for k in FIELDS}
    s.update(t=float(meta["time"]), step=int(meta["step"]), phase=meta["phase"])
    if s["phase"] == "pre_excision":
        ns.x, ns.D = arrays["x"].copy(), arrays["D"].copy()
        ns.vector_ones = np.ones(ns.N_cheb+1, dtype=np.float64)
        _bind(ns, x=ns.x, D=ns.D, vector_ones=ns.vector_ones)
        s.update(Cmax=float(meta.get("Cmax", 0.0)),
                 threshold_crossed=bool(meta.get("threshold_crossed", False)),
                 pos_max=int(meta.get("pos_max", -1)))
    else:
        ns.x_excision = arrays["x_excision"].copy()
        ns.Dexcision = arrays["D_excision"].copy()
        for k in ("r_horizon", "r_i_excision", "past_position_horizon"):
            s[k] = float(meta[k])
        ns.derebc = float(meta["derebc"])
        _bind(ns, x_excision=ns.x_excision, Dexcision=ns.Dexcision,
              vector_ones=np.ones(ns.N_cheb+1, dtype=np.float64),
              derebc=ns.derebc)
        s["derebc"] = ns.derebc
    return _advance(checkpoint, ns, s, p, max_steps)


def _advance(checkpoint, ns, s, p, max_steps, stop_time=None):
    if not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a non-negative integer")
    if stop_time is not None and (not np.isfinite(stop_time) or stop_time <= s["t"]):
        raise ValueError("stop_time must be finite and later than the current solver time")
    done = 0

    # A threshold-crossing checkpoint must transition before another RK4 step.
    if s["phase"] == "pre_excision" and s.get("threshold_crossed", False):
        pos = s["pos_max"]
        if pos < 0 or pos >= len(ns.x):
            raise ValueError("Invalid pos_max in threshold-crossing checkpoint")
        efrw = ns.energy_FRW(s["t"])
        cc = ns.compact_full(s["M"], s["R"], efrw)
        s["r_horizon"] = float(ns.search_horizon(
            cc, ns.x, ns.x[pos], ns.x[pos]+ns.rmww/2))
        s["r_i_excision"] = s["r_horizon"]-ns.subs_boundary
        s = _transition(ns, s)
        _save(checkpoint, ns, s, p)

    while done < max_steps and s["phase"] == "pre_excision":
        if stop_time is not None and s["t"] >= stop_time:
            return {"status": "time_reached", "time": s["t"], "step": s["step"], "phase": s["phase"]}
        if s["t"] >= ns.t_final:
            return {"status": "no_threshold_before_t_final", "time": s["t"],
                    "step": s["step"], "phase": s["phase"]}
        dt = ns.dt0*np.sqrt(s["t"])
        if stop_time is not None:
            dt = min(dt, stop_time-s["t"])
        t = s["t"]+dt
        _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(ns.N_cheb+1, dtype=np.float64))
        u, r, m, e, a, g, efrw = ns.computation(
            dt, t, s["R"], s["M"], s["e"], s["U"], s["A"], s["G"])
        cc = ns.compact_function(m, r, efrw)
        cmax = float(np.max(cc))
        s.update(R=r.copy(), M=m.copy(), e=e.copy(), U=u.copy(), A=a.copy(),
                 G=g.copy(), t=float(t), step=s["step"]+1, Cmax=cmax,
                 threshold_crossed=(cmax > ns.Cmaxlimit))
        if cmax > 1.01:
            pos = int(np.argmax(cc))
            cc0 = ns.compact_full(m, r, efrw)
            rh = ns.search_horizon(cc0, ns.x, ns.x[pos], ns.x[pos]+ns.rmww/2)
            mi = ns.interpolate.interp1d(ns.x, s["M"], kind="cubic")
            ns.Mhorizon.append(float(mi(rh)))
            ns.rhorizon.append(float(rh))
            ns.store_time.append(float(t))
        if s["threshold_crossed"]:
            pos = int(np.argmax(cc))
            full = ns.compact_full(s["M"], s["R"], efrw)
            s["pos_max"] = pos
            s["r_horizon"] = float(ns.search_horizon(
                full, ns.x, ns.x[pos], ns.x[pos]+ns.rmww/2))
            s["r_i_excision"] = s["r_horizon"]-ns.subs_boundary
            s = _transition(ns, s)
        _save(checkpoint, ns, s, p)
        done += 1

    if stop_time is not None and s["t"] >= stop_time:
        return {"status": "time_reached", "time": s["t"], "step": s["step"], "phase": s["phase"]}

    while done < max_steps and s["phase"] == "excision":
        if s["t"] >= ns.t_max:
            return {"status": "completed", "time": s["t"], "step": s["step"],
                    "phase": s["phase"]}
        dt = ns.dt0*np.sqrt(s["t"])
        t = s["t"]+dt
        _bind(ns, x_excision=ns.x_excision, Dexcision=ns.Dexcision,
              vector_ones=np.ones(ns.N_cheb+1, dtype=np.float64), derebc=ns.derebc)
        u, r, m, e, a, g, efrw = ns.computation_excision(
            dt, t, s["R"], s["M"], s["e"], s["U"], s["A"], s["G"])
        if any(np.any(np.isnan(v)) for v in (a, u, m, e, g, r)):
            return {"status": "nan_resolution_stop", "time": s["t"],
                    "step": s["step"], "phase": s["phase"]}
        s.update(R=r.copy(), M=m.copy(), e=e.copy(), U=u.copy(), A=a.copy(),
                 G=g.copy(), t=float(t), step=s["step"]+1)
        mi = ns.interpolate.interp1d(ns.x_excision, s["M"], kind="cubic")
        cc = ns.compact_full_exc(s["M"], s["R"], efrw)
        rh = float(ns.search_horizon(
            cc, ns.x_excision, ns.x_excision[-1],
            ns.x_excision[-1]+ns.rmww/2))
        ns.Mhorizon.append(float(mi(rh)))
        ns.rhorizon.append(rh)
        ns.store_time.append(float(t))
        if rh-s["past_position_horizon"] > ns.ddrr:
            s["past_position_horizon"] = rh
            fns = {k: ns.interpolate.interp1d(
                ns.x_excision, s[k], kind="cubic", fill_value="extrapolate")
                for k in FIELDS}
            ns.Dexcision, ns.x_excision = ns.chebymatrix(
                ns.N_cheb, rh-ns.subs_boundary, ns.b)
            for k, fn in fns.items():
                s[k] = np.asarray(fn(ns.x_excision))
            ns.derebc = float(np.dot(ns.Dexcision, s["e"])[-1])
            _bind(ns, Dexcision=ns.Dexcision, x_excision=ns.x_excision,
                  derebc=ns.derebc)
            s["derebc"] = ns.derebc
        # Save only after the moving-boundary/regridding block is complete.
        _save(checkpoint, ns, s, p)
        done += 1

    return {"status": "paused", "phase": s["phase"], "time": s["t"],
            "step": s["step"], "checkpoint": str(checkpoint)}
