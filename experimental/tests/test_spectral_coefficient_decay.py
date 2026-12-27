"""Chebyshev modal-decay and diagnostic-only filtering at matched RK4 stages.

The upstream solver is instrumented but never receives filtered data. The
Dmatrix.py mapping is r=(a+b)/2 + (b-a)/2*cos(j*pi/N), so the sampled U
values are already ordered at Chebyshev-Lobatto points z=cos(j*pi/N).
"""
import json
import numpy as np
from scipy.fft import dct

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


CUTS = (0.90, 0.95, 0.98)


def _cheb_coefficients(values):
    """DCT-I coefficients for Lobatto samples, with endpoint halving."""
    y = np.asarray(values, dtype=float)
    c = dct(y, type=1) / (len(y) - 1)
    c[0] *= 0.5
    c[-1] *= 0.5
    return c


def _summarize(a):
    a = np.asarray(a, dtype=float)
    finite = a[np.isfinite(a)]
    if not finite.size:
        return {"count": 0, "max_abs": None, "rms": None}
    return {"count": int(finite.size),
            "max_abs": float(np.max(np.abs(finite))),
            "rms": float(np.sqrt(np.mean(finite * finite)))}


def _modal_summary(c):
    a = np.abs(np.asarray(c, dtype=float))
    scale = float(np.max(a)) if a.size else 0.0
    out = {"coefficient_count": int(a.size),
           "max_coefficient": scale,
           "last_mode_over_max": float(a[-1] / (scale + 1.e-300))}
    for frac in (0.01, 0.05, 0.10):
        start = max(0, int(np.floor((1.0-frac)*a.size)))
        tail = a[start:]
        out[f"tail_{int(frac*100)}pct_l2_fraction"] = float(
            np.linalg.norm(tail) / (np.linalg.norm(a) + 1.e-300))
        out[f"tail_{int(frac*100)}pct_max_over_max"] = float(
            np.max(tail) / (scale + 1.e-300))
    # A robust diagnostic slope over the last half of modes, excluding zeros.
    lo = max(1, int(0.5*a.size))
    ids = np.arange(lo, a.size)
    good = a[lo:] > max(scale*1.e-14, 1.e-300)
    if np.count_nonzero(good) >= 3:
        slope = np.polyfit(np.log(ids[good]), np.log(a[lo:][good]), 1)[0]
        out["loglog_slope_last_half"] = float(slope)
    else:
        out["loglog_slope_last_half"] = None
    return out


def _filter_diagnostics(ns, U, coeff):
    n = len(U)-1
    z = np.cos(np.pi*np.arange(n+1)/n)
    center = slice(int(0.10*n), int(0.90*n)+1)
    result = []
    for fraction in CUTS:
        keep = max(2, min(n+1, int(np.ceil(fraction*(n+1)))))
        cf = coeff.copy()
        cf[keep:] = 0.0
        filtered = np.polynomial.chebyshev.chebval(z, cf)
        delta = filtered-U
        deriv = ns.D @ filtered
        result.append({
            "keep_fraction": fraction,
            "kept_modes": keep,
            "discarded_modes": n+1-keep,
            "U_change_global": _summarize(delta),
            "U_change_center_10_90": _summarize(delta[center]),
            "U_relative_l2_change": float(np.linalg.norm(delta) /
                                           (np.linalg.norm(U)+1.e-300)),
            "filtered_derivative_global": _summarize(deriv),
            "filtered_derivative_center_10_90": _summarize(deriv[center]),
            "derivative_change_global": _summarize(deriv-(ns.D @ U)),
            "derivative_change_center_10_90": _summarize(
                (deriv-(ns.D @ U))[center]),
        })
    return result


def _run(n, max_steps=3):
    ns = load_solver_definitions(n_cheb=n, dt0=1.e-3)
    kb = ns.curvature_profile(ns.x, ns.rmww)
    kbd = ns.derivative_curvature_profile(ns.x, ns.rmww)
    amp = ns.A_versus_threshold(ns.x, ns.w, 2./3., ns.rmww)
    de, du, da, dm, dr = ns.initial_perturbation_magnitudes(
        amp*kb, amp*kbd, ns.rmww)
    e, r, u, a, m, g = ns.initial_conditions(ns.epsrr, de, dr, du, da, dm)
    _bind(ns, x=ns.x, D=ns.D, vector_ones=np.ones(n+1, dtype=float))

    original_dynamic = ns.system_dynamic_RK
    records = []

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        values = np.asarray(Up, dtype=float)
        if np.all(np.isfinite(values)):
            coeff = _cheb_coefficients(values)
            modal = _modal_summary(coeff)
            filt = _filter_diagnostics(ns, values, coeff)
            # Verify DCT-I convention by reconstructing the unfiltered samples.
            z = np.cos(np.pi*np.arange(n+1)/n)
            reconstructed = np.polynomial.chebyshev.chebval(z, coeff)
            reconstruction_error = _summarize(reconstructed-values)
        else:
            modal, filt, reconstruction_error = None, [], None
        records.append({
            "stage_call": len(records)+1,
            "step": len(records)//4+1,
            "stage": ("k1", "k2", "k3", "k4")[len(records)%4],
            "U_finite": bool(np.all(np.isfinite(values))),
            "U_range": ([float(np.nanmin(values)), float(np.nanmax(values))]
                        if np.any(np.isfinite(values)) else None),
            "modal": modal,
            "unfiltered_reconstruction_error": reconstruction_error,
            "diagnostic_filters": filt,
        })
        return original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    _bind(ns, system_dynamic_RK=dynamic_probe)
    state = {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}
    t = float(ns.t_initial)
    steps = []
    for step in range(1, max_steps+1):
        dt = float(ns.dt0*np.sqrt(t))
        tn = t+dt
        start = len(records)
        values = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                                state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {"U": uu, "R": rr, "M": mm, "e": ee, "A": aa, "G": gg}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step": step, "t_start": t, "t_end": tn,
                      "all_fields_finite": bool(finite),
                      "stages": records[start:]})
        t = tn
        if not finite:
            break
    return {"N": n, "grid_mapping": "r=(a+b)/2+(b-a)/2*cos(j*pi/N)",
            "coefficient_transform": "scipy.fft.dct(type=1), endpoint coefficients halved",
            "filtered_profiles_fed_to_solver": False, "steps": steps}


def test_spectral_coefficient_decay():
    results = {str(n): _run(n, 3) for n in (1024, 2048, 4096)}
    print("SPECTRAL_COEFFICIENT_DECAY="+json.dumps(results, sort_keys=True))
    assert set(results) == {"1024", "2048", "4096"}
    for n in (1024, 2048, 4096):
        assert results[str(n)]["steps"]
        first = results[str(n)]["steps"][0]["stages"][0]
        assert first["U_finite"]
        assert first["unfiltered_reconstruction_error"]["max_abs"] < 1.e-9
