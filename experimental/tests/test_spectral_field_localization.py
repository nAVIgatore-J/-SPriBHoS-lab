"""Cross-field modal growth and spatial localization of high-mode derivatives.

All filters are diagnostic-only. The upstream solver receives only its
original unfiltered stage arrays. Chebyshev coefficients identify modal
contamination; D@(field - low_pass(field)) maps its derivative impact back
onto the radial grid (outer boundary at index 0, center at index N).
"""
import json
import numpy as np
from scipy.fft import dct

from experimental.solver_loader import load_solver_definitions
from experimental.restartable_solver import _bind


FIELDS = ("U", "R", "M", "e", "A", "G")
KEEP_FRACTIONS = (0.90, 0.95, 0.98)


def _coefficients(values):
    values = np.asarray(values, dtype=float)
    c = dct(values, type=1) / (len(values) - 1)
    c[0] *= 0.5
    c[-1] *= 0.5
    return c


def _stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        return {"count": 0, "max_abs": None, "rms": None}
    return {"count": int(a.size), "max_abs": float(np.max(np.abs(a))),
            "rms": float(np.sqrt(np.mean(a*a)))}


def _regions(values, x):
    n = len(values) - 1
    bands = {
        "outer_1pct": slice(0, max(1, int(np.ceil(.01*n)))),
        "outer_10pct": slice(0, max(1, int(np.ceil(.10*n)))),
        "interior_10_90pct": slice(int(.10*n), max(int(.10*n)+1, int(.90*n))),
        "inner_10pct": slice(int(.90*n), n+1),
        "inner_1pct": slice(max(0, n-int(np.ceil(.01*n))), n+1),
    }
    result = {name: _stats(np.asarray(values)[sl]) for name, sl in bands.items()}
    valid = np.flatnonzero(np.isfinite(values))
    if valid.size:
        j = int(valid[np.argmax(np.abs(np.asarray(values)[valid]))])
        result["global_max"] = {"index": j, "x": float(x[j]),
                                "value": float(values[j])}
    else:
        result["global_max"] = None
    return result


def _modal(c):
    a = np.abs(np.asarray(c, dtype=float))
    norm = np.linalg.norm(a)
    out = {"coefficient_count": int(a.size),
           "tail_10pct_l2_fraction": float(np.linalg.norm(a[int(.9*a.size):]) /
                                           (norm + 1.e-300)),
           "last_mode_over_max": float(a[-1] / (np.max(a) + 1.e-300))}
    lo = max(1, int(.5*a.size))
    ids = np.arange(lo, a.size)
    good = a[lo:] > max(float(np.max(a))*1.e-14, 1.e-300)
    out["loglog_slope_last_half"] = (
        float(np.polyfit(np.log(ids[good]), np.log(a[lo:][good]), 1)[0])
        if np.count_nonzero(good) >= 3 else None)
    return out


def _field_diagnostics(D, x, values):
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        return {"finite": False, "modal": None, "filters": []}
    coeff = _coefficients(values)
    z = np.cos(np.pi*np.arange(len(values))/(len(values)-1))
    reconstruction = np.polynomial.chebyshev.chebval(z, coeff)
    filters = []
    for fraction in KEEP_FRACTIONS:
        keep = max(2, int(np.ceil(fraction*len(values))))
        low = coeff.copy()
        low[keep:] = 0.0
        filtered = np.polynomial.chebyshev.chebval(z, low)
        derivative_delta = D @ (values-filtered)
        filters.append({
            "keep_fraction": fraction,
            "kept_modes": keep,
            "discarded_modes": len(values)-keep,
            "field_relative_l2_change": float(np.linalg.norm(values-filtered) /
                                               (np.linalg.norm(values)+1.e-300)),
            "derivative_delta_regions": _regions(derivative_delta, x),
        })
    return {
        "finite": True,
        "modal": _modal(coeff),
        "reconstruction_max_abs": float(np.max(np.abs(reconstruction-values))),
        "filters": filters,
    }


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
    stage_records = []

    def dynamic_probe(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp):
        fields = {"U": Up, "R": Rp, "M": Mp, "e": ep, "A": Ap, "G": Gp}
        diagnostics = {name: _field_diagnostics(ns.D, ns.x, fields[name])
                       for name in FIELDS}
        stage_records.append({
            "stage_call": len(stage_records)+1,
            "step": len(stage_records)//4+1,
            "stage": ("k1", "k2", "k3", "k4")[len(stage_records)%4],
            "fields": diagnostics,
        })
        return original_dynamic(Up, Rp, Mp, Ap, Gp, ep, devep, devRp, devUp)

    _bind(ns, system_dynamic_RK=dynamic_probe)
    state = {"R": r, "M": m, "e": e, "U": u, "A": a, "G": g}
    t = float(ns.t_initial)
    steps = []
    for step in range(1, max_steps+1):
        dt = float(ns.dt0*np.sqrt(t))
        tn = t+dt
        start = len(stage_records)
        values = ns.computation(dt, tn, state["R"], state["M"], state["e"],
                                state["U"], state["A"], state["G"])
        uu, rr, mm, ee, aa, gg, _ = values
        state = {"U": uu, "R": rr, "M": mm, "e": ee, "A": aa, "G": gg}
        finite = all(np.all(np.isfinite(v)) for v in state.values())
        steps.append({"step": step, "t_start": t, "t_end": tn,
                      "all_fields_finite": bool(finite),
                      "stages": stage_records[start:]})
        t = tn
        if not finite:
            break
    return {"N": n, "radial_order": "x[0]=outer boundary; x[-1]=center",
            "filtered_profiles_fed_to_solver": False, "steps": steps}


def test_spectral_field_localization():
    results = {str(n): _run(n, 3) for n in (1024, 2048, 4096)}
    print("SPECTRAL_FIELD_LOCALIZATION="+json.dumps(results, sort_keys=True))
    assert set(results) == {"1024", "2048", "4096"}
    for n in (1024, 2048, 4096):
        first = results[str(n)]["steps"][0]["stages"][0]["fields"]
        assert all(first[name]["finite"] for name in FIELDS)
        assert all(first[name]["reconstruction_max_abs"] < 1.e-8
                   for name in FIELDS)
