"""Spatial-profile resolution comparison at a common physical grid.

This is a numerical diagnostic, not a proof of continuum convergence. Each
resolution is evolved for 512 RK4 steps; profiles are compared only on the
intersection of their coordinate supports and interpolated to one uniform grid.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run, _bind
from experimental.solver_loader import load_solver_definitions


def _ascending(x, y):
    order = np.argsort(np.asarray(x))
    return np.asarray(x)[order], np.asarray(y)[order]


def _norms(reference, candidate):
    delta = candidate - reference
    scale = max(float(np.max(np.abs(reference))), 1.0e-14)
    return {
        "L1_abs": float(np.trapezoid(np.abs(delta))),
        "L2_abs": float(np.sqrt(np.trapezoid(delta * delta))),
        "Linf_abs": float(np.max(np.abs(delta))),
        "Linf_rel": float(np.max(np.abs(delta)) / scale),
    }


def test_spatial_profile_resolution_comparison(tmp_path):
    states = {}
    for n in (64, 128, 256):
        path = tmp_path / f"profile-resolution-{n}.npz"
        result = start_run(path, max_steps=512, n_cheb=n)
        meta, arrays = load_checkpoint(path)
        assert meta["step"] == 512
        assert meta["phase"] == "pre_excision"
        assert result["status"] == "paused"
        ns = load_solver_definitions(n_cheb=n)
        _bind(ns, vector_ones=np.ones(n + 1), x=arrays["x"], D=arrays["D"])
        efrw = ns.energy_FRW(meta["time"])
        compaction = ns.compact_function(arrays["M"], arrays["R"], efrw)
        x, _ = _ascending(arrays["x"], arrays["R"])
        profiles = {}
        for field in ("e", "M", "R", "U"):
            xx, yy = _ascending(arrays["x"], arrays[field])
            profiles[field] = (xx, yy)
        cx, cy = _ascending(arrays["x"], compaction)
        profiles["C"] = (cx, cy)
        states[n] = {"time": meta["time"], "profiles": profiles}

    # All runs must represent the same physical time before comparing profiles.
    times = [states[n]["time"] for n in states]
    assert max(times) - min(times) < 1.0e-12

    lower = max(states[n]["profiles"]["R"][0][0] for n in states)
    upper = min(states[n]["profiles"]["R"][0][-1] for n in states)
    assert upper > lower
    grid = np.linspace(lower, upper, 500)

    reference = states[256]["profiles"]
    rows = []
    for n in (64, 128):
        row = {"N_cheb": n, "reference_N_cheb": 256, "time": times[0]}
        for field in ("e", "M", "R", "U", "C"):
            xr, yr = reference[field]
            xn, yn = states[n]["profiles"][field]
            ref_values = np.interp(grid, xr, yr)
            values = np.interp(grid, xn, yn)
            row[field] = _norms(ref_values, values)
        rows.append(row)

    # Basic integrity checks; do not impose an arbitrary convergence threshold.
    for n in states:
        for field in ("e", "M", "R", "U", "C"):
            x, y = states[n]["profiles"][field]
            assert np.all(np.isfinite(x))
            assert np.all(np.isfinite(y))
        assert np.min(states[n]["profiles"]["e"][1]) > 0

    print("SPATIAL_PROFILE_DIAGNOSTICS=" + json.dumps(rows, sort_keys=True))
