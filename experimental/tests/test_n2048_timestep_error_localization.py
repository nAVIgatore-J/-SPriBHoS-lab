"""Spatial localization of matched-time timestep discrepancies at N=2048.

Locates absolute and locally normalized profile differences in e and Q at
the common target time. Regions follow the solver grid ordering:
index 0 is the outer boundary and index -1 is the center.
No solver feedback or upstream modifications are performed.
"""
import json
import numpy as np

from experimental.tests.test_n2048_three_timestep_convergence import (
    N, TARGET_TIME, _run,
)


def _regions(n):
    return {
        "outer_0_20": slice(0, 21),
        "interior": slice(21, n - 20),
        "center_last_20": slice(n - 20, n),
    }


def _peak_record(diff, scale, x, region_slice):
    d = np.asarray(diff, dtype=float)[region_slice]
    s = np.asarray(scale, dtype=float)[region_slice]
    xx = np.asarray(x, dtype=float)[region_slice]
    if d.size == 0:
        return None
    local_idx = int(np.argmax(d))
    absolute = float(d[local_idx])
    denom = np.maximum(s, 1.e-300)
    rel_idx = int(np.argmax(d / denom))
    return {
        "max_abs": absolute,
        "max_abs_index": int(np.arange(len(x))[region_slice][local_idx]),
        "max_abs_radius": float(xx[local_idx]),
        "max_local_relative": float((d / denom)[rel_idx]),
        "max_local_relative_index": int(np.arange(len(x))[region_slice][rel_idx]),
        "max_local_relative_radius": float(xx[rel_idx]),
    }


def _compare_profiles(left, right, field, x):
    a = np.asarray(left["fields"][field], dtype=float)
    b = np.asarray(right["fields"][field], dtype=float)
    diff = np.abs(a - b)
    global_scale = max(float(np.max(np.abs(a))),
                       float(np.max(np.abs(b))), 1.e-300)
    local_scale = np.maximum(np.maximum(np.abs(a), np.abs(b)),
                             1.e-12 * global_scale)
    regions = _regions(len(x))
    return {
        "global": _peak_record(diff, local_scale, x, slice(0, len(x))),
        "by_region": {
            name: _peak_record(diff, local_scale, x, region)
            for name, region in regions.items()
        },
        "global_relative_l2": float(
            np.linalg.norm(a - b) /
            max(np.linalg.norm(a), np.linalg.norm(b), 1.e-300)
        ),
    }


def test_n2048_timestep_discrepancy_spatial_localization():
    dt_values = (1.e-3, 5.e-4, 2.5e-4)
    runs = [_run(v) for v in dt_values]
    assert all(r["target_reached"] and r["all_fields_finite"] for r in runs)

    x = np.asarray(runs[0]["x"], dtype=float)
    comparisons = {}
    for i, j in ((0, 1), (1, 2), (0, 2)):
        key = f"dt{dt_values[i]}_vs_dt{dt_values[j]}"
        comparisons[key] = {
            field: _compare_profiles(runs[i], runs[j], field, x)
            for field in ("e", "Q")
        }

    result = {
        "N": N,
        "target_time": TARGET_TIME,
        "runs": [
            {"dt0": r["dt0"], "steps": r["steps"],
             "reached_time": r["reached_time"],
             "rho_min": r["rho_min"], "Q_min": r["Q_min"]}
            for r in runs
        ],
        "comparisons": comparisons,
        "region_convention": {
            "outer_0_20": "indices 0..20; index 0 is outer boundary",
            "interior": "indices 21..N-20",
            "center_last_20": "last 20 indices; index N is center",
        },
        "local_relative_floor": "1e-12 times the global max absolute field value",
        "diagnostic_feedback": False,
        "upstream_solver_modified": False,
    }
    print("N2048_TIMESTEP_SPATIAL_ERROR_LOCALIZATION=" +
          json.dumps(result, sort_keys=True))
    assert len(comparisons) == 3
