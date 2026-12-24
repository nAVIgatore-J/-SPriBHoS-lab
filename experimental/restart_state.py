"""Typed validation contract for resumable SPriBHoS solver snapshots.

This module does not hook into the upstream solver yet. It defines the minimum
state that an instrumented solver must capture at a completed RK4 step.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

COMMON_HISTORY = {"Mhorizon", "rhorizon", "store_time"}
FIELD_ARRAYS = {"R", "M", "e", "U", "A", "G"}

PHASE_ARRAYS = {
    "pre_excision": FIELD_ARRAYS | {"x", "D"} | COMMON_HISTORY,
    "excision": FIELD_ARRAYS | {"x_excision", "D_excision"} | COMMON_HISTORY,
}

PRE_METADATA = {"phase", "time", "step", "parameters", "source_sha"}
EXCISION_METADATA = PRE_METADATA | {
    "r_horizon", "r_i_excision", "derebc", "past_position_horizon",
}


def validate_solver_state(metadata: Mapping[str, Any],
                          arrays: Mapping[str, np.ndarray]) -> None:
    """Raise ValueError unless a snapshot contains a complete phase state."""
    phase = metadata.get("phase")
    if phase not in PHASE_ARRAYS:
        raise ValueError(f"Unknown solver phase: {phase!r}")

    required_meta = PRE_METADATA if phase == "pre_excision" else EXCISION_METADATA
    missing_meta = sorted(required_meta - set(metadata))
    if missing_meta:
        raise ValueError(f"Missing {phase} metadata: {', '.join(missing_meta)}")

    missing_arrays = sorted(PHASE_ARRAYS[phase] - set(arrays))
    if missing_arrays:
        raise ValueError(f"Missing {phase} arrays: {', '.join(missing_arrays)}")

    if not isinstance(metadata["time"], (int, float)) or metadata["time"] <= 0:
        raise ValueError("time must be a positive number")
    if not isinstance(metadata["step"], int) or metadata["step"] < 0:
        raise ValueError("step must be a non-negative integer")
    if not isinstance(metadata["parameters"], Mapping) or not metadata["parameters"]:
        raise ValueError("parameters must be a non-empty mapping")
    if not isinstance(metadata["source_sha"], str) or not metadata["source_sha"]:
        raise ValueError("source_sha must identify the solver source revision")

    grid_name = "x" if phase == "pre_excision" else "x_excision"
    grid = np.asarray(arrays[grid_name])
    if grid.ndim != 1 or grid.size < 4:
        raise ValueError(f"{grid_name} must be a 1D grid with at least four points")
    delta = np.diff(grid)
    strictly_monotonic = np.all(delta > 0) or np.all(delta < 0)
    if not np.all(np.isfinite(grid)) or not strictly_monotonic:
        raise ValueError(f"{grid_name} must be finite and strictly monotonic (increasing or decreasing)")

    for name in FIELD_ARRAYS:
        value = np.asarray(arrays[name])
        if value.shape != grid.shape:
            raise ValueError(f"{name} shape {value.shape} does not match {grid_name} {grid.shape}")
        if not np.issubdtype(value.dtype, np.number) or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must contain finite numeric values")

    derivative_name = "D" if phase == "pre_excision" else "D_excision"
    derivative = np.asarray(arrays[derivative_name])
    if derivative.shape != (grid.size, grid.size):
        raise ValueError(f"{derivative_name} must be square and match the grid size")

    history_lengths = {np.asarray(arrays[name]).size for name in COMMON_HISTORY}
    if len(history_lengths) != 1:
        raise ValueError("Horizon history arrays must have equal lengths")

    if phase == "excision":
        for name in ("r_horizon", "r_i_excision", "past_position_horizon", "derebc"):
            value = metadata[name]
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
