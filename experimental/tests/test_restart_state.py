import numpy as np
import pytest

from restart_state import validate_solver_state


def valid_state(phase="pre_excision"):
    grid = np.linspace(0.1, 1.0, 5)
    arrays = {name: np.ones(5) for name in ("R", "M", "e", "U", "A", "G")}
    arrays.update({"Mhorizon": np.array([0.2]), "rhorizon": np.array([0.3]),
                   "store_time": np.array([2.0])})
    metadata = {"phase": phase, "time": 2.0, "step": 10,
                "parameters": {"N_cheb": 4}, "source_sha": "abc123"}
    if phase == "pre_excision":
        arrays.update({"x": grid, "D": np.eye(5)})
    else:
        arrays.update({"x_excision": grid, "D_excision": np.eye(5)})
        metadata.update({"r_horizon": 0.3, "r_i_excision": 0.24,
                         "derebc": 0.0, "past_position_horizon": 0.3})
    return metadata, arrays


@pytest.mark.parametrize("phase", ["pre_excision", "excision"])
def test_accepts_complete_phase_state(phase):
    metadata, arrays = valid_state(phase)
    validate_solver_state(metadata, arrays)


def test_rejects_missing_excision_boundary_state():
    metadata, arrays = valid_state("excision")
    del metadata["derebc"]
    with pytest.raises(ValueError, match="derebc"):
        validate_solver_state(metadata, arrays)


def test_rejects_grid_field_shape_mismatch():
    metadata, arrays = valid_state()
    arrays["M"] = np.ones(4)
    with pytest.raises(ValueError, match="does not match"):
        validate_solver_state(metadata, arrays)


def test_rejects_non_monotonic_grid():
    metadata, arrays = valid_state()
    arrays["x"][2] = arrays["x"][1]
    with pytest.raises(ValueError, match="strictly monotonic"):
        validate_solver_state(metadata, arrays)


def test_accepts_descending_chebyshev_grid():
    metadata, arrays = valid_state()
    arrays["x"] = arrays["x"][::-1].copy()
    validate_solver_state(metadata, arrays)
