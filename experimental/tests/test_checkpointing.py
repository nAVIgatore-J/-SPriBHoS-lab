import json
import numpy as np
import pytest

from checkpointing import load_checkpoint, save_checkpoint


def test_round_trip(tmp_path):
    path = tmp_path / "state.npz"
    metadata = {"phase": "pre_excision", "time": 12.5, "step": 37}
    arrays = {
        "R": np.linspace(0.0, 1.0, 9),
        "M": np.arange(9, dtype=np.float64) ** 2,
        "rho": np.full(9, 0.125),
    }
    digest = save_checkpoint(path, metadata=metadata, arrays=arrays)
    loaded_meta, loaded_arrays = load_checkpoint(path)
    assert loaded_meta == metadata
    assert len(digest) == 64
    for name in arrays:
        np.testing.assert_array_equal(loaded_arrays[name], arrays[name])


def test_rejects_object_arrays(tmp_path):
    with pytest.raises(TypeError):
        save_checkpoint(tmp_path / "bad.npz", metadata={}, arrays={"bad": np.array([object()])})


def test_rejects_tampering(tmp_path):
    path = tmp_path / "state.npz"
    save_checkpoint(path, metadata={"phase": "test"}, arrays={"x": np.arange(5)})
    with np.load(path, allow_pickle=False) as archive:
        manifest = archive["__manifest__"].copy()
        digest = archive["__sha256__"].copy()
        x = archive["x"].copy()
    x[2] = 999
    np.savez_compressed(path, __manifest__=manifest, __sha256__=digest, x=x)
    with pytest.raises(ValueError, match="SHA-256"):
        load_checkpoint(path)
