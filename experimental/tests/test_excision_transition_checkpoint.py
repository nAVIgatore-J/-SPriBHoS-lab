"""Synthetic excision-transition checkpoint test.

This exercises grid remapping, serialization and restore in the excision
phase. The horizon radius is deliberately synthetic: this is not evidence
that the physical AH threshold has been reached.
"""
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import (
    FIELDS, _bind, _params, _save, _transition, resume_run, start_run,
)
from experimental.solver_loader import load_solver_definitions


def test_synthetic_excision_transition_checkpoint_can_be_restored(tmp_path):
    checkpoint = tmp_path / "synthetic-excision.npz"

    # Create a genuine upstream initial state and one completed pre-excision
    # RK step. This keeps all field data sourced from the real solver.
    start_run(checkpoint, max_steps=1)
    meta, arrays = load_checkpoint(checkpoint)

    ns = load_solver_definitions()
    ns.x = arrays["x"].copy()
    ns.D = arrays["D"].copy()
    ns.Mhorizon = list(arrays["Mhorizon"])
    ns.rhorizon = list(arrays["rhorizon"])
    ns.store_time = list(arrays["store_time"])

    state = {name: arrays[name].copy() for name in FIELDS}
    state.update(
        t=float(meta["time"]),
        step=int(meta["step"]),
        phase="pre_excision",
        r_horizon=10.0,
        r_i_excision=10.0 - ns.subs_boundary,
        past_position_horizon=10.0,
    )
    params = dict(meta["parameters"])

    # Exercise the actual transition routine, but do not claim that 10.0 is
    # a horizon found by the physical root finder.
    state = _transition(ns, state)
    _save(checkpoint, ns, state, params)

    transition_meta, transition_arrays = load_checkpoint(checkpoint)
    assert transition_meta["phase"] == "excision"
    assert transition_arrays["x_excision"].shape == (ns.N_cheb + 1,)
    assert transition_arrays["D_excision"].shape == (
        ns.N_cheb + 1, ns.N_cheb + 1
    )
    for name in FIELDS:
        assert np.all(np.isfinite(transition_arrays[name]))

    # The upstream functions resolve these names from their exec globals,
    # not from the SimpleNamespace attributes. Verify the driver synchronizes them.
    _bind(ns, Dexcision=ns.Dexcision, x_excision=ns.x_excision,
          vector_ones=np.ones(ns.N_cheb + 1), derebc=ns.derebc)
    globals_used = ns.computation_excision.__globals__
    assert globals_used["Dexcision"] is ns.Dexcision
    assert globals_used["x_excision"] is ns.x_excision
    assert globals_used["derebc"] == ns.derebc

    # A zero-step resume loads and validates the excision state in a fresh
    # solver namespace without advancing the physical evolution.
    restored = resume_run(checkpoint, max_steps=0)
    assert restored["status"] == "paused"
    assert restored["phase"] == "excision"
    assert restored["step"] == transition_meta["step"]
