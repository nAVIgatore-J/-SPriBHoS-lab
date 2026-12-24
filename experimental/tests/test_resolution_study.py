"""Short pre-excision resolution diagnostic; not a convergence proof.

Runs the same initial profile for a fixed number of RK4 steps at several
Chebyshev resolutions. Reports finite-state diagnostics only. It deliberately
does not lower the horizon threshold or claim physical horizon formation.
"""
import json
import numpy as np

from experimental.checkpointing import load_checkpoint
from experimental.restartable_solver import start_run, _bind
from experimental.solver_loader import load_solver_definitions


def test_pre_excision_resolution_diagnostics(tmp_path):
    rows = []
    for n in (64, 128, 256):
        path = tmp_path / f"resolution-{n}.npz"
        result = start_run(path, max_steps=12, n_cheb=n)
        meta, arrays = load_checkpoint(path)
        ns = load_solver_definitions(n_cheb=n)
        _bind(ns, vector_ones=np.ones(n + 1), x=arrays["x"], D=arrays["D"])
        efrw = ns.energy_FRW(meta["time"])
        compaction = ns.compact_function(arrays["M"], arrays["R"], efrw)
        row = {
            "N_cheb": n,
            "steps": meta["step"],
            "time": meta["time"],
            "phase": meta["phase"],
            "Cmax": float(np.max(compaction)),
            "rho_min": float(np.min(arrays["e"])),
            "rho_max": float(np.max(arrays["e"])),
            "R_min": float(np.min(arrays["R"])),
            "finite": all(np.all(np.isfinite(arrays[k])) for k in ("R","M","e","U","A","G")),
            "status": result["status"],
        }
        assert row["finite"]
        assert row["rho_min"] > 0
        assert row["phase"] == "pre_excision"
        assert row["steps"] == 12
        rows.append(row)

    print("RESOLUTION_DIAGNOSTICS=" + json.dumps(rows, sort_keys=True))
