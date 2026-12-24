# Checkpoint infrastructure: implementation status

## Completed in this commit
- Added `experimental/checkpointing.py`: versioned NPZ checkpoints, atomic replacement, manifest of array shape/dtype, SHA-256 integrity verification, no pickle loading.
- Added unit tests for round-trip, object-array rejection and tamper detection.
- Added a GitHub Actions workflow to compile the upstream sources and run the checkpoint unit tests.

## Important limitation
This is a tested checkpoint storage primitive, **not yet an integrated SPriBHoS solver restart**. The upstream `search()` function is monolithic and keeps the evolving state in local variables. A full restart requires instrumentation at safe points in both evolution phases and must include:
- phase and current time;
- all evolving arrays `R, M, e, U, A, G`;
- current radial grid and Chebyshev differentiation matrix (or reproducible grid parameters);
- excision flag, `x_excision`, `Dexcision`, `derebc`;
- horizon location, previous horizon location and output histories;
- all run parameters and source revision.

## Acceptance test still required
A short uninterrupted run must be compared with the same run interrupted at a checkpoint and resumed in a fresh process. Compare all final state arrays and horizon histories within a declared tolerance. Until that test passes, do not claim restartability and do not start a long production run.


## Restart-state contract added
- Added `experimental/restart_state.py` with phase-specific validation for snapshots at completed RK4 step boundaries.
- The pre-excision contract requires the full fluid state, radial grid, differentiation matrix, and horizon histories.
- The post-excision contract requires the corresponding excised-domain state plus boundary derivative and moving-horizon/excision bookkeeping.
- Added tests for both phases and rejection of incomplete or inconsistent state.

This is a validation contract only. The upstream solver is still not instrumented to emit or consume these snapshots, and no interrupted-versus-resumed numerical equivalence test has been run. In particular, the restartable copy/driver and safe-point hooks remain outstanding.


## Source revalidation and import-safe load check (2026-12-24)
- The newly supplied `SPriBHoS-main.zip` was readable. Its `SPriBHoS_excision.py` is 20,000 bytes; its Git blob SHA-1 is `d6f3cd16581ea047797a169455b256ec0684e90d`, matching the tracked upstream file.
- The definitions section was loaded locally from the supplied archive with NumPy, SciPy and SymPy available. The functions `search`, `computation` and `computation_excision` were defined successfully; the module-level launch statement was excluded, so no physical simulation was run.
- GitHub Actions for the import-safe loader and its tests completed successfully (source syntax workflow and checkpoint infrastructure workflow).

## Remaining blocker before true restart integration
The upstream `search()` function has two coupled loops and a threshold-triggered transition. A correct pre-excision checkpoint must preserve the just-completed step's compaction maximum and resume by re-evaluating the threshold transition before advancing time; otherwise a checkpoint taken on the threshold-crossing step can skip horizon/excision initialization. Post-excision checkpoints must also preserve the moving-boundary update state. These control-flow details must be instrumented and tested, not inferred from array serialization alone.


## Detailed control-flow audit (2026-12-24)
The tracked upstream source was re-opened directly from GitHub and inspected through the complete `search(thresh)` body. The following restart boundaries are now confirmed from source:

### Pre-excision loop
- Each iteration computes `dt = dt0*sqrt(t)`, increments `t`, then calls `computation(...)` and computes `CC`/`Cmax`.
- The six state arrays are replaced by the completed RK4 outputs before the `Cmax > Cmaxlimit` branch is evaluated.
- The threshold branch computes `pos_max`, `r_horizon`, and `r_i_excision = r_horizon-subs_boundary`, then breaks.
- Therefore a resumable safe point must include the completed state and threshold decision data; a resumed driver must perform the threshold/excision transition before taking another RK4 step whenever the saved step crossed the threshold.
- If the loop exits through `t >= t_final` without crossing `Cmaxlimit`, the current upstream function does not define a valid excision start. The experimental driver must report this as a non-formation/timeout outcome rather than use uninitialized transition variables.

### Excision transition
The transition constructs `Dexcision, x_excision`, interpolates all six fields onto the new grid, and computes `derebc = dot(Dexcision, evex)[-1]`. It also initializes `past_position_horizon` and the initial horizon mass. A checkpoint labelled `excision` is valid only after all of these operations have completed.

### Excision loop
After each completed RK4 update, the driver updates the six fields, interpolates the horizon mass, appends `Mhorizon`, `rhorizon`, and `store_time`, and may move the excision boundary when `dr > ddrr`. A checkpoint must be taken after the entire boundary-movement block, not between its interpolation and reassignment operations. Required control state includes `past_position_horizon`, `derebc`, current `x_excision,Dexcision`, and the histories.

### Verification status
This is a source-level control-flow audit, not a solver restart implementation or a physical simulation. No uninterrupted-versus-resumed numerical equivalence result exists yet. Production parameters have not been run.


## Experimental restart driver added (2026-12-24)
- Added `experimental/restartable_solver.py`, which uses the import-safe loader and the existing atomic checkpoint format. It advances a caller-limited number of RK4 steps and writes a checkpoint at each completed step.
- It implements both pre-excision and excision phases, including threshold-triggered transition, excision-grid interpolation, horizon histories, and moving-boundary regridding.
- The checkpoint records the exact upstream source SHA and run parameters; resume rejects source or parameter mismatches.
- The upstream source under `upstream/` remains unchanged.

### Important validation boundary
This is an experimental implementation, not yet accepted as numerically equivalent to the original monolithic solver. The existing CI checks syntax and infrastructure tests; they do not execute the physical solver. No real uninterrupted-versus-resumed comparison has been performed, and no production run has been started. The next acceptance gate is a short, controlled solver run that reaches the excision transition, followed by a fresh-process resume comparison of all six fields and horizon histories. Until that gate passes, use the driver for controlled validation only, not for scientific production results.
