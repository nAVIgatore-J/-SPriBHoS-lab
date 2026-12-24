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
