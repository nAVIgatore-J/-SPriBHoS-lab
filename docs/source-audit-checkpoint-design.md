# Source audit and checkpoint design

## Verified upstream source
The upstream Python files are copied from the public upstream repository into `upstream/`. The supplied ZIP contains the same two principal files by name and reported byte sizes: `SPriBHoS.py` (12,913 bytes) and `SPriBHoS_excision.py` (20,000 bytes). The source attributes the implementation to A. Escrivà, Phys. Dark Univ. 27 (2020) 100466, arXiv:1907.13065.

## Main excision solver defaults
- Equation of state: `w = 1/3`
- `t_initial = 1`
- `dt0 = 10^-3`
- Pre-excision evolution cutoff: `t_final = 80000`
- Post-excision cutoff: `t_max = 10^5`
- Chebyshev resolution: `N_cheb = 1000` (1001 collocation points)
- `Nh = 90`, `rm_N = 10`
- Excision parameters: `subs_boundary = 0.06`, `ddrr = 0.03`
- `Cmaxlimit = 1.2`
- Script invokes `search(2/3)` at module level.

These are upstream defaults, not independently validated optimal settings.

## Control flow and restart implications
1. Construct initial Chebyshev grid and perturbation.
2. Evolve while `t < t_final`.
3. Detect apparent-horizon formation from compaction.
4. When `Cmax > Cmaxlimit`, locate horizon and break from the first loop.
5. Interpolate fields onto an excised grid.
6. Continue while `t < t_max`.
7. Move inner boundary when horizon displacement exceeds `ddrr`.
8. Append horizon time, mass and position to in-memory lists.
9. Write `results.dat` only after `search()` returns.

The original `results.dat` history is not a restart checkpoint. A valid restart must preserve the complete evolving fields, active grid and excision state.

## Minimum restart-state inventory
- schema version, source revision, configuration, dependency versions;
- phase (`pre_excision` / `excision`);
- current time and integration step parameter;
- current grid and differentiation matrix/domain, or exact deterministic reconstruction data;
- all evolving arrays: `R`, `M`, `e`, `U`, `A`, `G`;
- excision grid and boundary state, including `derebc`;
- horizon history, previous horizon position and variables required for the next iteration.

Checkpoints must be atomic (temporary file then rename), checksummed, and accompanied by metadata.

## Validation sequence
1. Serialization round-trip in a fresh process; compare every scalar and array.
2. Compare a short uninterrupted run with an equivalent checkpointed/resumed run.
3. Verify checkpoint cadence does not alter numerical output.
4. Test recovery after deliberate termination after a completed checkpoint.
5. Only then run numerical convergence comparisons. The upstream manual warns that `N_cheb` and `dt0` are coupled.

No numerical simulation is claimed to have been run by this repository bootstrap.
