# SPriBHoS-lab

Research workspace for reproducible experiments with the SPriBHoS primordial-black-hole formation and excision code by Albert Escrivà.

## Scientific integrity
No numerical result is considered reproduced until workflow logs, source revision, configuration and output artifacts are available. No simulation is launched by this bootstrap package.

## Upstream source
The upstream implementation is preserved under `upstream/`. The supplied source identifies the code with A. Escrivà, *Phys. Dark Univ.* 27 (2020) 100466, arXiv:1907.13065.

The upstream manual describes pseudospectral Chebyshev collocation for spatial derivatives and RK4 time integration. It requires Python, NumPy, SciPy and SymPy, and warns that `N_cheb` and `dt0` must be varied together and that the long-wavelength approximation must hold.

## Current status
- [x] Public repository available.
- [x] Main upstream Python files copied into `upstream/`.
- [x] Supporting source files and dependency list present.
- [x] Source audit and checkpoint design documented.
- [x] Syntax-validation workflow added (does not run the solver).
- [ ] Verify CI workflow result.
- [ ] Implement restartable serialization in a separate experimental copy.
- [ ] Validate uninterrupted versus segmented runs.
- [ ] Add segmented GitHub Actions execution and durable checkpoint handling.
- [ ] Run baseline and convergence tests.

## Important
The upstream excision solver is monolithic: `search()` owns both evolution loops and evolving arrays locally. It writes `results.dat` only after the solver returns. That file is a measurement history, **not** a restart checkpoint.
