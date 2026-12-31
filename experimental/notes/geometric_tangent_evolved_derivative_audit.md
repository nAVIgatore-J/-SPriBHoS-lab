# Geometric tangent evolved derivative audit

This diagnostic evolves the unchanged upstream initial data for 1, 5, and 10
RK4 steps at N_cheb=1024, 2048, and 4096. It reports derivative norms in
boundary bands and the interior, compares derivatives across resolutions on
common physical-coordinate grids, and records RHS finiteness and norms.

The cross-resolution comparison is a convergence diagnostic, not an analytic
truth reference. It does not validate long-time evolution or excision.

The original 2e-10 geometric compatibility reference is reported only and is
not used as a pass criterion. No upstream solver source is modified.

The current diagnostic also evaluates the instantaneous tangent of
\(Q=1+U^2-2M/R\) from the evolved RHS, reports its cancellation condition,
and compares \(\dot Q\) across resolutions in the interior. This remains a
short-time diagnostic and is not a certification of the original
\(2\times10^{-10}\) compatibility threshold.
