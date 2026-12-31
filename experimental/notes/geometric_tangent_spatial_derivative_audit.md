# Geometric tangent spatial derivative audit

## Purpose

This diagnostic tests the Chebyshev differentiation operator against closed-form
derivatives on the analytic Gaussian initial-data slice. It covers the curvature
profile and its first two derivatives, then the initial density, areal-radius,
and velocity profiles. It also compares the unchanged upstream RHS when fed
spectral derivatives versus the corresponding analytic derivatives.

## Scope and limitations

- The analytic references apply to the initial-data construction only.
- The test does not validate derivatives of evolved fields, excision-grid
  interpolation, boundary reconstruction, or time integration.
- The RHS comparison isolates sensitivity to derivative inputs on this initial
  slice; it is not a full evolution error estimate.
- The original 2e-10 compatibility reference is reported only, not used as a
  pass criterion.
- No upstream solver file is modified.
