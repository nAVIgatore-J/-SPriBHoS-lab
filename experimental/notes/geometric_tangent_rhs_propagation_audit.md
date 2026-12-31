# Geometric tangent RHS propagation audit

This diagnostic re-evaluates the upstream `system_dynamic_RK` formulas for
`Ut`, `Rt`, and `Mt` in 80-digit mpmath arithmetic, using the same
binary64 state, lapse, density, metric factor, and spectral derivative arrays
as the unchanged upstream float64 evaluation.

It then separates three comparisons:

1. Each float64 RHS component against its multiprecision formula evaluation.
2. Multiprecision tangent assembly using the float64 RHS values against
   tangent assembly using multiprecision RHS values.
3. Float64 tangent assembly against multiprecision assembly using the same
   float64 RHS values.

The experiment is diagnostic only. The original (2\times10^{-10})
compatibility reference is not changed and is not a pass criterion. It does
not measure errors already present in the state, initial data, spectral
derivatives, or time evolution. The upstream solver is not modified.
