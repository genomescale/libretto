# Numerical checks and timing

The [clean-room specification](../libretto-clean-room-specification.md) supplies the equations, worked inputs and expected decisions. All checks below run on synthetic data. The first run compiles numerical kernels with Numba. Subsequent processes can reuse its cache.

## Conformance checklist

After installing Libretto and its test dependencies in the active environment, run `python -m pytest -q` from the Libretto checkout.

See the [support checks](support.md), [linkage comparisons](linkage.md)
and [discovery profiling](performance.md). The [historical storage
measurements](storage-measurements.md) cover the earlier format 2 bundles.
The [decision regressions](../tests/test_boundaries.py) cover fractional
trial counts and masked draws. The [verification suite](../tests/test_verification.py)
checks pass selection, screening, population identity and conflicting evidence.

Verification compares a reported reconstruction error to `math.fsum` of
the nonnegative specimen errors. The compiled loop can sum in a different
order. For n specimens the consistency check allows relative error up to
`n * math.ulp(1.0)` and no absolute slack. Filtering still uses the recorded
total. No stability, screening or selection threshold gains this allowance.
Discovery verification checks X and W and, when supplied, H. A complete
population gives full scope with either set of matrices. Supplying only the
survivors for a cleaned pass gives selected scope.

Integral burdens are accumulated exactly. Fractional burdens are summed
with `math.fsum` before rounding to the nearest trial count, ties to even.
Resampling probabilities use the unrounded total. Screening retains the
specified sequential binary64 prefix reduction and reciprocal multiplication.
At burdens of 100, exposures (1, 2, 3, 11, 55) give a Gini just above 0.65.
Changing the reduction to yield exactly 0.65 would change cohort membership.

For the MAD filter, use each initial winner’s `screen_error` before medoid
restarts. The winner’s error can change after filtering. Even medians average the two central values. Only an
overflowing sum requires halving the values before addition. This keeps
the smallest positive values intact. The test stays
`error - median <= multiplier * MAD`. Both MAD and relative filtering
require finite boundaries.

Consensus copies a singleton or an exactly repeated profile as normalized
by the fit. Repeating normalization could create a tiny positive exposure
and change the screen. Mixed groups still use normalized means. Every
consensus gets a fresh projection on the original counts. When a projection
needs power-of-two rescaling, loss of a positive target coordinate or a
positive coefficient stops the calculation.

Gap selection computes reference-minus-observed differences before taking
their mean and population standard deviation. Nonfinite results and a
zero spread across differing stored values are errors. This check cannot
recover distinctions already lost inside a custom distance function.

## Extreme burdens

At extreme burdens, accurate trial totals alone do not guarantee accurate
sampling of rare channels. For 95 counts of 2⁴³ and one count of 1, the
binomial probability of observing the rare channel at least once is about
0.6321. In 20,000 direct NumPy multinomial draws at this depth, the observed
fraction was zero with the rare row last and 0.62965 with it first.
Libretto moves the first maximum to the last sampling position and restores
channel order afterward. The direct experiment does not establish the same
failure in this ordering or a universal burden cutoff.

Before interpreting a study at similar scales, compare rare-channel
frequencies across channel orders and seeds with the binomial prediction.
Check the impact on bootstrap positivity, consensus profiles and matched panels.

## Reference checks

| Specification | Check | Tests |
| --- | --- | --- |
| §1, §10 | A burden of 2⁵³ + 1 reaches the sampler intact. Resampling preserves channel order after the largest probability moves to the end. Normalization and rescaling follow the draw. | [Preparation and extreme scales](../tests/test_optimizer.py) |
| §2 | All six initializers honor the profile floor. Successive projection can repeat columns. NNDSVD fills zeros before testing column totals. | `test_initial_profiles`, `test_repeated_successive_projection_and_blank_singular_value` |
| §§3–4, §8 | The allocation conserves totals in both directions. The moving-embedding sweep accepts 5, 4, 3 and 3 updates, ending at objective −20.579130232958 with the last row unconverged. | `test_allocation_identities_and_profile_recovery`, `test_moving_embeddings_one_sweep`, `test_direction_damping_fallback_and_tiny_proposal`, `test_convergence_boundary` |
| §5, §9, §10 | NNLS distinguishes zero from the positive contribution at a perturbation of 2⁻⁴¹. The cancellation example retains its positive error near 1.68 × 10⁻²⁹. | `test_exact_zero_and_tiny_nnls_support`, `test_kl_cancellation_and_zeros` |
| §5 | The exact upper tail is 1/252. Both probability comparisons and all filter choices use the original sample errors. | [Filter and rank tests](../tests/test_selection.py) |
| §6, reference ties | A tied merge gives ABC and D. Assignment chooses A–C and B–D. Ordered cuts retain both equal-height merges. The cache is checked against direct pairwise distances. | `test_tied_hierarchy_and_alignment_reference`, `test_cached_minima_against_direct_merges`, `test_exact_assignment_and_nontrivial_mst_path`, `test_silhouette_exceptions` |
| §7, §11 | The 50 supplied references recover the initial dispersions and the zero gap for identical profiles. Malformed custom distances stop the calculation at the affected population. All five catalog-free selection rules exercise their fallback ordering. | `test_gap_reference_and_zero_difference_before_reduction`, `test_custom_distance_order_and_failed_population`, `test_selection_fallback_priority_and_adjacent_evidence`, `test_selection_last_resort_and_boundaries` |
| §§5–6 | Hungarian distances compare whole fits. Ward skips tiny branches during restart selection. Final alignment uses the new overall medoid and preserves first-replicate order. | [Medoid tests](../tests/test_medoid.py) |
| §7 | Channel losses agree with direct paired prediction, and rank ties retain the lower rank. | [Prediction tests](../tests/test_prediction.py) |
| §§7–8 | Sparse KL search, cleanup, panel restrictions and saved catalog tables. | [KL tests](../tests/test_kl.py) and [CLI tests](../tests/test_catalog_cli.py) |
| §11 | Replicates 0 and 1 survive. The resulting fixed-rank consensus has profile (9, 7)/16 and error 2.252203763794 after fresh projection. | `test_fixed_rank_experiment` |

The Cornet optimizer uses binary64 arithmetic without fast-math reassociation. A row retains its own stopping decision. Work across replicates uses independent generators and collects results in index order. Average linkage uses each cluster’s smallest member as its tie key. Final alignment minimizes the exact sum of the supplied binary64 costs with a secondary integer encoding of the column sequence. Seeded agreement across different numerical environments can still depend on singular-vector bases, distribution samplers, floating-point reductions and nonunique NNLS solutions.

## Synthetic SBS96 benchmark

Run `python benchmarks/benchmark.py`. The default case generates 128 specimens of 1,000 counts each across 96 channels. It fixes rank 4 and runs eight replicates for 100 iterations each. This short run measures execution cost. A scientific discovery normally needs more iterations and multiple ranks. Channel minimum adds catalog matching and channel prediction. Consistency adds gap references.

The script starts with a private empty Numba cache, measures compilation using Numba events and times the complete first discovery after imports. Each warm measurement is the median of three discoveries. The script checks exact equality of profiles, exposures, errors, support, silhouettes, retained replicates and groups across worker counts. Peak RSS covers the whole process including imports and compilation.

See the [discovery timings and memory measurements](performance.md). They depend on hardware, library builds, dimensions and concurrent load. The script reports its settings and environment in JSON so runs can be compared.
