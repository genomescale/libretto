# Numerical checks and timing

The [clean-room specification](../libretto-clean-room-specification.md) supplies the equations, worked inputs and expected decisions. Use the [advanced guide](advanced.md) to interpret results and the [developer guide](development.md) to set up a test environment. All checks below run on synthetic data. The first run compiles numerical kernels with Numba. Subsequent processes can reuse its cache.

## Conformance checklist

After installing Libretto and its test dependencies in the active environment, run `python -m pytest -q` from the Libretto checkout.

See the [support checks](support.md) and [discovery profiling](performance.md).
The [historical storage
measurements](storage-measurements.md) cover an earlier implementation.
The [decision regressions](../tests/test_boundaries.py) cover fractional
trial counts and masked draws. The [verification suite](../tests/test_verification.py)
checks pass selection, screening, population identity and conflicting evidence.

When the specimen errors are available, verification compares their
`math.fsum` to the reported reconstruction error. This includes every
rank consensus, isolated fits and the winners saved with `detail=True`.
Compact replicate records keep only totals. The compiled loop can sum in a different
order. For n specimens the consistency check allows relative error up to
`n * math.ulp(1.0)` and no absolute slack. Filtering still uses the recorded
total. No screening or selection threshold gains this allowance.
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
`error - median <= multiplier * MAD` and requires a finite boundary.

Consensus copies a singleton or an exactly repeated profile as normalized
by the fit. Repeating normalization could create a tiny positive exposure
and change the screen. Mixed groups still use normalized means. Every
consensus gets a fresh projection on the original counts. When a projection
needs power-of-two rescaling, loss of a positive target coordinate or a
positive coefficient stops the calculation.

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

## Sparse KL and cosine similarity

Matching and refitting penalize each positive catalog weight by 0.01 and
0.001 respectively by default. Training a channel prediction and recomputing
a match after cleanup use the same [KL solver](../src/libretto/_kl.py)
with zero penalty on the specified panel. For multiple references, 30 EM
steps supply an initial point for constrained Newton optimization. Weights
below 0.01 are dropped from the starting point and can re-enter. The solver
rejects an objective gap above 10⁻⁸ nats per unit target mass. A small gap
allows quite different weights when the profiles are similar.

The [KL tests](../tests/test_kl.py) include a three-reference problem
whose optimum follows from the penalty alone. Two disjoint references
give an exact fit for a total cost of 0.02. The only feasible singleton
costs more. This example checks that pruning preserves the best support
independently of the solver's own optimality gap.

In an occupied channel with an extremely small positive reference
probability, the solver multiplies every reference probability in that
channel by the same power of two. This adds a constant to every feasible
log score. Subtracting that constant in log space recovers the original
KL even if the mixture probability would round to zero. Missing support
remains an error. A single feasible reference has weight one.

Reconstruction measures cosine similarity after dividing both spectra
by the observed burden. This avoids overflow or underflow when squaring
counts. A specimen with zero burden has no defined similarity.

## Channel prediction

The [prediction tests](../tests/test_prediction.py) include an analytical
check on the conversion from training fractions to held-out counts.
Suppose the first two reference profiles have training entries
(0.255, 0.245) and (0.098, 0.102). Their training masses are 0.5 and 0.2.
After conditioning on the training channels the profiles become (0.51, 0.49)
and (0.49, 0.51). The observed counts (505, 495) have normalized shape
(0.505, 0.495), an exact mixture with fractions 0.75 and 0.25.

Divide each training contribution by its reference's training mass.
The full-scale exposures are 750 / 0.5 = 1,500 and 250 / 0.2 = 1,250.
If each reference puts its remaining mass on a different held-out channel,
the predictions are 0.5 × 1,500 = 750 and 0.8 × 1,250 = 1,000.
A third reference with zero training mass is ineligible for this direction.
Zero training counts for a specimen give zero predictions. Positive training
counts require support from the panel. The 10⁻⁹ floor applies only when
scoring held-out counts.

## Reference checks

| Specification | Check | Tests |
| --- | --- | --- |
| §1, §10 | A burden of 2⁵³ + 1 reaches the sampler intact. Resampling preserves channel order after the largest probability moves to the end. Normalization and rescaling follow the draw. | [Preparation and extreme scales](../tests/test_optimizer.py) |
| §2 | Random starts draw independent Dirichlet profiles. Random and supplied profiles undergo the same normalization and flooring. | `test_seeded_profile_and_embedding_draws`, `test_supplied_profiles_are_normalized_and_floored` |
| §§3–4, §8 | The allocation conserves totals in both directions. The moving-embedding sweep accepts 5, 4, 3 and 3 updates, ending at objective −20.579130232958 with the last row unconverged. | `test_allocation_identities_and_profile_recovery`, `test_moving_embeddings_one_sweep`, `test_direction_damping_fallback_and_tiny_proposal`, `test_convergence_boundary` |
| §5, §9, §10 | NNLS distinguishes zero from the positive contribution at a perturbation of 2⁻⁴¹. The cancellation example retains its positive error near 1.68 × 10⁻²⁹. | `test_exact_zero_and_tiny_nnls_support`, `test_kl_cancellation_and_zeros` |
| §§5–7 | The one-sided MAD cutoff includes equality. Ties in assignment use the earliest optimal columns. The minimum channel loss wins regardless of the silhouettes. | [Selection tests](../tests/test_selection.py) |
| §§5–6 | Hungarian distances compare whole fits. Ward skips tiny branches during restart selection. Final alignment uses the new overall medoid and preserves first-replicate order. | [Medoid tests](../tests/test_medoid.py) |
| §7 | Channel losses agree with direct paired prediction, and rank ties retain the lower rank. | [Prediction tests](../tests/test_prediction.py) |
| §§7–8 | Sparse KL search, cleanup, panel restrictions and saved catalog tables. | [KL tests](../tests/test_kl.py) and [CLI tests](../tests/test_catalog_cli.py) |
| §11 | Replicates 0 and 1 survive. The fixed-rank consensus has profile (9, 7)/16 and error 2.252203763794 after fresh projection. Both references enter the panel. | [Fixed-rank experiment](../tests/test_discovery.py) |
| §11 | Rank two has lower channel deviance before screening. Both cleaned panels give zero loss, so rank one wins. | [Two-pass experiment](../tests/test_verification.py) |

The Cornet optimizer uses binary64 arithmetic without fast-math reassociation. A row retains its own stopping decision. The separate KL solver permits reassociation and contraction in its compiled dot product. Work across replicates uses independent generators and collects results in index order. Final alignment minimizes the exact sum of the supplied binary64 costs with a secondary integer encoding of the column sequence. Seeded agreement across different numerical environments can still depend on distribution samplers, floating-point reductions and nonunique NNLS solutions.

## Synthetic SBS96 benchmark

Run `python benchmarks/benchmark.py`. The default case generates 128 specimens of 1,000 counts each across 96 channels. It fixes rank 4 and runs eight replicates with four starts each and up to four medoid restarts per retained replicate. Each optimization runs 100 iterations. This short run measures execution cost. A scientific discovery normally needs more iterations and multiple ranks. The four generating signatures serve as the catalog. Each run includes matching, channel prediction at the single candidate rank and sparse KL refitting.

The script starts with a private empty Numba cache, measures compilation using Numba events and times the complete first discovery after imports. Each warm measurement is the median of three discoveries. The script checks exact agreement across worker counts for the profiles, exposures, errors, support, silhouettes, retained replicates, restart medoids, groups, panel, channel losses, matches and named exposures. Peak RSS covers the whole process including imports and compilation.

See the [discovery timings and memory measurements](performance.md). They depend on hardware, library builds, dimensions and concurrent load. The script reports its settings and environment in JSON so runs can be compared.
