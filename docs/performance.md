# Discovery cost and reproducibility

Use the [advanced guide](advanced.md) to choose settings for an analysis.
To measure their cost, follow the [developer setup](development.md) and
run these commands from the Libretto checkout.

```sh
python benchmarks/benchmark.py --repeats 7
python benchmarks/profile_discovery.py
NUMBA_NRT_STATS=1 python benchmarks/profile_discovery.py
python -m pytest -q
```

The [benchmark](../benchmarks/benchmark.py) starts with an empty private
Numba cache, then compares warm discoveries at one, two and four workers.
Its default SBS96 problem has 128 specimens, 1,000 mutations per specimen,
a fixed rank of four, eight replicates and 100 sweeps. Seeds are 73 for
data generation and 903 for discovery. The generating signatures form the
catalog. Even at a fixed rank the benchmark includes consensus, matching,
channel prediction and sparse KL refitting.

## Estimating work

Discovery defaults to four starts per bootstrap above rank one, followed
by up to four restarts per retained draw. The default benchmark therefore
runs 32 initial optimizations and up to 32 restarts. In a larger analysis,
160 draws and 150 survivors with two medoids require 640 initial
optimizations and 300 restarts at that rank. Rank one pools counts directly.
Each worker can regenerate the same bootstrap during restarts using its
original stream.

The [historical support timings](support.md#measurements-on-17-december-2026)
and early optimization timings below predate integrated catalog analysis
and used one start without medoid restarts. To use that start budget in
the current workflow, pass `starts=1, max_medoids=0` to `discover`.

Discovery scores one matched full consensus per rank. Distinct
ranks with the same panel share the same prediction scores within the
pass. The cache belongs to that population, catalog and channel seed.
Changing the pass creates a fresh scorer. Each distinct panel requires
100 two-way predictions, up to 200 training fits per specimen. Libretto draws
the permutations once, processes one direction at a time and shares the
training basis across specimens.
Each positive training target uses the same zero-penalty KL solver as a
fixed-panel fit. For multiple references, 30 EM updates seed a constrained
Newton solve. Its stopping criterion bounds the remaining objective gap.
The final named exposures require a separate sparse KL refit.

## Reuse within a fit

Each initial or cleaned population prepares its bootstrap probabilities
once. Replicates have independent random streams and private matrix and
row workspaces. The two embedding passes and the profile update reuse
those buffers across sweeps. Division still uses each original denominator.
A failed check stops the sweep before the ratios enter another product.

The row solver accumulates pairs of curvature contributions in observation
order, then handles an odd final observation. It combines Cholesky
factorization with forward substitution and measures predictor changes
during gain evaluation. A rejected step recomputes its predictor. The
relative objective tolerance remains 10⁻⁸. Damping, small-shift series,
backtracking and stopping tests retain their numerical safeguards.

[Projection](support.md) still solves each NNLS problem and checks support.
Ordinary multi-profile solutions can share matrix products across specimens.
Ambiguous cases retain individual checks and exact refinement when needed.

Integral counts use vectorized sums when every partial sum is bounded by
2⁵³. Larger integers retain exact totals and fractional burdens use
accurate summation. The Gini screen keeps stable tie order and sequential
prefix sums. Dependency versions are cached per process and copied into
each analysis record.

## Worker scheduling

With one worker the calling thread fits each replicate directly. With
multiple workers the pool can run the current and next rank together.
The coordinator consumes replicates, failures and summaries in order.
This can retain one extra rank of fit results. Some later work can start
before an earlier failure is observed. Shutdown cancels queued work and
waits for running tasks.

The coordinator can summarize one rank while workers fit the next.
After the pool shuts down, the calling thread matches all consensus profiles,
scores the panels, selects the rank and refits the specimens. The
`workers` setting controls concurrency for replicate fits and restarts
only. Libretto limits BLAS to one thread during discovery.

## Compilation and profiling

Keep Libretto helpers and constants used by cached Numba kernels in the
same source file as the caller, or pass values explicitly. A change in a
different file can leave the compiled caller stale on restart.
The [cache test](../tests/test_numba_cache.py) checks direct imported
dependencies of the compiled functions. It cannot detect every indirect
dependency. Use a fresh cache when comparing compilers or environments.

The [profiler](../benchmarks/profile_discovery.py) times optimization,
projection, matching, panel prediction and refitting. Calls can overlap
or include other timed calls, so their durations need not sum to elapsed time.

Earlier measurements reported 26 Numba allocation events for 100 sweeps
at each of 32 specimens × rank 2,
128 × 4 and 250 × 12, down from 2,646 before workspace reuse. These counts
include the kernel call boundary. Peak memory requires a separate measurement.
In the earlier one-worker example, eight optimizations took 98.5 ms
and nine projections took 8.9 ms in total. All 1,152 specimen solves passed
the nine batch checks. These are instrumented warm medians on macOS arm64,
Python 3.12.2, NumPy 2.5.5, SciPy 1.18.1 and Numba 0.68.1.

## Replicate memory during discovery

Every replicate still computes its original-scale projection and support
checks. In compact mode workers return the profiles, error totals, iteration
and convergence evidence, start and restart scores and warnings. Above
rank one, the initial winners also retain embeddings when restarts are
enabled. The coordinator freezes the chosen restart sources until all
survivors finish. With `detail=True`, the full winning fits and their
per-specimen errors remain available. Rank records and diagnostics share
read-only evidence arrays.

For a 96-channel, 100-specimen run at ranks 1–8 with 160 replicates and
four starts, the compact `diagnostics.json` fell from 5.21 MB in 0.4.16 to
0.87 MB in 0.4.17. The two-iteration cap in this storage check was for
measuring the record size. The selected rank and numerical results agreed
exactly after reload. The [earlier storage measurements](storage-measurements.md)
describe the predecessor programs.

This historical comparison predates the scheduling changes. It used a
warm Numba cache and one worker. Counts were `np.random.default_rng(73).integers(1, 99, (96, n))`
with discovery seed 1, fixed rank 12, 20 replicates and a two-iteration
cap. To measure the change before adoption, a wrapper retained just the
compact fields at worker return. Each variant ran three times in separate
processes with alternating order. The table gives median peak process RSS,
including imports, measured with `resource.getrusage`.

| Specimens | Holding full fits, MiB | Compact return, MiB | Reduction |
|---:|---:|---:|---:|
| 250 | 170.1 | 168.7 | 0.8% |
| 2,000 | 218.3 | 205.5 | 5.9% |

At 250 specimens the arrays arriving at rank summarization fell from
2,000,760 to 224,320 bytes. The small change in total process memory at
that size is sensitive to run-to-run variation. At 2,000 specimens the
median saving grew to 12.8 MiB. The same compact return applies at both
sizes. Isolated prepared fits without a separate target also reuse their
matrix, burdens and fingerprint.

## Profile distances

With R retained fits at rank K, comparing all profiles requires a dense
(RK) × (RK) array. Libretto reuses the Gram matrix for cosine distances,
copying its diagonal before normalizing up to 128 rows at a time.
Restart selection and final alignment each compute their own distances
because a restart can replace a profile.

For 160 fits at K = 20, the isolated peak allocation fell from 234 to
91 MiB. In a separate four-worker discovery comparison with 24 specimens
and a two-iteration cap, peak process memory fell from 417 to 267 MiB.
The Ward cuts, restart medoids, Hungarian groups and final profiles
agreed exactly. These are single comparisons on arm64 macOS. Peak memory
also depends on the numerical libraries, compilation and concurrent fits.

## Decision checks

The [optimizer tests](../tests/test_optimizer.py) check sweep arithmetic,
odd tails and values immediately around the stopping boundary. The
[projection tests](../tests/test_batch_projection.py) use a rational
support oracle. The [scheduling tests](../tests/test_scheduling.py)
exercise worker agreement, bounded lookahead and the order of failures.
The [discovery tests](../tests/test_discovery.py) check population
preparation, fingerprints and screening order.
