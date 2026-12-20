# Discovery cost and reproducibility

From the Libretto checkout with its test dependencies installed, run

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
data generation and 903 for discovery. A fixed rank measures fitting and
consensus without rank overlap or gap searches.

The measurements below cover the earlier single-start discovery without
medoid restarts. To time that configuration, pass `starts=1, max_medoids=0`
to `discover`. Current discovery defaults to four starts per bootstrap
above rank one, followed by up to four restarts for each retained draw.
For example, 160 draws and 150 survivors with two medoids require
640 initial optimizations and 300 restarts at that rank. Rank one pools
counts directly. Each worker can regenerate the same bootstrap during
restarts using its original stream.

Catalog discovery scores one matched full consensus per rank. Distinct
ranks with the same panel share the same prediction scores within the
pass. The cache belongs to that population, catalog and channel seed.
Changing the pass creates a fresh scorer. Each distinct panel requires
20 two-way predictions with 300 multiplicative updates per direction.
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
[Linkage](linkage.md) keeps the exact comparison for nearly equal means.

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

For consistency selection the coordinator draws gap references in order. With at least 100 retained
profiles and a built-in distance, it evaluates references itself while
the pool is still fitting the following rank. Once those fits finish, it
uses the same pool with at most twice the worker count in pending references.
The coordinator can therefore use CPU alongside all requested workers.
BLAS is limited to one thread. Smaller pools of profiles, custom metrics
and supplied reference iterators always use serial reference evaluation.

In a four-worker timing control on macOS arm64, a 50-reference cosine
search took 3.0 ms serially and 4.5 ms with forced dispatch at 30 profiles.
At 100 profiles the medians were 12.2 and 6.5 ms, and at 400 profiles
136.6 and 39.3 ms. The threshold leaves a margin for dispatch overhead.
In a synthetic 21-specimen discovery over ranks 11–13 with 20 replicates,
no filtering and a cap of 100 sweeps, the median fell from 356 ms with
serial references to 305 ms with the shared pool. Performance depends
on profile counts, worker availability and hardware.

## Compilation and profiling

Keep Libretto helpers and constants used by cached Numba kernels in the
same source file as the caller, or pass values explicitly. A change in a
different file can leave the compiled caller stale on restart.
The [cache test](../tests/test_numba_cache.py) checks direct imported
dependencies of the compiled functions. It cannot detect every indirect
dependency. Use a fresh cache when comparing compilers or environments.

The [profiler](../benchmarks/profile_discovery.py) reported 26 Numba
allocation events for 100 sweeps at each of 32 specimens × rank 2,
128 × 4 and 250 × 12, down from 2,646 before workspace reuse. These counts
include the kernel call boundary. They measure allocation events, not peak
memory. In the earlier one-worker example, eight optimizations took 98.5 ms
and nine projections took 8.9 ms in total. All 1,152 specimen solves passed
the nine batch checks. These are instrumented warm medians on macOS arm64,
Python 3.12.2, NumPy 2.5.5, SciPy 1.18.1 and Numba 0.68.1.

## Replicate memory during discovery

Every replicate still computes its original-scale projection and support
checks. In compact mode workers return the profiles, errors, iteration
and convergence evidence, start and restart scores and warnings. Above
rank one, the initial winners also retain the embeddings needed to seed
restarts. The coordinator freezes the chosen restart sources until all
survivors finish. With `detail=True`, the full winning fits remain available. Rank records and
diagnostics share read-only evidence arrays.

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

## Decision checks

The [optimizer tests](../tests/test_optimizer.py) check sweep arithmetic,
odd tails and values immediately around the stopping boundary. The
[projection tests](../tests/test_batch_projection.py) use a rational
support oracle. The [scheduling tests](../tests/test_scheduling.py)
exercise worker agreement, bounded lookahead and the order of failures.
The [discovery tests](../tests/test_discovery.py) check population
preparation, fingerprints and screening order.
