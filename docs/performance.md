# Reuse in fitting and calibration

These measurements use deterministic synthetic examples on macOS 26.7.3
arm64 with Python 3.12.2, NumPy 2.5.5, SciPy 1.18.1 and Numba 0.68.1.
Timing and peak resident memory depend on concurrent load, process layout
and allocator behavior.

## Current implementation

Each [Intermezzo NNLS solve](https://github.com/genomescale/intermezzo/blob/main/src/intermezzo/numerics.py#L282-L311)
returns both coefficients and checked fitted intensities. Scoring uses these
intensities and their total. Refinement recomputes the intensities.
Intermezzo caches library versions per process and returns a fresh metadata
mapping for each analysis. Nonnegative integral counts use a vectorized reduction
when the largest entry times the channel count is at most 2⁵³. Other
integer totals use exact integer addition and fractional totals use
`math.fsum`.

The following medians compare the implementation at `d5a667c` with these
changes, [reuse across calibration cutoffs](calibration.md) and the
bootstrap storage changes below. The two versions ran in alternating
order with one native thread and the same Cornetto build (`98c404e`).
There were six warm runs per version, except for two at the usual
stopping settings. Times exclude input generation and panel preparation.

| Synthetic workload | Earlier ms | Updated ms |
| --- | ---: | ---: |
| Fit six specimens against 101 references | 627 | 561 |
| Match four profiles | 305 | 266 |
| Refit on eight references, no draws | 7.62 | 4.97 |
| Refit with 100 draws per specimen, summaries | 375 | 314 |
| Refit with 100 draws per specimen, retained draws | 379 | 319 |
| Calibrate over 15 cutoffs, ten discovery sweeps | 340 | 211 |
| Calibrate over 15 cutoffs, usual stopping settings | 4,960 | 4,681 |

The fixed-cutoff inputs come from [the SBS96 generator](../benchmarks/benchmark.py).
Both calibrations used the [grid example](../benchmarks/reuse.py) with 12
specimens, 12 references, rank four and two replicates. The longer case
omitted the ten-iteration cap for both observed and simulated discoveries.
The short grid needed 182 sparse searches instead of 324, with the same
22 simulations. The longer grid needed 208 instead of 336, with the same
23 simulations. Each comparison checked all returned fields, simulated
counts, fitted burden ranges and child seeds in a separate verification run.
The [cutoff tests](../tests/test_cutoff_reuse.py) cover equalities and
adjacent representable values.

Bootstrap interval arrays are allocated once in their final shapes.
Libretto copies any requested draws into their final positions before
partitioning the per-specimen buffers in place. It then marks the
completed arrays read-only. With 256 SBS96 specimens, 101 references,
the first two references offered and four draws per specimen, median
peak resident memory fell from 253 to 173 MiB. These were two fresh
processes per version. Interval shapes, dtypes and bytes matched.

The remaining comparisons document earlier experiments that led to the
current design. In particular, the first-cutoff experiment below tests
sharing fits between two searches. The current implementation only
reuses results within one search.

## Repeating the comparisons

Run from the shared workspace root on macOS or Linux. The bootstrap cases
require Libretto alone. Calibration also requires Cornetto.

```sh
for item in single two duplicate high; do
    .venv/bin/python libretto/benchmarks/reuse.py "$item"
    .venv/bin/python libretto/benchmarks/reuse.py "$item" --reuse
    .venv/bin/python libretto/benchmarks/reuse.py "$item" --retain
    .venv/bin/python libretto/benchmarks/reuse.py "$item" --retain --reuse
done
for item in short grid; do
    .venv/bin/python libretto/benchmarks/reuse.py "$item"
    .venv/bin/python libretto/benchmarks/reuse.py "$item" --reuse
done
.venv/bin/python libretto/benchmarks/benchmark.py
```

Each [comparison](../benchmarks/reuse.py) runs in a fresh process. After
one warm-up it reports the median of five runs and process peak RSS in MiB,
including setup and warm-up. The script then profiles the helpers in a
separate run. It compares every result field with the alternate execution,
including warnings, support, decisions and any retained draws. For
calibration it also compares the sequence of simulated matrices, child
seeds and fitted burden ranges. The instrumentation and the second result
are outside the timed interval and memory reading.

## Assignment buffers for restricted panels

The [benchmark input generator](../benchmarks/benchmark.py) uses seed 1729
for a 96 × 101 catalog and six specimens. Matching offers eight references.
With the default refit seed 1 and 100 draws, one process alternated the full
buffer and panel-sized calculations after warm-up. The table gives medians
of five refits on the build above. Setup and bundle I/O were outside the
timed region.

| Measurement | Full working array | Offered columns |
| --- | ---: | ---: |
| Temporary assignments per specimen | 7.40 MiB | 0.59 MiB |
| Summary time | 437.4 ms | 379.8 ms |
| Retained time | 437.7 ms | 389.9 ms |

The buffer size is `100 × 96 × columns × 8` bytes. Process peak memory also
includes the final full-axis arrays and temporary partitioning. Selections,
exposures, frequencies, bounds and retained arrays agreed exactly in the
comparison. Reconstruction and fractions use their original denominators,
including the catalog-order reduction for zero-intensity rows. Only the
assignment work is restricted. Choosing a smaller panel to save memory can
change the scientific result.

## Repeated bootstrap spectra

**Keep bounded reuse.** Each specimen's first 16 distinct, valid draw
spectra are indexed by their exact integer bytes. A hit copies the computed
values from that draw's existing position and reissues any nonunique
support warning at the current position. Every spectrum is sampled in
order and contributes its own weight. The index is discarded between
specimens. For SBS96 the count keys occupy at most 12 KiB, plus dictionary
and alternative-support metadata. The index adds no assignment matrices.

These earlier comparisons predate the assignment buffer change.
For these cases `--reuse` measures the production limit of 16. The control
sets the internal limit to zero, still constructing the lookup key. It
therefore isolates the cost and benefit of retaining entries. Each cell
below shows the control followed by bounded reuse. Target fits include
the observed specimen.

| Input, 100 draws per specimen | Target fits | Summary ms | Peak MiB | Retain ms | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `[1, 0]`, identity basis | 101 → 2 | 10.77 → 2.69 | 97.5 → 96.8 | 10.75 → 2.86 | 97.9 → 96.2 |
| `[1, 1]`, identity basis | 101 → 4 | 12.48 → 3.07 | 96.5 → 96.8 | 12.78 → 3.21 | 96.7 → 97.2 |
| `[1, 0]`, duplicate references | 101 → 2 | 14.67 → 3.62 | 96.5 → 97.5 | 15.14 → 3.87 | 97.7 → 97.1 |
| Six SBS96 specimens, 1,000–8,000 counts | 606 → 606 | 386 → 378 | 215 → 208 | 386 → 391 | 273 → 279 |

Only the duplicate-reference case triggered exact support refinement,
101 times in the control and twice with reuse, for both retention modes.
The high-burden case had no repeats. Its time difference was small and
changed sign between summary and retained runs. Memory is dominated by
the assignment arrays in that case. In the separate
[single-run benchmark](../benchmarks/benchmark.py), the same SBS96 refits
took 0.374 s with 151 MiB peak RSS for summaries and 0.378 s with 196 MiB
for retained draws, of which 46.7 MiB were raw draw arrays.

## Calibration

**Reuse the observed identities and provenance.** A calibration pass
collected Libretto provenance once and computed three fingerprints for
counts, profiles and catalog in both workloads. The short example used
`X = [[6, 2], [2, 6]]`, an identity catalog, a single rank-one fit with
two optimizer iterations and cutoffs `[.0001, .001, .01]`. Its three
matches, one matching-panel trainer fit and three refits no longer collect
seven separate copies of Libretto provenance. Simulated populations still
require fresh discovery and evidence.

The larger example used 12 SBS96 references and 12 specimens of 3,000
counts, two replicates at rank four with ten iterations, and all 15 default
cutoffs. Both cases used discovery seed 0, calibration seed 3, and disabled
cleanup. In the larger production run, target fits occupied about 246 ms
of the 266 ms in fitting helpers. The remaining 20 ms includes validation,
assembly and diagnostics. That leaves little scope for a separate reporting
path and would require maintaining another version of the same evidence.

**Defer caching the first refit.** In calibration the ordinary benchmark
uses production behavior. Here `--reuse` instead runs an experiment that
holds the trainer coefficients and warnings of each distinct matching
candidate until the winner is known. It reuses one trainer fit at the same
first refit cutoff and panel order. It still generates all simulations and
rediscoveries. The column of retained bytes counts coefficients alone.

| Grid | Distinct matching panels | Simulations in each run | Extra retained bytes | Ordinary ms / peak MiB | Reuse ms / peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three cutoffs | 1 | 4 | 32 | 26.9 / 168 | 27.4 / 169 |
| Fifteen cutoffs | 7 | 22 | 8,064 | 464 / 174 | 452 / 174 |

Running the variants in reverse order gave 27.0 and 25.8 ms on the small
case, 436 and 429 ms on the larger one. Neither case triggered Libretto
support refinement. The reference run and experimental run produced
identical results. One avoided trainer fit was a small share of elapsed
time compared with variation between runs. Keeping coefficient matrices
for every matching candidate would scale with the product of panel count,
catalog width and training population, so the production search releases
those matrices after scoring.
