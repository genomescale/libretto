# Historical two-pass storage measurements

These measurements cover the bundles tested on 17 December 2026.
**Discovery** refers to Libretto's predecessor, before pooled rank-one
fits, repeated starts, medoid restarts and integrated catalog analysis.
**NNLS calibration** refers to the separate catalog program formerly
distributed under the Libretto name. The historical sizes and timings below
apply only to the earlier programs. Libretto now uses sparse KL matching
and refitting. See the [current result layout](files.md#result-directory)
and [compact discovery measurements](performance.md#replicate-memory-during-discovery)
for the integrated workflow.

Both programs used the same four-specimen test cohort. Screening removed
the specimen at offset 1. Each of the two passes tested two ranks with
two replicates each, giving eight observed fit records. Discovery used
the fixture's supplied fits and references. Calibration used the identity
catalog, grid `[0.001]`, cleanup disabled and seed `2⁶³ + 1`. It drew fresh
replicates for rediscovery.

| Bundle | Bytes before | Bytes after | Load before (ms) | Load after (ms) |
|---|---:|---:|---:|---:|
| Discovery | 117,594 | 26,306 | 4.60 | 1.89 |
| Discovery with detailed fits | 165,737 | 57,682 | 7.70 | 4.79 |
| NNLS calibration | 291,518 | 46,647 | 7.57 | 2.27 |

Each byte count includes all regular files in a fresh bundle, including the
manifest, TSV tables and JSON sidecars. Those diagnostics occupy
21,695 bytes for discovery and 43,451 bytes for NNLS calibration. Detailed fits add
numerical arrays and result fields while the replicate decisions stay in
the same place. Calibrating a detailed discovery produced the same size
as calibrating its ordinary counterpart.

The load timings give the median time per call across five batches of
20 calls to each producer's `load(path)`. Each call verified the bundle
and reopened all numerical arrays. The benchmarks used warm local storage
on arm64 macOS with Python 3.12.2 and NumPy 2.5.5. Other verification and
reporting changes landed during measurement.
File sizes and timing ratios are observations of this small example.

In both programs' bundles, enumerating the observed records by
experiment, pass, rank and replicate gave eight distinct keys, each
present once. The calibration tests also reloaded a complete initial
calibration with a separately verified cleaned subset whose original
matrix digest was unavailable. The subset retained its limited
verification scope.
