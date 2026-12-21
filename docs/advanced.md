# Advanced usage and the Python API

[Quick start](../README.md#quick-start) · [File reference](files.md) · [Methods](../how-libretto-works.md) · [Development](development.md)

Use this guide to choose settings, inspect competing ranks or work with
Libretto from Python. The examples use the files in the Libretto checkout.
Run the Python blocks in order from that directory.

## Choose an entry point

| Task | Python call | CLI command |
| --- | --- | --- |
| Learn profiles, match them and estimate named exposures | `li.analyze(X, catalog=C)` | `analyze` |
| Include a screen and possible second pass | `li.analyze(X, catalog=C, screen=True)` | `analyze --screen` |
| Propose exclusions using original-scale de novo exposures | `li.screen(X, H)` | `screen` |
| Match existing profiles to references | `li.match(W, C)` | `match` |
| Estimate exposures using a chosen set of names | `li.refit(X, C, panel=names)` | `refit` with a saved `--match` directory |
| Optimize one prepared matrix | `li.fit(Y, rank, X=X)` | `fit` |
| Inspect discovery settings | `li.defaults()` | `defaults` |

Here X is the original count matrix, Y is a prepared matrix and C is
the catalog. W contains learned profiles and H contains their exposures.
Use `li.reconstruct` to inspect fitted counts after refitting. Each CLI
analysis takes `--output-dir` and a new directory name.

## Run a cohort in Python

The following reproduces the [command-line example](../README.md#quick-start).
The settings file limits the work for this demonstration. The explicit
rank limit lets you compare two candidate ranks. The example tables
already have their channels in the same order. For other tables,
[check the labels](#keep-matrix-identities-intact) before running discovery.

```python
import json
from pathlib import Path
import libretto as li

counts = li.read_matrix("examples/counts.tsv", numeric="counts")
catalog = li.read_matrix("examples/catalog.tsv")
settings = json.loads(Path("examples/short.json").read_text())
settings["max_rank"] = 2

cohort = li.analyze(counts, catalog=catalog, seed=17, screen=True,
                    workers=2, detail=True, **settings)
result = cohort.final
print(result.pass_name, result.rank, result.panel)
print(result.specimens, result.positions)
print(cohort.diagnostics.screen.outcome)
print(cohort.warnings)
```

Expect the initial pass, rank 1, panel `('A', 'B')` and no screen
proposals. Omit `screen=True` for a single pass. In both cases,
`cohort.final` is the selected result. It contains `.W`, `.H`, `.match`
and `.refit`. Without screening, `cohort.diagnostics.screen` is `None`.

### Keep matrix identities intact

`li.analyze` accepts `li.Matrix` and two-dimensional numeric arrays.
Counts have specimen columns. The catalog has reference columns. The
CLI aligns the rows by channel label. In Python, insert this check just
after reading the two matrices if their channel order may differ.

```python
if counts.row_named != catalog.row_named:
    raise ValueError("Use channel labels on both matrices or neither")
if counts.row_named and counts.rows != catalog.rows:
    if set(counts.rows) != set(catalog.rows):
        raise ValueError("Different channel sets")
    order = [catalog.rows.index(label) for label in counts.rows]
    catalog = li.Matrix(catalog.values[order], counts.rows,
                        catalog.cols if catalog.col_named else None,
                        positions=catalog.positions, channel_system=catalog.channel_system)
```

For a DataFrame, build `li.Matrix(df.to_numpy(), rows=df.index, cols=df.columns)`.
Use the optional keyword `positions=` to preserve original specimen
positions in a subset. Supply distinct, increasing nonnegative integers
for discovery. Preserve the labels even if they look numeric. See
[typed identifiers and sidecars](files.md#optional-metadata).

## Configure discovery

Start with `libretto defaults` or `li.defaults()`. Pass just the settings
you want to change to `analyze`. The CLI accepts
a JSON object through `--settings` and applies explicit flags last. Use
underscores in JSON and Python and hyphens in CLI flags.

To validate a complete set of proposed settings before fitting, use

```python
proposed = dict(li.defaults(), **settings)
checked = li.validate_settings(proposed, n_samples=counts.shape[1],
                               n_channels=counts.shape[0])
print(checked.min_rank, checked.max_rank, checked.replicates)
```

This checks the settings against the matrix dimensions. Discovery also
checks the actual counts and catalog. Each pass stores its resolved
settings in `result.settings`.

### Rank limits and replication

| Setting | Default | Decision |
| --- | --- | --- |
| `min_rank`, `max_rank` | 1, 20 | Try each integer in the range, capped by the number of specimens in that pass. Setting both to the same feasible K fixes the rank. |
| `replicates` | 160 | Number of replicate fits at each rank. More replicates provide more evidence about agreement. |
| `starts` | 4 | Number of initial fits competing on the same replicate above rank one. |
| `filter_multiplier` | 5 | Reject initial winners whose reconstruction error exceeds the median by more than this many unscaled median absolute deviations. |
| `max_medoids` | 4 | Maximum number of representative fits used to restart each surviving replicate. Zero disables restarts. One uses the overall medoid. |

Rank one pools the prepared counts directly. Above rank one, the best
initial objective wins each replicate. Filtering uses its error on the
original counts. The retained winners supply restart candidates. A restart
replaces the original fit only if it improves the objective. Libretto
aligns profiles across the retained fits, averages them and projects the
original counts onto the consensus by nonnegative least squares (NNLS).

A fixed rank still goes through consensus, matching and refitting.
To study a single fit without these stages, use
[`fit`](#fit-one-prepared-matrix).

### Sampling, scaling and convergence

| Setting | Default | Effect |
| --- | --- | --- |
| `bootstrap` | `True` | Resample mutations within each specimen at its observed depth. The specimen list stays fixed. |
| `normalize` | `False` | If enabled, divide each positive column by its total after resampling. |
| `burden_multiplier` | 10 | Scale the whole prepared matrix to an average column total of 10 times the channel count. Use `None`, JSON `null` or `--burden-multiplier none` to disable this step. |
| `embedding_dimension` | `None` | Use the candidate rank as the dimension of the signature and specimen vectors. A fixed positive dimension changes the model. |
| `min_iter`, `max_iter` | 2,000 and 20,000 | Earliest convergence eligibility and maximum number of sweeps for an iterative fit. |
| `check_interval`, `tolerance` | 10 and 10⁻⁸ | Check the objective change and the embedding solver's convergence at scheduled sweeps. |

Bootstrap sampling happens **before** normalization and scaling. Fractional
burdens round to the nearest integer with ties to even. Passing proportions
that sum to one can therefore give just one sampled mutation per specimen.
For extreme counts, check the [sampling limits](numerics.md#extreme-burdens).

With `--no-bootstrap --normalize --burden-multiplier none`, Libretto
normalizes the original positive columns and skips common scaling. This
changes the influence of the prior. Report these choices alongside the
results. The [worked fitting example](../how-libretto-works.md) explains
the effect on internal activities and the original-scale projection.

### Run controls

- `seed` sets discovery draws. If omitted, Libretto generates and records
  an unsigned 64-bit seed. Change this seed to assess discovery variability.
- `screen` defaults to false. Enable it to test for influential specimens.
- `workers` defaults to one. Multiple workers can fit replicates concurrently.
  Matching and scoring follow the replicate work. See [performance](performance.md)
  before increasing worker counts.
- `detail=True` or `--retain-fits` keeps every replicate winner, including
  those excluded by filtering. Use `--details` for extra progress messages.
  `--no-diagnostics` omits the CLI run report. The native scientific
  diagnostics remain in the saved analysis.

## How Libretto selects signatures

**K** counts learned profiles. **The panel** is the union of the named
references used in the profile matches at a given K. **A specimen's active
signatures** are the names with positive estimates after its own refit.
These three counts can all differ.

| Decision | Objective or selection rule | Relevant settings |
| --- | --- | --- |
| Match each learned profile | Minimize forward Kullback–Leibler (KL) divergence plus a charge per positive reference weight. | `match_penalty=0.01`, `match_cleanup=False` |
| Refit each specimen for each distinct panel | Minimize forward KL plus a charge per active reference in that specimen. | `refit_penalty=0.001` |
| Choose K | Minimize the burden-weighted mean refit objective plus a charge per eligible reference. | `panel_penalty=0.003` |

**The numerical solver is shared.** For a mixture of multiple references,
30 expectation–maximization (EM) updates initialize the weights. Libretto
sets weights below 1% to zero at this point. Constrained Newton steps
refine the solution and can bring those references back. A one-reference
mixture has weight one. A fit must
meet the objective gap bound of 10⁻⁸ nats per unit target mass. The
[specification](../libretto-clean-room-specification.md#sparse-kl-matching-and-refitting)
details the subset search. This bound measures numerical accuracy. It
cannot tell you which biological process generated a mutation.

**Why two charges affect K.** A reference active in one low-burden
specimen adds little to the weighted refit loss. Making that reference
eligible still costs 0.003 for the cohort, even if every refit assigns
it zero. If K = 2 and K = 3 have mean losses of 0.012 and 0.010 and offer
four and five names, their total scores are 0.024 and 0.025. K = 2 wins.
The matching penalty influences which references enter a panel. It does
not appear again in the score.

Libretto matches once at each K. Ranks with the same eligible names
share a refit and tie exactly. Ties favor the lowest K. Libretto returns
the winning match and refit directly. A cleaned pass repeats the search
on its own specimens. All scores use the observed channels and specimens,
so estimating generalization requires independent data.
See the [scoring formula](../libretto-clean-room-specification.md#fully-penalized-score).

**Matching cleanup and cohort screening are different.** Matching cleanup
can remove weak, diffuse reference contributions from a profile and
re-estimate the remaining mixture once without a penalty. This optional
SBS96 filter defaults to off. If the
remaining references cannot explain the profile, its column in `matched.B`
is zero and Libretto warns that the profile is unresolved. Matching fails
if no reference survives across all profiles. Enable cleanup with
`--match-cleanup` during analysis or `--cleanup` during standalone
matching. It never cleans a specimen refit. Cohort screening
instead decides which specimens enter a second discovery pass.

## Inspect a run

The Python results are read-only records. In a cohort, use
`cohort.diagnostics.methods` for the whole workflow and
`result.diagnostics.methods` for the final discovery pass. Only the
stages used by that operation appear.

| Field | What the recorded method means |
| --- | --- |
| `rank_one` | `pooled` combines prepared counts across specimens into one profile. |
| `fit` | `cornet` learns profiles and activities jointly, allowing signatures to co-occur. Discovery uses it above rank one. |
| `projection` | The NNLS solver estimates de novo exposures on the original count scale. The description records how it handles [near-zero estimates](support.md). |
| `match`, `refit` | `sparse_kl` charges for each active reference. Matching explains a learned profile. Refitting explains an observed specimen. |
| `selection` | `fully_penalized` selects the smallest score across candidate panels, breaking ties by lower rank. |
| `screen` | `gini` tests whether a few specimens account for a disproportionate share of a component. |

Compare the tested ranks and inspect the recorded selection method.

```python
for candidate, loss in zip(result.ranks, result.selection.scores, strict=True):
    print(candidate.rank, candidate.panel, round(loss, 3),
          candidate.retained_converged, len(candidate.retained))
print(result.selection.boundary, result.selection.specimen_limit)
print(result.diagnostics.methods.selection)
```

For the bundled example both scores are about 0.008. The mean refit
objective is about 0.002 and the two eligible names cost 0.006.
`result.selection.refit_loss`, `panel_cost` and `scores` follow the order
of `result.ranks`. Inspect `candidate.refit_objectives` for specimen-level
values. The first tested rank may be above one.

1. **Check convergence.** An iteration cap leaves a fit eligible. Inspect
   the selected rank's retained winners and the warnings for that pass.
   If the cap is influential, repeat with a higher cap. With detailed
   records, compare `candidate.fits[i].initial_objective` and
   `last_checked_objective` for iterative fits. A final objective evaluation
   between scheduled checks does not establish convergence.
2. **Check the search limits.** An upper boundary can mean that a wider
   grid is informative. If `specimen_limit` is true, the specimen count
   already caps the search. A lower boundary is flagged when the minimum
   tested rank is above one. A fixed rank receives no boundary flag.
3. **Check stability.** Examine `candidate.retained_fraction`,
   `candidate.silhouettes` and `candidate.min_silhouette`. With one
   retained replicate, unit silhouettes are a convention. They provide
   no evidence of agreement. Compare the [aligned profiles and exposures
   across runs](../how-libretto-works.md#how-to-compare-two-discoveries).
   The helper `li.assignment(cost)` finds a minimum-cost one-to-one row
   assignment to columns, using the lexicographically first column
   sequence on ties. Supply a finite cost matrix with at least as many
   columns as rows.
4. **Inspect restarts.** Compare `candidate.restart_medoids` and each
   entry in `candidate.replicates`. The initial winner's `screen_error`
   determines retention. The final winner's `total_error` may differ.
   `start_objectives`, `restart_objectives` and `restart_from` show how
   the winner was chosen.

### Screen specimens

The screen divides each de novo contribution by the specimen's observed
burden. For a component whose initial Gini exceeds 0.65, it tests removing
the highest relative contributor. Each accepted step must reduce the
Gini by more than 0.05. The per-component limit is `round(0.2 * N)` for
N specimens. The analysis combines proposals across components
and removes them only if at least two specimens would survive.

```python
review = li.screen(counts, cohort.initial.H)
print(review.proposed)
print(cohort.proposed, cohort.removed)
print(cohort.diagnostics.screen.outcome)
```

Standalone `screen` only reports proposals. The equivalent CLI command
uses the original-scale exposure table from the README quick start.

```sh
libretto screen --counts examples/counts.tsv \
    --exposures discovery/initial_exposures.tsv --output-dir screen-review
```

With `screen=True`, the screen runs once. When removals are accepted, `cohort.cleaned`
contains a fresh discovery on the survivors. Its specimen labels and
original positions identify the remaining columns. Use `cohort.initial`
for estimates on the original population. If the second pass fails,
analysis fails.

## Match and refit in Python

The analysis already has the winning match and refit. To inspect them
for the original specimens, use the initial pass. Standalone `li.match`
and `li.refit` accept external profiles and new specimens respectively.

```python
matched = cohort.initial.match
refit = cohort.initial.refit
prediction = li.reconstruct(counts, catalog, refit)
print(matched.panel, matched.B)
print(refit.E.round(1), refit.fractions.round(3))
print(prediction.fitted, prediction.cosine)
```

- `matched.raw_B` and `matched.B` give the mixtures before and after
  matching cleanup. Multiplying them by de novo exposures would tie each
  specimen to the same profile mixtures. The separate refit estimates
  each specimen's weights from its observed counts.
- Use `panel=("A",)` to specify known names or omit `panel` to offer the
  full catalog. The subset search can take exponential time in the worst
  case. Every occupied channel needs support. A zero-burden specimen
  receives zero exposures and a warning.
- The standalone functions take a positive `penalty=` argument
  (`--penalty` on the CLI). The defaults match those used in `analyze`,
  which returns the same penalized refit it used to score the winning K.
- `prediction.fitted` is specimen × channel. `prediction.probabilities`
  has an additional reference axis. At zero predicted channel mass it uses
  the specimen's fitted fractions. Cosine similarity is undefined for a
  zero-burden specimen.

To reconstruct one specimen, pass `specimen=counts.cols[0]` to
`li.reconstruct` with the complete original matrices. This keeps a leading
axis of length one and limits the probability array to that specimen.

## Save, reload and verify

```python
path = li.save(cohort, "python-discovery")
restored = li.load(path)
checks = li.verify_analysis(counts, analysis=restored)
print(checks.initial.scope, checks.initial.checked)
print(restored.final.diagnostics.producer)
```

Choose an unused path. Verification checks the input and recorded
decisions, including matrix identities, ranks and screen evidence.
The example returns full coverage and checks X, W and H. Independently
reproducing named exposures also requires the original catalog.

To check one result, use `li.verify(counts, analysis=result)`.
For a two-pass cohort select `pass_name="initial"` or
`pass_name="cleaned"` when calling `verify`. Alternatively supply
`W`, optionally `H`, and `diagnostics=li.load_diagnostics(path_to_json)`.
An explicitly identified survivor subset can verify a cleaned population
with selected scope. See the [file reference](files.md#loading-and-checking-results).

Retain counts, catalog, settings, the seed, supplied draws and software
versions. Different processors or numerical libraries can give different
solutions from the same seed. The experiment ID binds passes within a run. Independent runs
have different IDs even with the same seed. The package version alone
cannot distinguish local edits. For this checkout inspect
`result.diagnostics.methods.selection` and retain the source revision
and any local changes. Use the producing code for results that report a
different method convention.

## Fit one prepared matrix

Use `li.fit(Y, rank, X=...)` to investigate the optimizer. It accepts
a prepared matrix directly. There is no bootstrap, normalization or
common rescaling step. The optimizer still applies its numerical floor.
The optional original-scale target X must have the same shape and
compatible axes. When omitted, the projection uses Y.

```python
single = li.fit(counts, rank=2, seed=17)
print(single.converged, single.iterations)
print(single.W.shape, single.H.shape)
```

Here the example counts themselves serve as Y. The equivalent CLI command
is

```sh
libretto fit --prepared examples/counts.tsv --rank 2 --seed 17 --output-dir isolated
```

Isolated `fit` runs an iterative optimization even at rank one. It
returns internal profiles and activities (`P`, `A`), embeddings (`U`, `V`),
reportable profiles (`W`) and projected exposures (`H`). Its settings
are the five optimizer controls described under [analysis settings](files.md#analysis-settings).

### Control random draws

Omit `draws` for generated draws. To supply your own, use a Python
mapping. An empty mapping is valid. An explicit `None` is invalid.

| Operation | Structure of `draws` |
| --- | --- |
| `fit` | Any of `P`, `U`, `V` for initialization. |
| `analyze` | `{"initial": {"fits": {(rank, replicate): draw_dict}}}` with integer keys in the tested range. Replicate indices start at zero. |
| `analyze` with screening | Add a `"cleaned"` mapping of the same form only if a second pass will run. |

Above rank one, supplied initialization arrays affect the first start.
Use shape channels × rank for P, rank × embedding dimension for U and
specimens × embedding dimension for V. Discovery can also accept
`"bootstrap"` in the replicate dictionary when resampling is enabled.
Use whole counts with the required per-specimen totals and no mass on
previously empty cells. Pooled rank one accepts only the bootstrap draw.
The diagnostics record which inputs were supplied. Keep the arrays
themselves for replay. See [random streams and draw order](../libretto-clean-room-specification.md#random-streams-and-draw-order).
