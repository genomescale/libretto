# Advanced usage and the Python API

[Quick start](../README.md#quick-start) · [File reference](files.md) · [Methods](../how-libretto-works.md) · [Development](development.md)

Use this guide to choose settings, inspect competing ranks or work with
Libretto from Python. The examples use the files in the Libretto checkout.
Run the Python blocks in order from that directory.

## Choose an entry point

| Task | Python call | CLI command |
| --- | --- | --- |
| Learn profiles and refit all specimens in one pass | `li.discover(X, catalog=C)` | `discover` |
| Include a screen and possible second pass | `li.discover_cohort(X, catalog=C)` | `cohort` |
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

cohort = li.discover_cohort(counts, catalog=catalog, seed=17,
                            workers=2, detail=True, **settings)
result = cohort.final
print(result.pass_name, result.rank, result.panel)
print(result.specimens, result.positions)
print(cohort.diagnostics.screen.outcome)
print(cohort.warnings)
```

Expect the initial pass, rank 1, panel `('A', 'B')` and no screen
proposals. For a single pass without screening, call `li.discover` with
the same arguments. It returns the discovery result directly, so use
`result.rank` and `result.refit` on that object.

### Keep matrix identities intact

Both functions accept `li.Matrix` and two-dimensional numeric arrays.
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
you want to change to `discover` or `discover_cohort`. The CLI accepts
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

A fixed rank still goes through consensus, matching, channel prediction
and refitting. To study a single fit without these stages, use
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
  an unsigned 64-bit seed. `channel_seed` independently fixes the channel
  partitions and defaults to zero. To assess discovery variability, change
  `seed` and hold `channel_seed` fixed. To assess sensitivity to the splits,
  change only `channel_seed`.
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
| Match each learned profile | Minimize forward Kullback–Leibler (KL) divergence plus a charge for each positive reference weight. | `match_penalty=0.01`, `match_cleanup=None` |
| Choose K | Fit temporary exposures on half the channels and minimize prediction loss on the other half. | `channel_seed=0`, 100 bidirectional partitions |
| Refit each specimen | Minimize forward KL plus a charge for each positive weight on the winning panel. | `refit_penalty=0.001` |

**The numerical solver is shared.** For a mixture of multiple references,
30 expectation–maximization (EM) updates initialize the weights. Libretto
sets weights below 1% to zero at this point. Constrained Newton steps
refine the solution and can bring those references back. A one-reference
mixture has weight one. A fit must
meet the objective gap bound of 10⁻⁸ nats per unit target mass. The
[specification](../libretto-clean-room-specification.md#sparse-kl-matching-and-refitting)
details the subset search. This bound measures numerical accuracy. It
cannot tell you which biological process generated a mutation.

**Prediction uses zero penalty.** For a fixed panel, Libretto normalizes
each reference over its training channels and estimates the fraction of
the specimen's training counts assigned to it. Suppose a reference has
60% of its probability on the training half and receives 30 training
counts. Its estimated contribution across all channels is 30 / 0.6 = 50,
so it predicts 20 counts on the other half. A reference with no training
mass contributes zero in that direction. A specimen with zero training
counts gets zero predicted counts before the scoring floor.

Each partition contributes both directions. Held-out Poisson deviance
uses a floor of 10⁻⁹ expected counts. Libretto averages the paired losses
over partitions, then selects the lowest total across specimens. Exact
ties favor the lower K. Identical panels share scores within a pass.
The score is conditional on a panel learned from all channels. Testing
generalization to new specimens requires separate data.

For the complete set of SBS96 labels, partitions follow a canonical
channel order. Other named channels sort by integer labels followed by
string labels. Unnamed channels stay positional. This reordering applies
to prediction only. See the [channel minimum](../libretto-clean-room-specification.md#channel-minimum)
for odd numbers of channels and training support.

**Matching cleanup and cohort screening are different.** Matching cleanup
can remove weak, diffuse reference contributions from a profile and
re-estimate the remaining mixture once without a penalty. It runs
automatically on 96 channels unless another system is declared. If the
remaining references cannot explain the profile, its column in `matched.B`
is zero and Libretto warns that the profile is unresolved. Matching fails
if no reference survives across all profiles. Disable cleanup
with `--no-match-cleanup` during discovery or `--no-cleanup` during
standalone matching. It never cleans a specimen refit. Cohort screening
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
| `prediction` | `em_newton` estimates temporary exposures using only the training channels and no sparsity penalty. |
| `selection` | `channel_minimum` chooses the rank with the smallest total prediction loss. |
| `screen` | `gini` tests whether a few specimens account for a disproportionate share of a component. |

Compare the tested ranks and inspect the recorded prediction method.

```python
for candidate, loss in zip(result.ranks, result.selection.channel_deviance, strict=True):
    print(candidate.rank, candidate.panel, round(loss, 3),
          candidate.retained_converged, len(candidate.retained))
print(result.selection.boundary, result.selection.specimen_limit)
print(result.diagnostics.methods.prediction)
```

For the bundled example the scores tie at about 51.16 and the prediction
method is `em_newton`. Use `result.ranks` in order of the tested ranks.
The first entry may have a rank above one. The channel scorer in the
[earlier 0.4.17 build](files.md#result-directory) used a different method.
Check the recorded method before interpreting a difference between runs.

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
N specimens. The cohort function combines proposals across components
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

A cohort runs the screen once. When removals are accepted, `cohort.cleaned`
contains a fresh discovery on the survivors. Its specimen labels and
original positions identify the remaining columns. Use `cohort.initial`
for estimates on the original population. If the second pass fails,
the cohort command reports an error.

## Match and refit in Python

Apply a matched panel to the three original specimens. The profile
matrix has channel labels matching the catalog. The output keeps a row
for every reference, including those with zero weight.

```python
profiles = li.Matrix(cohort.initial.W, rows=counts.rows)
matched = li.match(profiles, catalog)
refit = li.refit(counts, catalog, panel=matched.panel)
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
  (`--penalty` on the CLI). The defaults equal the corresponding discovery
  penalties. The unpenalized training fit for K is internal.
- `prediction.fitted` is specimen × channel. `prediction.probabilities`
  has an additional reference axis. At zero predicted channel mass it uses
  the specimen's fitted fractions. Cosine similarity is undefined for a
  zero-burden specimen.

## Save, reload and verify

```python
path = li.save(cohort, "python-discovery")
restored = li.load(path)
checks = li.verify_cohort(counts, discovery=restored)
print(checks.initial.scope, checks.initial.checked)
print(restored.final.diagnostics.producer)
```

Choose an unused path. Verification checks the input and recorded
decisions, including matrix identities, ranks and screen evidence.
The example returns full coverage and checks X, W and H. Independently
reproducing named exposures also requires the original catalog.

For a single-pass result from `li.discover`, use
`li.verify(counts, discovery=result)`.
For a two-pass cohort select `pass_name="initial"` or
`pass_name="cleaned"` when calling `verify`. Alternatively supply
`W`, optionally `H`, and `diagnostics=li.load_diagnostics(path_to_json)`.
An explicitly identified survivor subset can verify a cleaned population
with selected scope. See the [file reference](files.md#loading-and-checking-results).

Retain counts, catalog, settings, both seeds, supplied draws and software
versions. Different processors or numerical libraries can give different
solutions from the same seed. The experiment ID binds passes within a run. Independent runs
have different IDs even with the same seed. The package version alone
cannot distinguish local edits. For this checkout inspect
`result.diagnostics.methods.prediction` and retain the source revision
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
| `discover` | `{"fits": {(rank, replicate): draw_dict}}` with integer keys in the tested range. Replicate indices start at zero. |
| `discover_cohort` | Separate `"initial"` and `"cleaned"` entries containing discovery mappings. Supply cleaned draws only when that pass will occur. |

Above rank one, supplied initialization arrays affect the first start.
Use shape channels × rank for P, rank × embedding dimension for U and
specimens × embedding dimension for V. Discovery can also accept
`"bootstrap"` in the replicate dictionary when resampling is enabled.
Use whole counts with the required per-specimen totals and no mass on
previously empty cells. Pooled rank one accepts only the bootstrap draw.
The diagnostics record which inputs were supplied. Keep the arrays
themselves for replay. See [random streams and draw order](../libretto-clean-room-specification.md#random-streams-and-draw-order).
