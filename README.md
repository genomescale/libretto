# Libretto

Libretto discovers mutational signatures and estimates their contributions
to individual tumors. It includes **an independent, from-scratch
reimplementation of the Cornet fitting algorithm** by Jin, Geiger and
colleagues.

**The workflow around that fitter is new to Libretto.** It combines
multiple starts and medoid restarts, Hungarian alignment and averaging of
bootstrap profiles, rank selection by prediction across held-out channels,
and sparse KL matching and refitting. These are Libretto's design choices.
The Gini screen and optional counts-only analysis draw on earlier MuSiCal
methods.

## Original methods

Please credit the original authors when using these methods. The first two
authors of each paper contributed equally.

- **MuSiCal** — Hu Jin, Doga C. Gulhan, Benedikt Geiger, Daniel Ben-Isvy,
  David Geng, Viktor Ljungström, and Peter J. Park.
  [Accurate and sensitive mutational signature analysis with MuSiCal](https://doi.org/10.1038/s41588-024-01659-0).
  *Nature Genetics* **56**, 541–552 (2024).
- **Cornet** — Hu Jin, Benedikt Geiger, Dominik Glodzik, Doga C. Gulhan,
  and Peter J. Park.
  [Correlation-aware discovery of co-occurring mutational signatures in cancer](https://doi.org/10.64898/2026.09.14.751548).
  *bioRxiv* preprint (2026).

The [Sonata](https://github.com/parklab/Sonata) implementation of Cornet
and [MuSiCal](https://github.com/parklab/MuSiCal) are the original software.
Libretto was developed independently. It does not call either package.

## Method guides

- [How Libretto works](how-libretto-works.md) follows a tumor count matrix
  through model fitting, consensus, rank selection and catalog exposures.
  It includes a worked iteration and a way to compare two discoveries.
- [How Cornet and Libretto differ](libretto-method-comparison.md) compares
  the published algorithm and the Sonata and MuSiCal implementations with
  Libretto, including numerical decisions and evidence from cohort analyses.

## What Libretto does

Given a channel-by-specimen matrix, Libretto fits replicate models with
correlated log exposures, builds one consensus per candidate rank and
reports the evidence for selecting a rank. Optional screening can remove
concentrated outliers and repeat discovery once. Choose the workflow based
on whether you have a catalog of reference signatures.

| Input | Default consensus and rank selection | Exposure estimates |
| --- | --- | --- |
| Counts and catalog | Align all retained fits to the overall medoid with Hungarian matching, take means and select the rank with minimum held-out channel deviance. | De novo NNLS exposures and sparse KL estimates for named signatures. |
| Counts alone | Average-linkage clustering and the MuSiCal-style consistency rule. | De novo NNLS exposures. |

The [clean-room specification](libretto-clean-room-specification.md)
defines Libretto's algorithms and numerical conventions.
[Conformance tests and benchmark results](docs/numerics.md) cover the numerical core.
[Discovery performance](docs/performance.md) describes workspace reuse,
worker scheduling, compilation and the profiling commands.

## Quick start

Run these commands from the Libretto checkout in an activated Python
environment with Python 3.11 or later. The first fit includes
Numba compilation. The example uses a two-channel catalog for the
three specimens in `examples/counts.tsv`.

```sh
python -m pip install -e '.[test]'
libretto defaults --catalog
libretto cohort --counts examples/counts.tsv --catalog examples/catalog.tsv \
    --settings examples/short.json --max-rank 2 --seed 17 --workers 2 --output-dir discovery
```

The command overrides the example's rank limit to compare ranks 1 and 2.
Two bootstraps per rank and a ten-iteration cap demonstrate the file
format. For a scientific analysis choose a rank range and convergence
settings appropriate to the data. Read the saved cohort in Python.

```python
import libretto as li

counts = li.read_matrix("examples/counts.tsv", numeric="counts")
run = li.load("discovery")
final = run.final
print(final.rank, final.selection.channel_deviance, final.warnings)
print(final.W, final.H)                  # de novo profiles and exposures
print(final.match.panel, final.match.B)  # reference names and profile mixtures
print(final.refit.E, final.refit.fractions)
checked = li.verify(counts, discovery=run, pass_name=final.pass_name)
print(checked.scope, checked.positions)
```

In this example both ranks match the same panel, `A` and `B`. Their
channel prediction scores tie, so rank one wins. The three specimens
still get different named exposures. The equivalent Python analysis
accepts the catalog directly.

```python
catalog = li.read_matrix("examples/catalog.tsv")
run = li.discover_cohort(counts, catalog=catalog, min_rank=1, max_rank=2,
                         replicates=2, min_iter=2, max_iter=10, check_interval=1,
                         seed=17, workers=2)
li.save(run, "python-discovery")
```

For independently obtained profiles, use `match` and `refit` separately.
The example reuses the initial pass so the counts include every specimen.

```sh
libretto match --profiles discovery/initial_profiles.tsv --catalog examples/catalog.tsv --output-dir matched
libretto refit --counts examples/counts.tsv --catalog examples/catalog.tsv --match matched --output-dir refitted
```

```python
profiles = li.read_matrix("discovery/initial_profiles.tsv")
matched = li.match(profiles, catalog)
refitted = li.refit(counts, catalog, panel=matched.panel)
```

Omitting `--match` or `panel` fits against the whole catalog. The subset
search has exponential worst-case cost. Pass the matched panel to limit
the refit to the candidates identified during discovery. Catalog
channels must have the same identities as the target channels. The CLI
aligns labeled rows automatically. In Python, supply both matrices in the
same channel order.
Every reference needs positive total mass. The allowed references must
cover every channel occupied by the target. Discovery assigns positive
mass to every profile channel, including ones with zero observed counts.
A discovery catalog therefore needs collective support across all rows
and at least two channels.

## Standalone tables and GRITIC inputs

Conventional count and catalog tables work directly. Use tab- or
comma-separated text, optionally gzip-compressed. The first column holds
channel labels. The remaining headers identify **specimens** in counts
and **signatures** in the catalog. No pipeline workspace, metadata file
or bundled catalog is required. See the [matrix examples](docs/files.md#labeled-tables).

Use `--sample-id` to select one column, or supply a GRITIC mutation table
with `Ref`, `Alt` and `Context` for one specimen. Each example runs a
standalone refit.

```sh
libretto refit --counts examples/counts.tsv --sample-id S1 \
    --catalog examples/catalog.tsv --output-dir refit-S1

libretto refit --mutation-table SAMPLE_mutation_table.tsv --sample-id SAMPLE \
    --catalog signatures_SBS96.tsv --output-dir refit-SAMPLE
```

For one specimen with a portable ID, the output includes
`SAMPLE_signature_exposures.tsv` and `SAMPLE_signature_assignment.json`.
Use the exposure table with SIGTIC's `--signature-exposures` and the same
SBS96 catalog. For a whole cohort, omit `--sample-id` and use the
signature-by-specimen matrices. Supply `--cohort-id` on discovery to
prefix its tables.

Progress and warnings go to stderr. Add `--details` for per-rank summaries
or `--debug` for tracebacks. On success an analysis prints one completion
line to stdout. `defaults` prints JSON. The [output guide](docs/files.md#result-tables)
describes rank selection, assignment probabilities and reconstruction files.

## Operations

| Python | CLI | Inputs and result |
| --- | --- | --- |
| `fit(Y, rank, X=None)` | `fit --prepared Y.tsv --rank 2 [--counts X.tsv]` | One prepared matrix, with optional original exposure target. No second preparation. |
| `discover(X, catalog=C)` | `discover --counts X.tsv [--catalog C.tsv]` | One pass on every column. Set `min_rank=max_rank=K` to fix the rank. |
| `screen(X, H)` | `screen --counts X.tsv --exposures H.tsv` | Proposals and evidence on original-scale exposures. No removal or random draws. |
| `discover_cohort(X, catalog=C)` | `cohort --counts X.tsv [--catalog C.tsv]` | Initial pass, screen on de novo exposures, optional cleaned pass and final estimate. |
| `match(W, C)` | `match --profiles W.tsv --catalog C.tsv` | Sparse KL profile mixtures and the union of positive references. |
| `refit(X, C, panel=...)` | `refit --counts X.tsv --catalog C.tsv [--match DIR]` | Per-specimen sparse KL fractions and expected counts. |
| `defaults(catalog=True)` | `defaults --catalog` | Show catalog-aware settings. Omit the option for counts alone. |

All analysis commands require `--output-dir NEW_DIRECTORY`. The CLI checks for
an existing destination before fitting. Run a command with
`--help` for individual overrides. For `fit`, `discover` and `cohort`, use a
JSON object with the Python keyword names for `--settings`. CLI overrides
take precedence. For example,
`--no-bootstrap --normalize --burden-multiplier none` means retain the original
columns, normalize each positive column and disable common scaling.

Python also accepts two-dimensional NumPy arrays or
`Matrix(values, rows=None, cols=None, positions=None, channel_system=None)`.
The first two label sequences identify channels and specimens for count data.
Positions refer to original specimen columns, counted from zero. Matrix data
must be finite and nonnegative. Discovery requires positive mass. Fractional counts are
valid. Screening and resampling require a positive burden per specimen.
Bootstrapping fractional columns rounds each total to the nearest integer
with ties to even. Fitting proportions with resampling can therefore give
only one draw per specimen. For very large burdens and extremely rare
channels, check the [sampling limits](docs/numerics.md#extreme-burdens).

## Configuring discovery

Ranks run from 1 through min(20, specimen count). Both discovery commands
default to 160 bootstrap replicates per rank. Above rank one, four starts
compete on each draw. The best fit enters the MAD filter. Libretto picks
up to four medoids from the survivors and tries each on every surviving
draw. The original winner remains eligible. Set `--starts 1 --max-medoids 0`
for a single start without restarts. Discovery at rank one pools the
prepared counts directly.

Pass only the settings you want to override. `li.defaults()` describes
the workflow without a catalog. With a catalog, omit `selection` and
`consensus` to use `channel_minimum` and `medoid`. The chosen settings
are recorded in each pass. Supply each named choice as a scalar string, with
`None` or a custom metric accepted where indicated. Zero-dimensional and
length-one arrays are invalid choices. `seed` is an unsigned 64-bit integer,
generated when omitted.
`workers` defaults to one. With multiple workers, fits can overlap across
two adjacent ranks and the coordinator can compute a summary while the
pool runs. `detail=True` (CLI `--retain-fits`) retains the winning fit for every replicate,
including those excluded by the filter.

| Setting | Choices |
| --- | --- |
| `initialization` | `random`, `flat`, `spa`, `nndsvd`, `nndsvda` (mean fill), `nndsvdar` (random fill) |
| `embedding_dimension` | Positive fixed dimension, or `None` to follow the rank |
| `filter` | `mad`, `relative`, `distribution`, or `None` |
| `replicates`, `starts`, `max_medoids` | Positive replicate and start counts. Zero disables medoid restarts, one uses just the overall medoid, larger caps allow multiple groups. |
| `consensus` | `medoid`, `hierarchical`, `first` (align to first fit), `mst` (pairwise alignment tree) |
| `selection` | `channel_minimum` with a catalog. Without a catalog use `consistency`, `improvement`, `improvement_stable`, `plateau` or `plateau_stable`. |
| `channel_seed` | Unsigned 64-bit seed for 20 bidirectional channel partitions, default 0, independent of the discovery seed. |
| `match_penalty`, `refit_penalty` | Positive penalties per active reference, defaults 0.01 and 0.001. Each standalone command uses `--penalty`. |
| `match_cleanup` | Automatic for 96 channels unless another channel system is declared. Use `--no-match-cleanup` to disable, or `--no-cleanup` with `match`. |
| `gap_distance` | `cosine`, `euclidean`, or a Python `GapMetric(name, version, parameters, function)` |

Channel minimum scores one matched panel per rank using the full consensus.
It predicts each half of the channels from the other half, then chooses
the lowest total deviance across specimens. Equal totals favor smaller
ranks. The score measures prediction conditional on a panel learned from
all channels. It uses neither replicate blocks nor a standard-error cutoff.

For consistency selection, a custom metric receives a channel-by-pooled-profile
matrix and its named parameters. It must return a finite, symmetric, nonnegative distance matrix
with exact zero diagonal. Keyword names must be strings. Values may be
finite Python numbers, booleans, strings, `None`, real numeric NumPy arrays
through binary64, lists, tuples and nested mappings with string or integer
keys. Unsupported keys such as tuples fail before fitting.

**Leave the declared parameters unchanged.** Libretto copies them once
per experiment, uses the same copy in both passes and makes its arrays
read-only. The caller retains the originals and their write permissions.
Each pass checks for lasting changes to the parameter values before
returning. A callback that restores a changed value before this check or
depends on mutable external state can still give misleading results.
Diagnostics store the name, version
and a typed snapshot. For example, a scalar integer 2 becomes `("int", 2)`
and an array records `("array", dtype, shape, flattened_values)`.

For controlled experiments, omit `draws` to generate all draws or pass a
mapping. Empty mappings are valid. Explicit `None`, `False`, zero and
lists in place of mappings are errors. Use Python to supply the integer
and tuple keys needed for discovery.

- `fit` accepts a mapping with any of `P`, `U` and `V`.
- `discover` accepts `draws={"fits": {(rank, replicate): draw_dict}, "references": {rank: uniform_arrays}}`.
  Each replicate can supply a `bootstrap` count matrix when resampling is enabled.
  Supplied `P`, `U` and `V` apply to the first start only. Pooled rank
  one accepts only the bootstrap draw.
  Use integer ranks in the search grid and integer replicate indices starting
  at zero. Booleans are invalid indices.
- Supply references only for ranks above one in a multi-rank consistency
  search. Libretto consumes exactly 50 uniform arrays in channel by
  pooled-column order when that rank is evaluated.
- `discover_cohort` accepts separate `initial` and `cleaned` entries, each
  following the discovery rules. Cleaned draws require a cleaned pass and
  must fit its surviving population.

The diagnostics identify supplied draws. Retain their inputs for replay.

The standalone `assignment(cost)` helper accepts finite signed real costs
with at least as many columns as rows. Masked entries and integers that
lose precision in binary64 are rejected. Ties between equal total costs
use the lexicographically first column sequence.

## Outputs and verification

Results are read-only records with named fields. Each selected solution
includes `W` (channels × components), `H` (components × specimens), errors,
supports and silhouettes. `ranks` contains the other consensuses and replicate
evidence. `selection` explains the decision. Cohorts expose `initial`,
`cleaned` (possibly `None`), `final`, `proposed` and `removed`. Flags always
identify components from the initial pass.

For catalog discovery, `ranks` also records each panel and its per-specimen
`channel_loss`. The selected pass has `match.raw_B` and `match.B` before
and after cleanup, plus `refit.E` and `refit.fractions` in full catalog
order. For a standalone refit, `li.reconstruct(counts, catalog, refitted)`
returns fitted channel counts, conditional signature probabilities and
cosine similarity with specimens on the first axis.
Read the [table guide](docs/files.md#result-tables) for filenames
and units. For every rank, inspect `restart_medoids` and each replicate's
`screen_error`, `start_objectives`, `restart_objectives` and `restart_from`
to see how restarts changed the results.

During an automatic rank search, a rank with only one retained fit gets
a warning. Its silhouettes equal one by convention. Warnings distinguish
iteration caps on the selected consensus from caps on discarded ranks.
For isolated fits and detailed iterative fits, `initial_objective` is the
baseline. `last_checked_objective` evaluates the final iterate. If a cap
falls between scheduled checks, Libretto evaluates that iterate for the
comparison between starts without an extra convergence test.

See [the file format](docs/files.md) for conventional matrices, metadata and saved
results. Use `save(result, path)` and `load(path)` for lossless storage.
`verify(X, discovery=result, pass_name="cleaned")` checks the original
population and selects survivors. Alternatively pass `W`, optional `H` and
`diagnostics=load_diagnostics(path)`. Two passes require a pass choice.
An explicitly identified survivor subset can verify that population alone.
For a complete cohort, `verify_cohort(X, discovery=run)` checks both passes
once and returns verified `initial` and optional `cleaned` observations.
Verification reconciles retention, selection and screening evidence.
A run's `experiment_id` binds the passes and survives reload.
Independent executions receive different identifiers even with identical
scientific inputs and seeds.

## Verification suite

```sh
python -m pytest -q
python benchmarks/benchmark.py
```

| Specification | Additional implementation checks |
| --- | --- |
| §§1, 8, 9 | [Discovery and screening](tests/test_discovery.py) covers labels, integer totals, fixed draws, convergence, Gini boundaries, rejected removals and failed second passes. |
| §§10–11 | [Files and evidence](tests/test_files.py) covers CLI settings, typed TSVs and contradictory diagnostics. Discovery tests also cover interrupted publication, altered arrays, seed replay and workers. |
| §§2–7 and numerical appendix | [Numerical checklist](docs/numerics.md) maps optimizer, grouping and rank rules to their tests. |
| §§5–8 | [Medoid inference](tests/test_medoid.py), [channel prediction](tests/test_prediction.py), [sparse KL](tests/test_kl.py) and [catalog commands](tests/test_catalog_cli.py) exercise the catalog workflow. |

Reproducibility is checked within a numerical build. Arbitrary seeds need
not produce identical solutions across different libraries, processors or
tied singular-vector bases.
