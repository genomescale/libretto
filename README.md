# Libretto

Libretto learns recurring mutation patterns from a group of tumors.
It compares these patterns with a catalog of named mutational signatures
and estimates how many mutations each signature explains in each specimen.
These estimates are called **exposures**. One `libretto analyze` command
returns the learned profiles, their catalog matches and the specimen
exposures. Use standalone refitting if you already have a panel.

[Quick start](#quick-start) · [Your data](#prepare-your-data) · [Read the results](#read-the-results) · [Troubleshooting](#troubleshooting) · [Guides](#guides)

If you use [gritic-pipeline](https://github.com/VanLoo-lab/gritic-pipeline/blob/main/docs/advanced-operations.md#fit-signatures),
its `fit-signatures` stage already runs Libretto by default. Configure
cohort membership, specimen refits and bootstrap settings there. The
commands below are for standalone analyses.

## Choose a command

| What you have | What you want | Command |
| --- | --- | --- |
| Counts and a reference catalog | Learn profiles, choose their number and estimate named exposures for every specimen | `libretto analyze` |
| The same inputs, with a concern that a few specimens dominate discovery | Screen the first result and repeat the analysis once if specimens are removed | `libretto analyze --screen` |
| Counts and a known catalog or previously matched panel | Estimate named exposures without learning new profiles | [`libretto refit`](#refit-a-specimen) |
| Profiles from another analysis and a catalog | Identify which reference signatures explain the profiles | [`libretto match`](#match-existing-profiles) |

Use [the advanced guide](docs/advanced.md) for a single optimization
(`fit`), screening alone (`screen`) and rank limits. You can also
[run the quick start in Python](docs/advanced.md#run-a-cohort-in-python).

## Quick start

Use Python 3.12 or newer in an active virtual environment. From the
Libretto checkout containing [pyproject.toml](pyproject.toml), run

```sh
python -m pip install .
libretto --version
```

The example has three specimens and two mutation categories, called
**channels**. The **rank** is the number of patterns Libretto learns.
Here we try ranks 1 and 2 with
[short settings](examples/short.json) to demonstrate the files quickly.
The first fit can take longer while Numba compiles the numerical code.
Each analysis needs a **new output directory**.

```sh
libretto analyze --screen --counts examples/counts.tsv --catalog examples/catalog.tsv \
    --settings examples/short.json --max-rank 2 --seed 17 --output-dir discovery
```

Open `discovery/initial_rank_selection.tsv`. Both candidate ranks offer
the same two signatures, A and B. Their penalized scores tie, so Libretto
selects the smaller rank, **one learned profile**. The screen keeps all
three specimens.

Now open `discovery/initial_named_exposures.tsv`. Each specimen has 40
mutations. The refit estimates a different mix of **two named signatures**
for each one.

| Estimated mutations | S1 | S2 | S3 |
| --- | ---: | ---: | ---: |
| A | 36.7 | 28.3 | 11.7 |
| B | 3.3 | 11.7 | 28.3 |

These are expected counts, so they can be fractional. For example, A
accounts for about 92% of S1. The two bootstraps and ten-iteration limit
in this example are for learning the interface. For a real run, start
with `libretto defaults` and [choose settings for your data](docs/advanced.md#configure-discovery).

## Prepare your data

Provide your own reference catalog. Both tables use **one row per mutation
channel**. The first column holds unique channel labels and the first row
contains column names. Use TSV or CSV, optionally gzip-compressed.

| Table | Remaining columns | Values |
| --- | --- | --- |
| [Counts](examples/counts.tsv) | One per specimen | Observed mutation counts. Use the original counts for bootstrapping. |
| [Catalog](examples/catalog.tsv) | One per reference signature | Nonnegative channel weights. Libretto normalizes each column to sum to one. |

Match the channel definitions and genomic context of your catalog to your
data. The command line aligns rows by label. In Python, put both matrices
in the same row order. The catalog must cover every channel.
The default bootstrap and optional screening also
require a positive total in every specimen. See [input formats](docs/files.md#labeled-tables)
for labels, missing values and optional metadata.

To keep every specimen in one discovery pass, replace the example paths
below with your own files. The defaults run 160 replicates per rank and
test up to 20 ranks. [Estimate the work](docs/performance.md#estimating-work)
before starting a large analysis.

```sh
libretto analyze --counts counts.tsv --catalog catalog.tsv \
    --seed 17 --output-dir analysis
```

### Refit a specimen

Select one column by its exact header. Omit `--sample-id` to fit all
columns. This example offers both reference signatures to S1.

```sh
libretto refit --counts examples/counts.tsv --sample-id S1 \
    --catalog examples/catalog.tsv --output-dir refit-S1
```

Read `refit-S1/S1_signature_exposures.tsv` for the expected counts,
fractions and assignment flags. A positive estimate sets `Assigned` to
true. The flag alone gives no measure of uncertainty.

For an SBS96 refit, supply a [mutation table](docs/files.md#gritic-mutation-tables)
for one specimen. Each SNV needs `Ref`, `Alt` and a pyrimidine-oriented
`Context` such as `ACA>T`. In a pipeline workspace, use the file from
`convert-inputs`. The file with the same name under `infer-cna-timing`
lacks `Ref` and `Alt`. Replace `SAMPLE` and the catalog path with your own
values.

```sh
libretto refit \
    --mutation-table results/samples/SAMPLE/convert-inputs/SAMPLE_mutation_table.tsv \
    --sample-id SAMPLE --catalog signatures_SBS96.tsv --output-dir refit-SAMPLE
```

To use this refit in SIGTIC, supply
`--signature-exposures refit-SAMPLE/SAMPLE_signature_exposures.tsv` and
`--cosmic-signatures signatures_SBS96.tsv` alongside the GRITIC and MUTIC
results. Check that at least one signature is assigned.
See [specimen outputs](docs/files.md#specimen-outputs) for reconstruction
and assignment probabilities.

### Match existing profiles

A **panel** is the set of reference names used to explain at least one
profile. To restrict a refit to this panel, pass the saved match directory
and the same catalog. Here the profiles come from the quick start.

```sh
libretto match --profiles discovery/initial_profiles.tsv \
    --catalog examples/catalog.tsv --output-dir matched
libretto refit --counts examples/counts.tsv --catalog examples/catalog.tsv \
    --match matched --output-dir refitted
```

`analyze` already returns these results. Standalone commands let you work
with profiles from another source or apply a panel to other specimens.

## Read the results

Add `initial_` to each filename below. If `--screen` removed specimens,
use `cleaned_` for the final result. The initial tables always cover
the original cohort.

| Question | File | What to look for |
| --- | --- | --- |
| How many profiles did Libretto learn? | `rank_selection.tsv` | The selected rank, refit loss, panel cost, total score and number of converged retained fits. |
| What do the learned profiles look like? | `profiles.tsv`, `exposures.tsv` | Channel distributions and de novo contributions per specimen. Component numbers are local to this solution. |
| Which references explain each profile? | `matches.tsv` | Each column gives the fitted mixture of named signatures for one profile. |
| How much did each named signature contribute? | `named_exposures.tsv`, `fractions.tsv` | Expected mutation counts and shares of the specimen total, with one row per catalog signature. |

Keep the entire output directory. To check which specimens are in the
final result and inspect any warnings, load the quick start in Python.

```python
import libretto as li

run = li.load("discovery")
print(run.final.pass_name, run.final.specimens)
print(run.final.rank, run.final.match.panel)
print(run.final.refit.E.round(1))
print(run.removed, run.warnings)
```

For each rank, Libretto matches the learned profiles to the catalog.
Each distinct panel gets one sparse refit across specimens. Libretto
adds a cost per eligible signature to the mutation-weighted mean refit
loss and keeps the lowest score. The winning refit supplies the named
exposures. See [how rank selection works](docs/advanced.md#how-libretto-selects-signatures)
before interpreting the score as evidence for a biological process.

## Troubleshooting

| What happened | What to check |
| --- | --- |
| The command says the destination exists | Choose a fresh `--output-dir`, including when the existing directory is empty. |
| The catalog cannot explain a channel | Check the labels and orientation, then look for an all-zero row or a restricted panel that lacks support. |
| A specimen disappeared from the final table | Inspect `run.removed` and the initial tables. Omit `--screen` to keep the full population. |
| A fit reached the iteration cap | Check whether it contributed to the selected rank. Review [convergence and stability](docs/advanced.md#inspect-a-run) before interpreting exposures. |
| The selected rank is at a search boundary | Review nearby ranks and the number of specimens. See [rank limits](docs/advanced.md#configure-discovery). |
| A saved analysis fails to load after an update | Keep the entire output directory and check the [producer and method](docs/files.md#result-directory). Open old runs with the producing version. |

Use `libretto COMMAND --help` for options. Progress and warnings go to
standard error. Add `--details` for more progress information.

## Guides

- [Advanced usage and Python](docs/advanced.md) covers discovery settings, fitting, screening and reproducibility.
- [File reference](docs/files.md) describes matrix formats, saved analyses and result tables.
- [How Libretto works](how-libretto-works.md) follows the calculations from a count matrix to named exposures.
- [How Cornet and Libretto differ](libretto-method-comparison.md) compares fitting algorithms and explains the historical experiments.
- [Developer guide](docs/development.md) maps the implementation to the specification, tests and benchmarks.

## Original methods

Libretto independently implements the Cornet fitting algorithm. Its
workflow combines multiple starts, medoid restarts, alignment and averaging
of profiles, penalized panel selection and sparse catalog fitting. The optional
Gini screen draws on MuSiCal.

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
Libretto does not call either package.
