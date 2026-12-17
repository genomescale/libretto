# Libretto

Libretto matches learned mutational signatures to a reference catalog and
refits specimen exposures with optional bootstrap uncertainty. It also
calibrates the two selection cutoffs by simulating cohorts and repeating
Cornetto discovery at the observed rank.

This is an independent implementation of the
[clean-room specification](libretto-clean-room-specification.md).

## Standalone analysis

Install in an activated Python environment. Python 3.12 is the tested
interpreter. Fitting, matching, panel construction and refitting work without
Cornetto.

```sh
python -m pip install -e '.[test]'
libretto match --profiles examples/profiles.tsv --catalog examples/catalog.tsv \
    --no-cleanup --out matches
libretto refit --counts examples/counts.tsv --catalog examples/catalog.tsv \
    --panel matches/panel.json --seed 1 --out refit
```

The examples have two channels. Default matching enables background cleanup,
which requires SBS96. Use `--no-cleanup` for other channel systems.
Reference names have no effect on basic sparse selection.

```python
import libretto as li

r = li.load("refit")
print(r.references, r.targets)
print(r.H, r.fractions)
print(r.bootstrap.frequencies)
print(r.bootstrap.intervals.exposures)
```

See [fixed-cutoff fitting](docs/fitting.md) for a worked example, probability
units, confidence intervals, signature groups and benchmark results.
[Input and output formats](docs/files.md) describes the axis metadata and
lossless result directories.
[Performance measurements](docs/performance.md) cover repeated spectra
and calibration costs.

## Run both packages

For integration with a sibling Cornetto checkout, install both local projects.
Run from this directory. These settings use a short fixed-rank fit and a
singleton calibration grid to demonstrate the handoff.

```sh
python -m pip install -e ../cornetto -e '.[test,calibration]'
cornetto cohort --counts examples/counts.tsv --settings ../cornetto/examples/short.json \
    --seed 17 --workers 2 --out discovery
libretto calibrate-cohort --counts examples/counts.tsv --catalog examples/catalog.tsv \
    --discovery discovery --no-cleanup --grid 0.001 --out calibration
libretto refit --counts examples/counts.tsv --catalog examples/catalog.tsv \
    --calibration calibration --panel complete --out calibrated-refit
```

The complete panel reproduces the winning training eligibility. For new
specimens, `--panel active` restricts candidates to signatures estimated
positive in training. These choices can lead to different sparse fits.
The calibrated refit uses the winning cutoff and connection policy, and
checks the catalog identity. A specimen missing coverage receives an error.

A saved cohort with an initial pass alone receives full calibration.
With a cleaned pass, `calibrate-cohort` uses matching-only calibration on
the initial population and full calibration on survivors. Inspect
`removed-panels.json` for suggestions based on each removed specimen's own
flagging components. Downstream panel choice remains a study decision.

## Commands and Python functions

| CLI command | Function | Use |
| --- | --- | --- |
| `fit` | `fit(X, C)` | Basic sparse fit on a full or restricted catalog |
| `match` | `match(W, C)` | Profile decomposition and ordered candidates |
| `panel` | `build_panel(match_result, components, base=...)` | Restrict a match to specified components and augment a base panel |
| `refit` | `refit(X, C)` | Observed fit, assignments and optional uncertainty |
| `calibrate` | `calibrate(X, C, ...)` | One pass with a chosen search mode |
| `calibrate-cohort` | `calibrate_cohort(X, C, discovery=...)` | Coordinate all applicable passes |

Use `libretto COMMAND --help` for arguments. Panel, component and base files
contain ordered JSON arrays of unique identifiers. An ordinary `fit` or
`refit` offers the whole catalog when `--panel` is omitted. A supplied
panel must be nonempty. For example, `["A"]` restricts a basic fit to A.
Refitting the example counts needs both A and B to cover both channels.
Settings can specify the list directly or give its filename. Omit
`--components` to select all components. An empty component subset or base
is valid when their combined panel is usable. Explicit JSON `null` for any
of these inputs or for burdens is an error, including in settings. Each
JSON source must have unique keys even when a flag overrides a setting.

The panel command's `--out` is a new JSON filename. The command validates
the choices, creates missing parents, stages the complete panel privately
and publishes it with a hard link. A competing file or dangling symlink
is preserved. If the filesystem cannot create the link, the command fails
with the path and cause. All other commands write to a new directory.
Use `--panel FILE.json` for an ordinary ordered panel. Only `refit` with
`--calibration` accepts `--panel active` or `--panel complete` as choices.
It requires one of them and a completed full search. A matching-only
search has no active panel or refit cutoff. Basic `fit` rejects a
`calibration` setting.
Use `--units proportions --burdens burdens.json` for proportion targets with
declared integer burdens, or `--units proportions --draws 0` without burdens.

For one pass use `--discovery DIR` or supply `--profiles W.tsv` together with
`--diagnostics diagnostics.json` and optional `--exposures H.tsv`.
A two-pass result requires `--pass initial` or `--pass cleaned`. Profiles
alone invoke unverified calibration with current discovery defaults.
`--mode matching` stops after the first search. The default mode is full.
See [calibration](docs/calibration.md) for the data checks, inherited settings,
random streams, search history and interpretation.

## Verification

Run `python -m pytest -q` with both packages installed for the full suite.
Without Cornetto, the discovery-dependent tests are skipped.

| Specification | Checks |
| --- | --- |
| §§1–7, 9–11 | [Standalone conformance checklist](docs/fitting.md#conformance-checks) and [numerical tests](tests/test_fitting.py) |
| §§8–11 | [Calibration](tests/test_calibration.py) tests duplicate handling, sequential searches, cutoff boundaries, full and tail comparisons, child seeds, setting inheritance and failures. |
| §§8–11 | [Tandem acceptance](tests/test_tandem.py) runs the supplied two-pass example with named and positional axes through storage and three fresh discoveries. It checks verified subsets, inconsistent evidence, mixed identifiers and rank-only custom metrics. |
| §§9, 11 | [CLI](tests/test_files_cli.py) checks standalone operations, saved results, separate diagnostics and calibrated refits. |

The tests distinguish fixed supplied inputs, sampling laws and replay within
a given numerical build. Exact reference replay across arbitrary numerical
environments is outside the first release.
