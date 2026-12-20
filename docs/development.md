# Developing Libretto

[User guide](../README.md) · [Advanced usage and Python](advanced.md) · [File reference](files.md) · [Algorithm specification](../libretto-clean-room-specification.md)

This guide is for contributors changing Libretto or reproducing numerical
checks. For analysis settings, start with [configuring discovery](advanced.md#configure-discovery).

## Set up a checkout

Use Python 3.11 or newer and an activated virtual environment. From the
repository root, install the local source in editable mode with the test
extra. The [project metadata](../pyproject.toml) defines dependencies
and the `libretto` command.

```sh
python -m pip install -e '.[test]'
python -c "import libretto as li; print(li.__file__, li.__version__)"
libretto defaults
python -m pytest -q
```

Check that the import points to this checkout's `src/libretto`. The
package reads its version from the installed distribution metadata.
Reinstall after changing the version, dependencies or entry point.
Numba may compile kernels on the first run.

## Find the code and tests

The [public Python exports](../src/libretto/__init__.py) and
[command-line parser](../src/libretto/cli.py) lead to the same analysis
functions. The CLI also handles file alignment, reporting and specimen
exports. For a change to a particular decision, start with the corresponding
row below.

| Area | Implementation | Focused checks |
| --- | --- | --- |
| Logical matrices, labels, exact input and settings | [Data types](../src/libretto/data.py), [input conversion](../src/libretto/inputs.py), [settings](../src/libretto/settings.py) | [Matrix boundaries](../tests/test_libretto_inputs.py), [specimen inputs](../tests/test_suite_inputs.py) |
| Resampling, starts, replicate scheduling and passes | [Discovery](../src/libretto/discovery.py), [preparation](../src/libretto/optimizer.py) | [Discovery](../tests/test_discovery.py), [worker ordering](../tests/test_scheduling.py) |
| Cornet fitting and original-scale NNLS projection | [Optimizer](../src/libretto/optimizer.py), [numerics](../src/libretto/numerics.py) | [Sweeps and convergence](../tests/test_optimizer.py), [NNLS](../tests/test_libretto_numerics.py), [batch projection](../tests/test_batch_projection.py), [exposure signs](../tests/test_exposure_signs.py) |
| Retention, medoids, alignment, consensus and rank choice | [Selection](../src/libretto/selection.py) | [Medoids](../tests/test_medoid.py), [assignment and rank selection](../tests/test_selection.py) |
| Catalog matching, prediction and named refitting | [Catalog](../src/libretto/catalog.py), [KL solver](../src/libretto/_kl.py), [channel scorer](../src/libretto/_prediction.py) | [Exhaustive small fits](../tests/test_kl.py), [channel losses](../tests/test_prediction.py), [integrated catalog analysis](../tests/test_catalog.py) |
| Cohort exclusions, survivor identity and verification | [Screening](../src/libretto/screening.py), [verification](../src/libretto/verification.py) | [Decision boundaries](../tests/test_boundaries.py), [two-pass evidence](../tests/test_verification.py) |
| Saved results and file integrity | [Storage](../src/libretto/storage.py), [bundle validation](../src/libretto/_bundle.py), [tables](../src/libretto/tables.py) | [Publication and reload](../tests/test_files.py), [bundle invariants](../tests/test_libretto_bundle.py) |
| Command flags and reports | [CLI](../src/libretto/cli.py) | [Catalog commands](../tests/test_catalog_cli.py), [suite conventions](../tests/test_suite_cli.py) |

## Trace a change through rank selection

For a concrete example, start at `discovery._pass`. It creates one
prediction scorer for the population and matches each consensus. The
scorer caches losses by panel. `selection.select_rank` totals specimen
losses, resolves ties in ascending rank order and records the mean per
specimen. The chosen panel then drives a separate refit.

The catalog stages share `_kl.solve`. Matching and refitting can search
subsets under a positive penalty. Channel prediction fits a fixed eligible
panel at zero penalty. A change to the common solver can affect all three
stages. A change to the training-channel normalization or held-out scaling
can affect the selected rank even if every full-profile match is unchanged.

```sh
python -m pytest -q tests/test_kl.py tests/test_prediction.py tests/test_catalog.py
python -m pytest -q tests/test_boundaries.py tests/test_verification.py tests/test_libretto_bundle.py
```

Check individual losses and discrete decisions together. The
[worked examples](../libretto-clean-room-specification.md#a-complete-fixed-rank-experiment)
include a fixed rank and a two-pass cohort. In a one-channel training
half, equally good training fits can give different held-out predictions.
Keep such examples explicit about the initialization and expected decision.

## Preserve the evidence behind a result

- **Inputs.** Check named and positional axes, missing data, integer
  conversion and column totals. Use `li.fingerprint(matrix)` for logical
  matrix identity. It covers shape, axis naming, ordered labels and values.
  Check specimen positions and channel system separately.
- **Numerical changes.** Compare with independent calculations or
  mathematical bounds. Check the support of a projection as well as its
  residual. A tiny positive exposure can change screening. See
  [NNLS support](support.md) and the [numerical checklist](numerics.md).
- **Random draws and scheduling.** Use fixed seeds or
  [supplied draws](advanced.md#control-random-draws) to isolate the step
  under test. Compare worker counts, retained replicates, restart sources,
  panels and selected ranks. Compare cleaned and initial populations separately.
- **Recorded methods.** When a decision rule changes, review
  `settings.methods`, its verification in `verification.py` and the
  [diagnostic files](files.md#diagnostic-files). A method identifier
  distinguishes algorithms even when distribution versions coincide.
- **Serialization.** Round-trip with `save` and `load`, then run
  `verify` or `verify_cohort` on the original observations. Recheck
  decisions near thresholds after reload. Exercise invalid evidence and
  interrupted publication. See the [result directory](files.md#result-directory).
- **Interfaces.** Update the public exports, CLI arguments, example inputs,
  tables, tests and user guides affected by the change. Run the
  [README example](../README.md#quick-start) in an unused destination and
  check the filenames and displayed counts.

## Measure performance

For a small, repeatable integration check on a system with the Python
`resource` module, run

```sh
python benchmarks/benchmark.py --samples 8 --rank 2 --replicates 4 --iterations 10 --repeats 1
```

This tests the benchmark plumbing. For timing work, use repeated runs
of the [standard workload](performance.md) and record the exact revision,
local modifications, environment and hardware. The benchmark reports a
cold run with a fresh compilation cache and warm medians at one, two and
four workers. It compares the scientific results across those runs. The
[profiler](../benchmarks/profile_discovery.py) breaks down warm discovery
costs and can collect Numba allocation counts. Timings include nested
operations, so adding all recorded durations can count the same work twice.

Numba's disk cache can outlive a process. Keep cached kernels with
the helpers and constants they depend on. The
[cache test](../tests/test_numba_cache.py) detects imported dependencies
in compiled functions. Separate compilation time, steady-state runtime
and peak process memory when comparing implementations. The
[storage measurements](storage-measurements.md) describe a historical
experiment with a different scope.
