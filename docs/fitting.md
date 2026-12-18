# Fixed-cutoff signature analysis

Libretto fits one spectrum per column. All operations here work with
Libretto alone. See [calibration](calibration.md) to estimate the two cutoffs
from a cohort using Cornetto.

## From profiles to exposures

This example uses the first worked fit in the
[clean-room specification](../libretto-clean-room-specification.md#10-worked-examples).
The catalog has three channels, so matching explicitly disables SBS96 cleanup.

```python
import numpy as np
import libretto as li

C = li.Matrix(np.array([[3, 1, 1], [7, 5, 6], [2, 6, 5]])/12,
              cols=["A", "B", "C"])
X = li.Matrix([[21], [7], [14]], cols=["sample"])
W = li.Matrix(X.values/42, cols=["component"])

basic = li.fit(X, C, cutoff=.005)
print(basic.selected)                    # (('A', 'C'),)
print(basic.H[:, 0])                     # [20., 0., 8.]
print(basic.diagnostics.fits[0].moves)   # Drops B, then adds C

matched = li.match(W, C, cutoff=.005, cleanup=False)
panel = li.build_panel(matched, components=["component"])
print(panel)                             # ('A', 'C')

result = li.refit(X, C, panel=panel, cutoff=.005, draws=100, seed=1)
print(result.fractions[:, 0])            # [5/7, 0, 2/7] to floating precision
print(result.bootstrap.intervals.exposures[:, :, 0])
```

The catalog is a two-dimensional array of probability columns. A single
target can also be a one-dimensional array. Named axes must agree in order
and identity. An integer label and its decimal string are different. Unnamed
axes use zero-based positions. Values remain on their supplied scale,
including rounding within the profile mass tolerance. Use `Matrix` to
preserve labels and declare a channel system.

Every fit uses a nonnegative least-squares projection. Selection scores each
projection by its per-mutation log likelihood with a probability floor of
`1e-16`. The default cutoff is `0.001`. Each iteration tries one deletion and
then one addition. Ties follow the offered panel order. A loss or gain equal
to the cutoff leaves the set unchanged. The final coefficients can sum to
a different total than the observations. Basic fitting allows partial channel
coverage and arbitrary positive-total targets, including fractional inputs.

Each solve returns its checked coefficients and fitted spectrum together.
The score uses that spectrum and its checked total. When exact refinement
changes the coefficients, the solver recomputes the fitted spectrum before
scoring. The search solves every changed basis. A trial containing the initial
positive support attains the full projection, so it uses the full score.
Adding a reference with zero probability on every occupied channel leaves
the current projection unchanged. Only the immediate reversal of a deletion
can reuse the prior score without another solve. A zero fitted total despite
positive coverage requires a checked solve and fails if still unresolved.
The floor affects the likelihood score only. Residual diagnostics use
a scaled Euclidean norm to avoid squaring extreme values directly.

## Matching and panel construction

`match(W, C)` fits against the full catalog, performs one cleanup pass by
default, then forms an ordered panel from the surviving positive weights.
The result retains unmatched components with zero weights and a cosine of
`None`. `NoPanelError` means that no usable candidates remain.

Cleanup and `connections=True` each require SBS96. Libretto recognizes a
complete set of pyrimidine-oriented labels such as `A[C>T]G`. For custom
labels or unnamed rows, verify the system and order before declaring
`channel_system="SBS96"` on the matrix or operation. Connections additionally
require named references.
Partly recognized, aligned labels can be used with a compatible declaration.
A single `partial_labels` warning gives the recognized count and an example
of an unrecognized label. Check the study mapping before interpreting the
result. An encoded contradiction, incompatible declaration or row-order
disagreement stops the analysis.

- `matched.B` contains one cleaned weight per reference and component.
  `matched.direct` lists their positive references. The `panel` contains
  these matches in catalog order followed by available connected partners
  in lexicographic order.
- When `cleanup=False`, the pre-cleanup positives for component `j` are
  the entries `(reference, weight)` from
  `zip(matched.references, matched.B[:, j])` with positive weight, in that
  order. There are no removals. With cleanup enabled, inspect
  `matched.diagnostics.fits[j].before_cleanup` and `.removals` even when
  the removal list is empty. A component with no remaining positive weight
  is marked in `matched.unmatched`.
- `build_panel(matched, components=ids, base=ids)` takes the catalog-ordered
  union of the base and those components' direct matches. Only direct
  matches trigger partner expansion. The optional `connections` argument
  overrides the match setting.
- `expand_panel(catalog, direct, base=(), connections=False)` accepts
  explicit reference IDs, for example to add a specimen-specific candidate.
  Supply the catalog as a `Matrix` or its ordered reference IDs. With IDs
  alone, enabling connections declares that the catalog uses SBS96.
  The returned tuple follows catalog order for the union, then appends
  available partners of direct IDs in lexicographic order. A direct ID
  already in the base still triggers expansion. For example,
  `expand_panel(["SBS13", "SBS5", "SBS2"], ["SBS2"], base=["SBS5"], connections=True)`
  returns `("SBS5", "SBS2", "SBS13")`.
- `fit` and `refit` accept an ordered `panel` and default to the entire
  catalog. With connections on they restore available partners of selected
  signatures before the last solve. They warn once per partially offered
  group. Replay a fit with its original complete panel, including candidates
  estimated at zero.

In Python, `panel=None` retains the full catalog and `components=None`
selects all matched components. Use ordered sequences of unique, available
IDs for restrictions. An empty component sequence selects none, so it needs
a usable base. Libretto checks direct hits against strictly positive final
weights, unmatched flags and the original partner policy before using a
saved match. A new connection override applies to the new panel only.
At the CLI, omit an option to use its default. A file or explicit setting
containing `null` for a panel, component list, base or burden is rejected.

## Refitting and bootstrap uncertainty

`refit` expects integer counts and checks each occupied channel against the
whole panel. Zero support raises `UnavailableError` and weak positive support
below the scoring floor produces a warning. For proportions, specify
`units="proportions"` and give one positive integer burden per specimen in
order through `burdens`. An ordered mapping also checks specimen labels.
With unknown burdens use `draws=0` and omit `burdens` (Python default
`burdens=None`). The coefficients then
remain on the supplied proportion scale.
For TSV data, call `li.read_matrix(path, numeric="integer")` for observed
counts and the default real reader for proportions. With a declared
burden the fitted coefficients use counts and resampling uses the original
proportions. The diagnostics distinguish `input_units` and fitted `units`.

The default 100 multinomial draws resample observations at the supplied or
observed burden. Each specimen starts its own NumPy PCG64 stream with the
same unsigned 64-bit seed, default 1. Each draw visits occupied channels in
input order and repeats selection from the complete offered panel. Assignment
frequencies measure resampling stability within this experiment. They exclude
the observed fit and do not estimate biological presence. Equal-tailed
intervals use exact rational ranks from the shortest round-tripping decimal
of `level`, default 0.95. Setting `draws=0` gives `bootstrap=None`.
The omitted seed and an explicit seed of 1 have the same stream. Their
`seed_origin` fields are `default` and `explicit` respectively. Explicit
`None` is invalid for a refit.

| Field | Axis order or meaning |
| --- | --- |
| `H`, `fractions`, `positive` | Reference × specimen. Fractions divide by the sum of fitted coefficients. |
| `reconstruction`, `residuals` | Channel × target. Residuals equal observation minus reconstruction. |
| `assignments` | Specimen × channel × reference. At zero fitted intensity the row is the fitted fractions. |
| `bootstrap.frequencies` | Reference × specimen. A draw contributes exactly when the exposure is positive. |
| `bootstrap.intervals` | Lower and upper bounds on a leading axis before the corresponding observed axes for counts, exposures, fractions, reconstruction, residuals and assignments. |
| `bootstrap.draws` | Available with `retain_draws=True`. Specimen × draw followed by the relevant within-specimen axes. Includes positive indicators and cosines. |

The bootstrap computes assignments on the offered panel. All returned
assignments, bounds and exposures retain the full catalog order, with zero
entries for excluded references. Use `offered` to distinguish these from
eligible references fitted at zero. Counts in retained draws are int64.
Count interval endpoints are int64 at exact order statistics and binary64
when interpolated. At 95%, 1 and 41 draws give exact ranks while 5 and
100 require interpolation. At very small levels, both endpoints can round
to the same midpoint. Save and load check axes, units, bounds, requested
draws and the relationships between retained counts, exposures, fractions,
positive indicators, assignments and frequencies.

**Extreme burdens.** Test the sampler at the scale and channel orders used
in the study before interpreting very rare channels. With 95 channels of
2⁴³ counts each and one of 1 count, the binomial probability of observing
the rare channel at least once is about 0.6321. In 20,000 direct multinomial
draws on the tested build the observed fraction was zero with that channel
last and 0.62965 with it first. This example establishes no universal safe
limit. Compare orders and seeds with the binomial prediction, then check
positivity, intervals and calibration. Libretto preserves input order.

## Numerical decisions and evidence

The solver uses SciPy NNLS in offered order, with the direct scalar
projection for one column. The sign check accounts for residuals and
the conditioning of active columns, including uncertainty in excluded
gradients. For support decisions, ambiguous cases use exact
integer elimination on the supplied binary64 values and check the signs of
excluded gradients. The estimate imposes no minimum positive exposure.

Even a coefficient with the correct sign can distort a log score when it
supplies a rare occupied channel. For a basis `M`, observed mass `t` and
reconstruction `z`, set `gamma = 16 * eps64 * max(M.shape)` and
`scale = sqrt(gamma) * t`. On an occupied row with
`z[i] < scale * max(M[i, :])`, a coefficient error of order `gamma * t`
can produce a much larger relative error in the intensity. If any positive
coefficient is below `scale`, refine the fit directly. Otherwise check the
inactive coefficients for possible entry. Recompute the intensities from
the resulting coefficients. This applies to the starting fit, trials with
unknown scores and final estimates, including a refit after cleanup.
A single column uses the direct scalar projection.

This is a heuristic for spending additional work. It neither changes the
strict cutoff comparisons nor guarantees the ordering of arbitrarily close
scores. The exposure, probability floor and selection cutoff remain separate.

The solver keeps the first independent optimum it finds. Diagnostics
identify detected alternative supports obtained by exchanging a column.
This check does not enumerate all optima. Inspect `warnings` for the
affected panel, target and draw. An unresolved sign or a failed projection
ends the calculation.
Dependent mixtures can still cause support refinement to stop explicitly.
Ties in sparse selection mean identical computed scores. Mathematical
symmetry can produce adjacent binary64 scores and different selections
under rescaling. Libretto applies no extra tolerance to those comparisons.

Each result includes the ordered axes, the offered and selected references,
effective settings and per-target fit evidence. Use `li.save(result, path)`
with a new directory, then `li.load(path)` to recover a complete result.
A failed draw raises `BootstrapError` with zero-based `draw`, `specimen`
and the `observed` fit. Its diagnostics retain the requested draw count,
input and fitted units, seed and seed origin. The incomplete flag prevents
publication as a successful resampling experiment.

Each observed count and the total must be representable for fitting.
An admissible total above 2⁵³ can still yield a draw with a count such as
2⁵³ + 1 that cannot convert exactly to binary64. This stops the bootstrap
before fitting the invalid sample, with the channel and integer value
in the error. There is no redraw or interval based on a successful prefix.
Identical integer spectra within a specimen can reuse a previously
calculated fit. The first 16 distinct spectra are indexed by their count
bytes. Each draw still advances the generator, occupies its own row and
retains its warning index and statistical weight.

## Conformance checks

Run `python -m pytest -q` from the Libretto checkout for the
[fitting tests](../tests/test_fitting.py) and `python -m pytest -q ../intermezzo/tests`
for the shared [projection tests](https://github.com/genomescale/intermezzo/blob/main/tests/test_numerics.py).
The tests use synthetic examples and the mathematical conditions from the
specification.

| Sections | Checks |
| --- | --- |
| 1–2 | Ordered panels, typed axes, SBS96 labels and declarations, settings, profile tolerances, exact burdens and proportions |
| 3–4 | Projection optimality, initially zero re-entry, scaling, panel ties, exact cutoff boundaries, numerical failures and iteration limits |
| 5 | Cleanup thresholds and one refit, inactive columns, lost survivors, unmatched components, subset panels and connected partners |
| 6 | Coverage errors and warnings, restored partners, zero-intensity assignments and full-axis exposures |
| 7 | Five-draw replay, exact ranks, one draw, private streams, batch agreement, failed draws, fixed totals, structural zeros and empirical covariance |
| 9–11 and appendix | Diagnostic round trips, distinct alternative supports, zero versus tiny exposure, signs from realized draws and reference-build frequencies of 43/100 and 48/100 |

## Synthetic benchmark

The table below is the original baseline. See [the performance report](performance.md)
for the updated workload measurements.

Run `python benchmarks/benchmark.py` from the Libretto repository with an
installed package on macOS or Linux. Adjust `--specimens` or `--draws` to
measure other batch sizes. The default seed 1729 generates 101 synthetic
SBS96 references, four sampled profiles derived from pairs of references
and six specimens of 1,000–8,000 mutations. Both refits use the eight
matched references and 100 draws per specimen.

One run on macOS arm64 with Python 3.12.2, NumPy 2.5.5 and SciPy 1.18.1 gave
the following results. Each case runs in a fresh process. Timing covers
the operation alone. Peak resident memory includes imports, input generation
and panel preparation.

| Operation | Seconds | Peak resident MiB | Retained draw arrays MiB |
| --- | ---: | ---: | ---: |
| Basic fits on the full catalog | 0.574 | 94.7 | 0 |
| Match four profiles | 0.276 | 93.8 | 0 |
| Refit and summarize | 0.356 | 132.8 | 0 |
| Refit and keep draws | 0.370 | 193.5 | 46.7 |

These observations depend on the numerical environment, workload and number
of disputed signs. Keeping draws retains full-catalog assignments even for
unoffered references. Summary-only mode processes one specimen's draws at a
time.
