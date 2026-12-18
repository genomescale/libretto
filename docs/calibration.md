# Calibrating matching and refitting cutoffs

Calibration uses Cornetto to ask how well a catalog model recovers the learned
profiles on repeat discovery. It needs the original integer count matrix
with a positive burden for each trainer. Cornetto is optional for fixed-cutoff
fitting, matching and specimen refits.

## Start with a discovery result

This small example uses two channels and a single grid value to exercise the
handoff quickly. The short iteration limit can produce convergence warnings.
For scientific work choose settings and a grid before examining the results.

```python
import numpy as np
import cornetto
import libretto

X = libretto.Matrix([[30, 25, 15], [10, 15, 25]], cols=["S1", "S2", "S3"])
C = libretto.Matrix(np.eye(2), cols=["A", "B"])
discovery = cornetto.discover_cohort(
    X, min_rank=1, max_rank=1, replicates=2, seed=17,
    min_iter=2, max_iter=10, check_interval=1,
)
cohort = libretto.calibrate_cohort(
    X, C, discovery=discovery, cleanup=False, grid=[0.001],
)
final = cohort.final
print(final.matching_cutoff, final.refit_cutoff)
print(list(zip(final.panel, final.positive_trainers)))
print(final.active_panel)
```

All inputs have two axes, with mutation channels as rows. Give aligned
channel identities in the same order. The default background cleanup and
optional connected signatures require SBS96 channels. For custom SBS96 row
labels or unnamed SBS96 rows, explicitly declare `channel_system="SBS96"`
after verifying their meaning and order. Connections also require named
catalog entries. For other channel systems use `cleanup=False` and leave
`connections=False`.

## Calibrate one pass

`libretto.calibrate(X, C, ...)` accepts one of the following evidence forms.
Load any saved records before passing them to this API.

| Arguments | Verification |
| --- | --- |
| `discovery=result` | Cornetto checks the selected pass, counts, profiles and de novo exposures against embedded diagnostics. |
| `W=profiles, diagnostics=record` | Cornetto verifies the counts and profiles. An optional `H=exposures` is checked as well. Supply matrices with their original named axes. |
| `W=profiles` | The supplied cohort is assumed to be the full training population. One warning records that membership and settings are unverified. Cornetto supplies current defaults. |

For a two-pass discovery, explicitly choose `pass_name="initial"` or
`pass_name="cleaned"`. For the cleaned pass, supplying the full original
counts verifies the removed columns too. An exact survivor subset with
original names or recorded positions verifies only the selected population.
For instance, use `libretto.Matrix(counts, positions=(0, 2, 3))` for the
three survivors of an unnamed four-column input after removal of position 1.
An anonymous slice loses that information. Invalid evidence stops calibration
before fitting. The catalog is identified independently.

When reading observation counts from disk use
`libretto.read_matrix(path, numeric="integer")`. Count-scale refitting and
calibration commands select the same parser. A named subset must preserve
typed names in order and any supplied positions must match. Unnamed cleaned
counts and separate unnamed cleaned exposures require source positions,
including when removal of the final specimen leaves consecutive positions.
Verification reports `full` for the verified original population or
`selected` for a verified subset. The latter leaves removed counts unchecked.

The searches use `libretto.DEFAULT_GRID` unless given a nonempty, strictly
increasing sequence of finite nonnegative cutoffs. Pass the mode as a
scalar string. `mode="matching"` stops after the first search. The default
`mode="full"` holds the winning ordered panel fixed while evaluating each
refit cutoff. Each evaluation uses all trainers' observed counts, simulates
at their fitted burdens and calls Cornetto once at the observed rank,
including any unmatched components.
The trainer fit permits partial channel support. A later specimen refit
checks coverage across its entire offered panel.

For a fixed target and ordered panel, raising the cutoff preserves every
accepted deletion and rejected addition. A rejected deletion can change
when the cutoff exceeds its loss. An accepted addition can change when
the cutoff reaches its gain. Libretto keeps the last fit for each target
and repeats its search at or above the smallest of these boundaries.
It reuses the fit below that boundary, including its warnings.

Reuse is local to one search and one observed population. The first grid
can reuse each profile's fit to the catalog. Its training panels can change,
so each distinct matching panel gets fresh trainer fits. The second grid
can reuse trainer fits on the winning ordered panel. No simulated cohort
or discovery result is reused.

An explicit `seed` overrides the recorded discovery seed, including when
the override is zero. Profiles supplied alone default to seed 1. The two
searches use separate PCG64 streams that restart for each pass. Duplicate
matching panels use the first occurrence's order and consume no draws.
Every refit cutoff receives a new simulation. `workers` defaults to 1 and
controls parallel work within each Cornetto discovery.

At extreme burdens a very rare channel can be lost during multinomial
sampling. For example, with 95 channels of mass `2**43` and one of mass 1,
the rare channel appeared in about 63% of test draws when first and in
none when last. Before interpreting a study at such scales, compare several
channel orders and seeds with the expected binomial distribution. Check the
effect on calibration and bootstrap estimates. This example establishes no
general burden threshold.

## Interpret and reuse the results

- `result.match` gives the winning decomposition and component cosines.
  `result.panel` retains the complete candidate order for replaying trainer
  fits. `result.positive_trainers` gives one count per candidate, including
  zeros. `result.active_panel` keeps candidates with positive counts.
  Matching-only results leave the refit cutoff, counts and active panel
  unset (`None`).
- `result.matching` and, when run, `result.refitting` contain ordered
  `trials` and zero-based `reference` and `winner` indices. The reference
  is the first candidate with the smallest mean aligned distance. Libretto
  sums the assigned cosine costs with `math.fsum` before dividing by the
  rank, so permutations of the same costs give the same mean. One
  assignment determines both the costs and the component errors. Among
  candidates that pass the recovery comparisons, the candidate with the
  fewest distinct active signatures wins. The largest evaluated cutoff
  breaks ties. A trial records its decision,
  child seed, burden range, alignment, distance, complexity, convergence
  and available probabilities. A duplicate points to its representative.
  Unevaluated statistics are absent.
- `result.diagnostics` records `verification`, `checked`, original
  `observed` evidence, `observed_settings`, effective `fixed_settings`,
  implementation versions, identities and seed origin. `result.warnings`
  includes search and cutoff context for numerical warnings. A failed
  candidate ends calibration with its search and both cutoffs identified.
  An unavailable projection preserves `UnavailableError` and the target.
  An empty panel preserves `NoPanelError`. The underlying exception is
  available as `__cause__`. Failure to represent a simulated count or
  rediscover profiles raises `ArithmeticError` during the affected trial.

`calibrate_cohort` runs one full calibration if no cleaning occurred. When
Cornetto removed specimens, it runs matching only on the initial population
and full calibration on survivors. The returned `initial`, optional
`cleaned` and `final` identify both roles. If calibrated separately,
`libretto.combine_passes(initial, cleaned)` checks common history, removals,
catalog and matching policies before combining them.

The combined command validates the whole cohort once, before either search.
It checks the recorded retention, selection and screen against the available
evidence. It does not repeat the original optimizer or gap simulations.
Both passes must have the same execution identifier. Rerunning with the same
seed creates a new execution. The cleaned active panel must follow the winning
candidate order and agree with positive observed trainer counts. A contradictory
summary stops combination before a recipient panel is built.

Libretto checks each pass against its own observed evidence and compares
every named pass present in both sources, including an unused pass in an
observed cohort. Historical workers, producer, settings and seed must agree.
The workers used for calibration can differ. An identified survivor subset
can omit the fingerprint of the complete original counts. Saving and loading
preserve that omission, the verification scope and the list of checked
matrices. A profiles-only calibration can complete both searches but cannot
participate in verified pass combination.

Publication and reload check the recorded grid, representative links,
both cutoffs, probabilities, reference, winning trial and positive trainer
counts. A matching trial always uses the first grid value as its provisional
refit cutoff. Only a full refit search chooses the final refit cutoff.
Duplicate links can establish which earlier simulation was used. If the
duplicate panel itself is absent, its membership cannot be rechecked
independently. These checks use the available records without repeating
statistics, simulating a cohort or requiring Cornetto to load a result.

`cohort.removed_panels` suggests a panel per removed specimen by augmenting
the final active panel with that specimen's own flagging initial components.
Each entry gives `position`, `specimen`, `components` and `panel`. Choosing
which panel to offer downstream remains a study decision. Calibration never
automatically refits recipients. One simulated cohort per evaluated candidate
leaves sampling variation in the winner, and successful recovery alone
cannot establish biological correctness.

## Saved summaries and earlier runs

A saved single pass includes `calibration.json`. A saved cohort includes
`initial-calibration.json`, `cleaned-calibration.json` when a cleaned pass
exists, and `removed-panels.json`. Check the ordered full panel as well as
the active one when comparing analyses. An earlier run with nearly tied
aligned distances may have chosen a different reference through summation
order. If the reference changes, repeat the affected search and its
downstream analyses because every challenger was tested against that
reference.
