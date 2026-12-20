# Matrices, settings and saved analyses

Libretto provides its own `Matrix`, `Record`, `read_matrix` and `fingerprint`.
The [data](../src/libretto/data.py), [numerics](../src/libretto/numerics.py)
and [storage](../src/libretto/storage.py) modules are based on
[Intermezzo](https://github.com/genomescale/intermezzo) and ship with
Libretto. The installed package contains everything needed to read a
table, compare matrix identities and restore a Libretto analysis.

## Labeled tables

Use UTF-8 TSV or CSV with one header row and one leading label column. The top-left
cell is ignored. Rows are channels for counts, profiles and catalogs.
Columns are specimens, discovered components or references, respectively.
Exposure matrices have components or references as rows and specimens as
columns. There is no implicit transpose. A single target still occupies one
column. Ordinary tables need no sidecars. Use a `.gz` or `.bgz` extension
for gzip compression. The underlying `.csv` or `.tsv` suffix selects the
delimiter. For other suffixes such as `.txt`, the header and first data
record must identify a single consistent delimiter. Quoted labels may
span lines. For example, these counts have three specimens.

```tsv
channel	S1	S2	S3
a	30	25	15
b	10	15	25
```

A matching catalog could have two signatures with the same channel labels.

```tsv
Type	A	B
a	0.8	0.3
b	0.2	0.7
```

For a refit, `--counts` reads all specimens unless you select one with
`--sample-id`. Every data column represents observed counts, even if its
name ends in `_CI_Low` or `_CI_High`. The pipeline stores interval bounds
in the reconstruction table. Use `--mutation-table FILE --sample-id SAMPLE` to count SBS96
directly from a converted GRITIC TSV. Supply `Ref`, `Alt` and pyrimidine-oriented
`Context` such as `ACA>T`. A `Sample_ID` column, when present, must agree.
The CLI checks alleles on either strand, warns and skips ambiguous flanks,
and rejects missing or malformed contexts. The pipeline has additional
conversion records to authorize omissions.

Entries must be real, finite and nonnegative. Empty cells and missing values
are errors. Write integer counts as decimal integers. Each integer must be
exactly representable when converted to binary64. The reader parses integer
tokens before conversion. Use distinct nonempty identifiers on each axis.
Labels are strings by default, including headers made up of digits.
Native matrix writers use CRLF record endings and quote tabs, quotes, CR and LF
inside identifiers. Use a TSV reader with quoting enabled. Splitting the
file into lines by hand can split a single label.

### Numeric input

Choose the policy when reading the text. Once a value has been rounded to a
Python float, the original spelling cannot be recovered. The CLI uses `counts`
for original observations and `real` for other matrices.

| Python keyword to `read_matrix` | Intended data | Behavior for decimal and exponent forms |
| --- | --- | --- |
| `numeric="real"` (default) | Profiles, catalogs, prepared matrices and exposures | Accept round-tripping binary64 values. |
| `numeric="counts"` | Libretto original observations | Allow fractional counts and require exact conversion of integral values. |
| `numeric="integer"` | Optional stricter input check for whole counts | Require whole counts with exact conversion. |

For example, both count modes reject `9007199254740993.0`. Integer mode
also rejects `1.0000000000000001` even though it rounds to 1. All modes
reject a nonzero entry that underflows to zero. Input errors identify the
file and one-based line and column, including the leading label column.
Count columns with integral entries have exact integer burdens. Other
occasional totals use accurate floating-point summation.

Preserve both axes when passing a labeled table to Python. For a DataFrame
use `li.Matrix(df.to_numpy(), rows=df.index, cols=df.columns)`. Align the
catalog and observations in the same channel order first. Passing the
table directly risks losing identifiers and is rejected. Use `df.to_numpy()`
alone only when you intend a positional comparison.

The Python matrix constructor accepts dense real data and SciPy sparse
matrices or arrays reporting canonical indices, including CSR, CSC, BSR and
canonical COO. Convert unsupported representations explicitly only after
checking for duplicate coordinates and missing observations. A masked
entry invalidates the input even when its stored value is zero. Implicit
sparse zeros represent observations. All-false masks are allowed.

Supply Python or NumPy integers and floats, or exact rational values such
as `fractions.Fraction`. Boolean values, numeric strings, complex values
and objects with only a conversion method are invalid entries. A genuine
fraction such as 1/2 is valid on a real scale. Conversion rejects a nonzero
exact value lost to zero or rounded to a different whole number, including
an integral count that loses a unit. Existing binary64 arrays are checked
on their stored values.

Pass labels and positions in order, for example as a list, range or
one-dimensional unmasked array. Sets, mappings, booleans, duplicate IDs
and missing labels cannot identify an axis. Use distinct integer or
nonempty string IDs. The CLI reorders a labeled catalog to match
the target's channel order, preserving the reference order. The Python
analysis functions require identical channel labels and order. A named target with an unnamed catalog, or the
converse, is invalid.

## Optional metadata

To preserve integer identifiers, unnamed axes, original specimen positions
or a channel declaration, place a JSON object at the matrix filename plus
`.json`. For example, the table above could have a `counts.tsv.json` file
containing the following object.

```json
{"rows": ["a", "b"], "cols": ["S1", "S2", "S3"], "positions": [0, 2, 3]}
```

- Omit an axis key to read labels as strings. Supply a JSON array to preserve
  typed names. For headers `1` and `1`, use `"cols": [1, "1"]` to distinguish
  an integer name from a string.
- Use `null` for an originally unnamed axis. A positional axis is numbered
  from zero. For an unnamed survivor subset use `"cols": null` together with
  `"positions": [0, 2, 3]` and TSV headers `0`, `2`, `3`. This records the
  original positions instead of numbering the subset again.
- The rendered labels in the table must agree with the metadata in order.
  Positions are distinct nonnegative integers. A numeric specimen name
  remains independent of its position.
- For discovery, supply positions in increasing order. For example, column
  names `["Z","B","A","Y"]` at positions `[10,20,30,40]` lose position
  20 when the second specimen is removed. The source columns at offsets
  0, 2 and 3 yield names Z, A and Y at positions 10, 30 and 40. Use those
  source positions on unnamed survivor inputs, including separate exposures.
  If supplied on named inputs they must agree as well. Exported matrices
  always include metadata. Standalone matching and refitting preserve the
  supplied target positions. Discovery reports the position of each
  specimen in its original population.
- `"channel_system": "SBS96"` declares the study's interpretation of an
  aligned 96-row matrix. Supply it only after checking that the rows represent
  the full pyrimidine-oriented single-base substitution system in their
  stated order. Automatic matching cleanup assumes SBS96 for an undeclared
  96-channel system. Declare a different system or explicitly disable
  cleanup when those rows represent something else.

`read_matrix(path, metadata=None, *, numeric="real")` accepts an explicit metadata file.
Matrix metadata is separate from the optional `--settings` JSON object.
Settings use Python keyword names with JSON numbers, booleans, arrays and
`null` for disabled or automatic options where supported. Command-line
arguments override settings from that file.
All JSON sources reject repeated keys, including nested keys, before
applying overrides. A saved `$mapping` also rejects repeated typed keys.
Integer 1 and string "1" remain distinct.

Both `discover` and `cohort` require `--catalog`, even for a single fixed
rank. Supply the catalog separately from `--settings`. Each reference
needs a positive column total. Together the references must cover every
channel, and prediction requires at least two channels. The standalone
`match` and `refit` commands accept their settings directly on the command
line.

## Result directory

The installed package supplies `diagnostics.producer.version`. The result
has no independent version number. `diagnostics.methods` identifies what ran.
Discovery pools rank one, fits Cornet at higher ranks, projects exposures
by NNLS, matches and refits by sparse KL, and uses multiplicative updates
for channel prediction. Cohorts also record Gini screening. Isolated
operations report just their own methods.

Libretto checks `--output-dir` before reading inputs or running an analysis.
An existing file, directory or symbolic link, including a dangling link,
blocks the run. Libretto checks the destination again when saving.

`save(result, path)` writes to a private temporary sibling directory and renames it
after all files succeed. Use a new output name. A failed attempt cannot
publish a partial result as complete. On POSIX the result directory keeps
owner-only access (0700) by default. Assign each destination to one writer.
On POSIX a competing empty directory created between the existence check
and rename can be replaced.

| File | Purpose |
| --- | --- |
| `manifest.json` | Package, operation, completion flag and SHA-256 file checksums |
| `result.json` | Additional numerical result fields, array references and a digest binding the data to the diagnostics |
| `arrays.npz` | NumPy arrays, read with pickling disabled |
| `diagnostics.json` | Decision evidence, small numerical fields, method names and software provenance |
| TSV and JSON summaries | Selected estimates, axes, panel choices or proposals, depending on operation |

For each replicate, `screen_error` is the initial winner's total before
restarts. `total_error` describes the final winner on the original counts.
`internal_error` describes its prepared data fit. Rank-level specimen errors
stay in the diagnostics. `--retain-fits` (`detail=True`) also stores each
winner's `sample_errors` and `internal_sample_errors` in `arrays.npz`. Read
them through `rank.fits[i]`. Standalone fits retain their specimen errors.

### Result tables

The following names apply to a single discovery pass. A CLI
`--cohort-id` adds `COHORT_` before the names below. For a cohort, every
table has the prefix `initial_` or, if a second pass runs, `cleaned_`.
Read the matching `.tsv.json` metadata alongside each table to preserve
the axis identities.

| Filename | Rows × columns | Contents |
| --- | --- | --- |
| `profiles.tsv` | Channels × de novo components | Selected consensus `W` |
| `exposures.tsv` | Components × specimens | Original-scale NNLS exposures `H` |
| `raw_matches.tsv` | References × components | Sparse KL mixtures `match.raw_B` before cleanup |
| `matches.tsv` | References × components | Final mixtures `match.B`. Any positive entry places its reference in the panel. |
| `named_exposures.tsv` | References × specimens | Expected counts `refit.E` on the selected panel |
| `fractions.tsv` | References × specimens | Estimated fractions of each observed burden, `refit.fractions` |
| `channel_loss.tsv` | Tested ranks × specimens | Paired held-out Poisson deviance averaged over 100 channel partitions |
| `rank_selection.tsv` | One row per tested rank | Selection flag, how many replicates survived and how many of those converged, number of restart medoids, mean channel deviance and panel size. |

All reference tables keep the full catalog order, including zero rows.
Channel loss has one row per
rank even if two ranks gave identical panels. Average that row to recover
the corresponding entry of `selection.channel_deviance`. Each pass records
the number of paired splits in `selection.channel_partitions` and their seed
in `settings.channel_seed`. Verification requires the recorded partition
count to agree with the method. The numerical result also records the
panel at every rank and the winning
`match.panel` in catalog order.

Standalone `fit` writes profiles and exposures. `match` writes both match
tables. Pass its directory as `--match DIR` to `refit` to restrict the
latter to that panel. The CLI checks the saved catalog fingerprint and
channel system. Refitting writes named exposures and fractions. The
`screen` command writes `proposals.json`.

### Specimen outputs

For one specimen with a scheduler-safe ID matching
`[A-Za-z0-9_][A-Za-z0-9_.-]*` (up to 206 characters, excluding reserved device stems and trailing dots), `refit` prefixes
tables with the sample ID and writes the following additional products.
Native matrices preserve typed labels. In plain specimen tables all labels
must remain unique as text on their axis. Reference names or a specimen ID
that collide with the fixed `Mutation_Type` header cause export to fail
before publication. The same applies to the integer `1` and text `"1"` when
both appear on the same plain axis.

| File | Contents |
| --- | --- |
| `SAMPLE_signature_exposures.tsv` | One row per reference, including zeros, with `Signature`, `Assigned_Mutations`, `Fraction`, `Assigned`. |
| `SAMPLE_signature_assignment.json` | Selected signatures, KL penalty, catalog name and digest, fitted burden and cosine similarity. Set `--catalog-name` to override the file stem after removing any compression suffix. |
| `SAMPLE_SBS96_counts.tsv` | Observed counts by mutation type. |
| `SAMPLE_SBS96_assignment_probabilities.tsv` | Signature probabilities conditional on the channel. At zero fitted mass, use the specimen fractions. |
| `SAMPLE_SBS96_reconstruction.tsv` | Observed and fitted channel counts, and their difference (observed minus fitted). |

Other channel systems use `channel` in place of `SBS96`. These are point
estimates. The pipeline can additionally bootstrap specimen-level
uncertainty. Zero-burden inputs have all-zero exposures and no cosine
similarity. SIGTIC requires at least one positive exposure.

CLI commands also write `libretto_diagnostics.json` with the same ID prefix,
when supplied. This run report lists inputs, settings, methods, warnings, analysis
products and elapsed seconds. `--no-diagnostics` omits the report. The
native `diagnostics.json` contains the scientific evidence required by
`load` and is always part of the bundle.

### Loading and checking results

Use `libretto.load(path)` to validate the files and restore
the numerical result. `load_diagnostics(path_to_json)` reads separate evidence.
Matrix fingerprints bind shape, ordered typed axes and logical values, treating
both signs of zero equally. File checksums protect against accidental changes.
They do not authenticate the publisher.

The loaders reconstruct the selected rank, final pass and shared population
history from the recorded evidence. Standalone evidence still requires the specified matrices for verification.
Publication and loading check the fields available at each stage, including
numerical roles, axes and settings. They cannot recover missing observations
or prove that a consistent rewritten history is genuine. Incompatible files
and contradictory method records fail. Discovery verification can warn
when the package, Python, platform or numerical library versions differ.

Within one pass, identical panels must have identical per-specimen channel
losses. Screen proposals must agree with the recorded component traces.
Standalone screening proposes removals and always retains all specimens.
Checking X, W and H establishes the identity of the supplied matrices.
Independent validation of named assignments requires the original catalog
and observations. Routine loading does not repeat the sparse KL search.

Seeds, burdens, positions and integer labels are decimal integers. Use a JSON
reader with exact integer support, especially above 2⁵³. Binary64 values in
text use round-tripping decimals. Spreadsheet exports can change identities,
precision or both. Keep the original bundle for replay.
