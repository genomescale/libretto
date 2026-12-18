# Matrices, settings and saved analyses

Cornetto and Libretto share `Matrix`, `Record`, `read_matrix` and `fingerprint`
through [Intermezzo](https://github.com/genomescale/intermezzo). You can pass
a matrix directly between the two packages. Each package defines its own
result layout and records the Intermezzo version in
`provenance()["libraries"]["intermezzo"]`.

## Labeled TSV

Use UTF-8 with one header row and one leading label column. The top-left
cell is ignored. Rows are channels for counts, profiles and catalogs.
Columns are specimens, discovered components or references, respectively.
Exposure matrices have components or references as rows and specimens as
columns. There is no implicit transpose. A single target still occupies one
column.

```tsv
channel	S1	S2	S3
a	30	25	15
b	10	15	25
```

Entries must be real, finite and nonnegative. Empty cells and missing values
are errors. Write integer counts as decimal integers. Each integer must be
exactly representable when converted to binary64. The reader parses integer
tokens before conversion. Use distinct nonempty identifiers on each axis.
Labels are strings by default, including headers made up of digits.
Native writers use CRLF record endings and quote tabs, quotes, CR and LF
inside identifiers. Use a TSV reader with quoting enabled. Splitting the
file into lines by hand can split a single label.

### Numeric input

Choose the policy when reading the text. Once a value has been rounded to a
Python float, the original spelling cannot be recovered. The CLIs choose the
policy from the command and effective units after processing any settings file.

| Python keyword to `read_matrix` | Intended data | Behavior for decimal and exponent forms |
| --- | --- | --- |
| `numeric="real"` (default) | Profiles, catalogs, prepared matrices, exposures, Libretto basic fits or proportion inputs | Accept round-tripping binary64 values. |
| `numeric="counts"` | Cornetto original observations | Allow fractional counts and require exact conversion of integral values. |
| `numeric="integer"` | Libretto count-scale refits and calibration | Require whole counts with exact conversion. |

For example, both count modes reject `9007199254740993.0`. Integer mode
also rejects `1.0000000000000001` even though it rounds to 1. All modes
reject a nonzero entry that underflows to zero. Input errors identify the
file and one-based line and column, including the leading label column.
Count columns with integral entries have exact integer burdens. Other
occasional totals use accurate floating-point summation.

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
nonempty string IDs. Labeled burden mappings are a separate input whose
keys must agree with the specimen axis in order.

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
  always include metadata. Libretto preserves supplied target positions
  and leaves positions absent when none were supplied. When unnamed
  references at positions 2 and 5 become coefficient rows, the TSV metadata
  records `"rows": [2, 5]`. The table reader sees explicit integer row IDs.
  The full bundle retains the original unnamed reference axis.
- `"channel_system": "SBS96"` declares the study's interpretation of an
  aligned 96-row matrix. Supply it only after checking that the rows represent
  the full pyrimidine-oriented single-base substitution system in their
  stated order. Row count alone does not establish channel meaning.

`read_matrix(path, metadata=None, *, numeric="real")` accepts an explicit metadata file.
Matrix metadata is separate from the optional `--settings` JSON object.
Settings use Python keyword names with JSON numbers, booleans, arrays and
`null` for disabled or automatic options where supported. Command-line
arguments override settings from that file.
All JSON sources reject repeated keys, including nested keys, before
applying overrides. A saved `$mapping` also rejects repeated typed keys.
Integer 1 and string "1" remain distinct. Omit an optional Libretto
restriction or burden to use its default. Explicit `null` values for
panels, component lists, bases and burdens are errors on the command line
and in settings.

## Result directory and format 2

The CLI checks that the output path is unused before loading inputs or
running an analysis. An existing file, directory or dangling symlink
occupies the path. The same rule applies to the panel command, which
publishes a single JSON file.

`save(result, path)` writes to a private temporary sibling directory and renames it
after all files succeed. Use a new output name. A failed attempt cannot
publish a partial result as complete. On POSIX the result directory keeps
owner-only access (0700) by default. Assign each destination to one writer.
On POSIX a competing empty directory created between the existence check
and rename can be replaced. The Libretto `panel` command publishes a single
closed file by exclusive hard link after validating the request and creating
any missing parents. An existing file or dangling link blocks publication.

| File | Purpose |
| --- | --- |
| `manifest.json` | Package, format, operation, completion flag and SHA-256 file checksums |
| `result.json` | Additional numerical result fields, array references and a digest binding the data to the diagnostics |
| `arrays.npz` | NumPy arrays, read with pickling disabled |
| `diagnostics.json` | Authoritative decision evidence, small numerical fields, provenance, producer package and format |
| TSV and JSON summaries | Selected estimates, axes, panel choices or proposals, depending on operation |

Discovery creates `profiles.tsv` and `exposures.tsv`. Cohorts prefix both
filenames with `initial-` and, if applicable, `cleaned-`. Matching writes
`weights.tsv` and `panel.json`. Refitting writes exposures and fractions.
Single calibration writes `weights.tsv` and `calibration.json` with the
winning panel choices, trainer counts and cutoffs. Cohort calibration
prefixes these names by pass, giving `initial-calibration.json` and, when
applicable, `cleaned-calibration.json`. It also writes `removed-panels.json`
with one suggestion per removed specimen, or an empty list.

Use the producing package's `load(path)` to validate the files and restore
the numerical result. `load_diagnostics(path_to_json)` reads separate evidence.
Matrix fingerprints bind shape, ordered typed axes and logical values, treating
both signs of zero equally. File checksums protect against accidental changes.
They do not authenticate the publisher.

The loaders reconstruct the selected rank, final pass and shared population
history from the recorded evidence. Use the producing package's loader also
for standalone diagnostics so that internal references resolve correctly.
Standalone evidence still requires the specified matrices for verification.
Publication and loading check the fields available at each stage, including
numerical roles, axes and settings. They cannot recover missing observations
or prove that a consistent rewritten history is genuine. Incompatible files
and contradictory solver conventions fail. Older records with different
solver descriptions may need regeneration even within format 2. During
discovery verification, compatible changes to the producer version, Python,
platform or libraries can trigger a reproducibility warning.

To regenerate a previous-format analysis, keep the old directory intact.
Start in a new directory with the original matrices and metadata, effective
settings, root seed and any supplied draws. Repeat discovery, calibration and
refitting as applicable. Compare membership, selected ranks, positive
frequencies, ordered panels and cutoffs before reusing scientific conclusions.
The corrected numerical decisions can change these results.

Seeds, burdens, positions and integer labels are decimal integers. Use a JSON
reader with exact integer support, especially above 2⁵³. Binary64 values in
text use round-tripping decimals. Spreadsheet exports can change identities,
precision or both. Keep the original bundle for replay.
