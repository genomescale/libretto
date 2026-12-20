# Average-linkage comparisons

These comparisons concern individual profiles. The separate
[Ward tree](../libretto-clean-room-specification.md#restart-medoids)
groups whole fits for restarts. The default catalog workflow uses the
medoid alignment described below.

Both hierarchical consensus and consistency use the same merge rule in
[`_hierarchy`](../src/libretto/selection.py). The inputs are the binary64
pairwise distances. The rule compares their mathematical means. It makes no
claim about the precision of an upstream profile or cosine calculation.

For clusters A and B the mean is the sum of cross distances divided by
`size(A) × size(B)`. Each cluster's key is its smallest original profile
index. At equality the lexicographically first ordered pair of keys wins.
Each merge counts separately. These rules apply to every observed and
reference tree and agree with the [tie example](../libretto-clean-room-specification.md#ties-in-grouping-and-alignment).

## Comparing nearly equal costs

The working matrix stores binary64 cross sums below the diagonal and their
means above it. A merge adds cross sums. The same sum supplies the new
within-group dispersion term. A cached neighbor is the nearest active
cluster in the upper triangle of its row. Changes to a cached pair force
a new scan. Other rows need only compare a newly available candidate.

When a custom distance exceeds the largest binary64 value divided by
`n²`, a common power of two scales down the working matrix. This leaves
room to add the pair costs before dividing by group size. Dispersion is
returned in the original units and must be finite. Close comparisons and
zero checks still consult the original distances, including subnormals.

An original distance passes through fewer than `n` nonnegative additions
and one division for `n` profiles. The implementation allows
`4 × n × eps` relative uncertainty in a comparison and at least the
smallest positive normal number in absolute uncertainty for underflow.
Inside this range the original terms determine the winner. If both sets of
cross distances are constant, their two values suffice. This includes
singleton pairs and many duplicate profiles. A proven zero in ascending
key order can end the scan early.

For other close candidates, the compiled kernel traverses each cluster's
circular member list and accumulates exact integer digits for the two cross
sums. A finite nonnegative binary64 value has a 53-bit significand and
`frexp` exponent from −1073 to 1024. In units of 2⁻¹¹²⁶ the first bit of
the significand starts at offset `exponent + 1073`, so 2150 bits cover all
inputs. Two further 63-bit factors cover the number of terms and the
opposite pair count. Each digit width leaves room to sum or multiply by
the larger count in a signed 64-bit word. Comparing the two cross products
from the highest digit down resolves the ordering without rounded division.
This scratch space is used only for that comparison.

## Regression checks

From the workspace root run
`.venv/bin/python -m pytest -q libretto/tests/test_linkage.py libretto/tests/test_selection.py`.
The [direct oracle](../tests/test_linkage.py) revisits original pairs at
each merge. It checks both one-step perturbations of a six-profile tie,
discrete distances, a difference below the subnormal step and all 52 trees
in a controlled discovery (consensus, observed consistency and 50
references). In that experiment the corrected supports are (5, 15), the
estimated group count is 3 and discovery selects rank 1. The previous
rounded recurrence selected rank 2. This demonstrates a possible decision
change on controlled inputs. Its frequency in actual cohorts is unknown.

## Aligning consensus profiles

For `medoid`, `first` and `mst` consensus, each row initially chooses its first
minimum-cost column. If these columns are distinct, the assignment
attains the sum of the row minima. Every optimum must attain every row
minimum, so this choice is also lexicographically first. A column
collision invokes the exact assignment solver. The `first` method applies
each assignment directly to the first fit. The `mst` method retains
exact edge weights and stops adding edges once the tree is connected.
The `medoid` method computes the mean cost of a minimum assignment between
each pair of surviving winners. The fit with the smallest sum of those
costs supplies the rows for direct alignment, with ties going to the
earliest replicate. Reorder the final groups by their member in the first
retained replicate. The [medoid tests](../tests/test_medoid.py) check both
anchor selection and group order.

## Warm measurements

On macOS 26.7.3 arm64, Python 3.12.2, NumPy 2.5.5 and Numba 0.68.1, the
following times are medians in milliseconds. Each individual tree used
precomputed distances. The consistency searches include distance evaluation
for the observation and all 50 references, with one BLAS thread and rank
limit 20. Counts refer to comparisons requiring integer digits.

| 400-profile input | Earlier tree | New tree | Earlier search | New search | Exact comparisons per tree / search |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent profiles | 1.03 | 1.32 | 116 | 138 | 0 / 0 |
| 20 profiles repeated 20 times | 0.45 | 0.43 | 110 | 127 | 0 / 0 |
| Identical profiles | 0.41 | 0.30 | 71 | 67 | 0 / 0 |
| Custom distances 0, 1 or 2 | 0.81 | 4.19 | — | — | 3,852 / — |

The earlier recurrence missed the decision cases above. A trial resolving
ambiguous means with Python fractions took about 90 ms per discrete tree.
That case motivated the compiled comparison. The uniformity flags add one
byte per matrix entry and the member lists one index per profile. Timing
varies with system load and the frequency of close comparisons.

To repeat the timings, run the following with `.venv/bin/python`. For
comparison counts, run the same inputs separately using
`_hierarchy.py_func` and `_precedes.py_func` with a counter around
`_exact_precedes`. Exclude that instrumentation from timings.

```python
from statistics import median
from timeit import repeat
import numpy as np
from threadpoolctl import threadpool_limits
from libretto.selection import _hierarchy, consistency, distances

def warm_ms(f, n):
    f()
    return 1000 * median(repeat(f, number=1, repeat=n))

rng = np.random.default_rng(115)
P = rng.dirichlet(np.full(96, .1), 400).T
with threadpool_limits(limits=1, user_api="blas"):
    for W in (P, np.repeat(P[:, :20], 20, axis=1), np.ones_like(P)):
        D = distances(W)
        print(warm_ms(lambda: _hierarchy(D), 15),
              warm_ms(lambda: consistency(W, "cosine", 20, np.random.default_rng(116)), 5))
    upper = np.triu(rng.integers(0, 3, (400, 400)).astype(float), 1)
    D = upper + upper.T
    print(warm_ms(lambda: _hierarchy(D), 15))
```
