# How Libretto works

**From a learned mutation pattern to a reference panel, patient exposures and uncertainty**

17 December 2026 · [Libretto implementation](src/libretto/) · [Specification](libretto-clean-room-specification.md) · [Methods and evidence](#what-the-evidence-establishes)

A cohort study recovers two mutational signatures. Both match the reference catalog cleanly. In one tumor the fitted exposure of the second signature is zero. When the researcher resamples the same tumor, the signature appears in 16 of 100 fits. Which result should go in the study?

Keep both. The first answers which references the model uses to fit the observed counts. The second tells us how often the selection survives a particular resampling experiment. To see how these answers can coexist, we will follow two tumors through the calculation, down to the single count that changes a decision.

[Libretto](README.md) is an independent, from-scratch implementation of the likelihood-based sparse fitting methods introduced in [MuSiCal](https://doi.org/10.1038/s41588-024-01659-0). It can work directly with a catalog or use Cornetto for simulation-based calibration. For a comparison with the original algorithms and software, see [How MuSiCal and Libretto differ](libretto-method-comparison.md).

| Start with a research question | Follow the computation |
|---|---|
| [Which quantities are being estimated?](#from-discovery-to-a-reference-catalog) | Counts, learned profiles, reference signatures, weights and exposures |
| [Why fit the same tumor twice?](#why-the-original-counts-matter) | A two-patient example and the limits of multiplying fitted matrices |
| [How does one reference enter or leave?](#how-libretto-fits-one-spectrum) | Nonnegative least squares, a likelihood score and a worked search |
| [Which references will a patient be offered?](#how-profile-matches-become-a-panel) | Background cleanup, connections and the order of candidates |
| [How much of a tumor or a channel belongs to a signature?](#from-exposures-to-mutation-assignments) | Fractions, channel assignments, residuals and coverage |
| [How often would the answer change?](#what-a-bootstrap-frequency-measures) | A count boundary, an exact probability and percentile intervals |
| [Which cutoffs recover patterns like the ones observed?](#how-calibration-tests-the-cutoffs) | Simulated cohorts, fixed-rank rediscovery, alignment and selection |
| [What happens to a tumor excluded at discovery?](#which-panel-should-a-new-patient-receive) | Training panels, active references and two-pass discovery |
| [How can I compare two analyses?](#how-to-compare-two-refits) | A runnable sensitivity analysis and an audit of a saved run |
| [What sets the cost?](#what-determines-runtime-and-memory) | Projection counts, bounded reuse, memory and measured costs |
| [What can I report about a patient?](#from-a-fit-to-a-biological-claim) | Interpretation, alternative explanations and supporting evidence |

## From discovery to a reference catalog

### Three kinds of column

A tumor's **spectrum** is a column of observations. In the SBS96 representation a channel such as `T[C>T]A` counts substitutions of C by T with a T immediately before the affected base and an A immediately after it, using the strand convention that puts C or T in the center. Summing the column gives the mutation burden in the territory and variant set being analyzed.

A **learned profile** is a distribution over the same channels. Discovery estimates profiles from the cohort. A **reference profile** is also a distribution, supplied in advance from a catalog such as [COSMIC](https://cancer.sanger.ac.uk/signatures/sbs/). The same numerical column can play either role. Its origin changes the question the analysis can answer.

For example, [SBS2 and SBS13 are associated with APOBEC mutagenesis](https://doi.org/10.1038/s41586-020-1943-3). If their activities tend to rise together across a cohort, discovery may produce a component that resembles a mixture of both. **Matching** asks which catalog profiles can represent that component. **Refitting** asks how much each offered reference can contribute to the counts in a particular tumor. A patient can use a different mixture from the cohort component.

| Symbol | Dimensions | Contents | Where to find it |
|---|---:|---|---|
| $X$ | $F\times N$ | Mutation counts in $F$ channels for $N$ specimens | Observed input |
| $W$ | $F\times K$ | $K$ profiles learned by discovery | `discovery.W` for one pass |
| $C$ | $F\times J$ | $J$ reference profiles, in catalog order | Catalog input |
| $B$ | $J\times K$ | Reference weights for each learned profile | `match.B` |
| $H$ | $J\times N$ | Reference exposures fitted to the specimens | `refit.H` |
| $Z$ | $F\times N$ | Reconstructed spectra $CH$ | `refit.reconstruction` |

Here $H$ always refers to **catalog** exposures. We will write $H^{(d)}$ for the $K\times N$ exposures from discovery. A column of $CB$ approximates a unit-mass profile. A column of $CH$ usually approximates a spectrum containing hundreds or thousands of mutations. Identical numbers on those two scales have different meanings.

### What must agree before fitting?

A probability in row 17 of the catalog must refer to the same event as a count in row 17 of every target. Two matrices can have 96 rows each and disagree at every position. When rows have labels, Libretto checks their identity and order. Unnamed rows put responsibility for alignment on the analyst. A declaration such as `channel_system="SBS96"` records an already verified convention. It cannot rearrange channels or infer missing labels.

Check that the reference profiles and counts describe comparable opportunities for observing mutations. Whole-genome and targeted sequencing can sample different proportions of the underlying sequence contexts. Changing the catalog, its genome build or its opportunity adjustment can therefore change which references win. Libretto uses the supplied probabilities, with a small tolerance for rounding in their unit sums. It performs no automatic adjustment for the sequenced territory. Record the catalog release and any transformation along with the ordered axes. See [input checks](src/libretto/fitting.py#L44-L94) and [matrix formats](docs/files.md#labeled-tsv).

### Four ways to use the same calculation

| Operation | Target | Candidate references | Main result |
|---|---|---|---|
| [`fit`](src/libretto/fitting.py#L554-L559) | Any nonnegative spectrum with positive total | Full catalog or an ordered panel | Sparse coefficients and fit diagnostics |
| [`match`](src/libretto/fitting.py#L561-L565) | Each column of $W$ | Full catalog | A decomposition and one ordered panel across components |
| [`refit`](src/libretto/fitting.py#L689) | Each column of $X$ | Full catalog or an ordered panel | Exposures, fractions, channel assignments and optional uncertainty |
| [`calibrate`](src/libretto/calibration.py#L261) | A training cohort and its discovered profiles | Panels proposed by matching | Cutoffs, matching weights, candidate panels and the evidence for choosing them |

The first three operations work without Cornetto. A fixed-panel study can begin directly with `refit`. A study that wants to ask whether its panel can reproduce the patterns it discovered needs both the original counts and the learned profiles. [How Cornetto works](https://github.com/genomescale/cornetto/blob/main/how-cornetto-works.md#how-cornetto-chooses-the-number-of-signatures) explains how discovery chooses the number of profiles and forms a consensus.

```mermaid
flowchart TD
    X["Observed spectra X"] --> D["Cornetto discovery"]
    D --> W["Learned profiles W"]
    W --> M["Match profiles"]
    C["Reference catalog C"] --> M
    M --> B["Matching weights B"]
    M --> P["Ordered candidate panel"]
    P --> R["Refit each patient"]
    C --> R
    X --> R
    R --> H["Exposures H and channel assignments"]
    R --> U["Optional specimen bootstrap"]
    U --> F["Positive frequencies and intervals"]
```

## Why the original counts matter

### Two patients and two references

Use two abstract channels to keep the arithmetic visible. The reference catalog and the two observed spectra are

$$
C=\begin{pmatrix}0.8&0.2\\0.2&0.8\end{pmatrix},
\qquad
X=\begin{pmatrix}794&740\\206&260\end{pmatrix}.
$$

Call the references A and B. Both patients have 1,000 mutations. For the moment suppose discovery recovered the profiles exactly, $W=C$, and the exposures

$$
H^{(d)}=\begin{pmatrix}990&900\\10&100\end{pmatrix}.
$$

Multiplication shows that $WH^{(d)}=X$. Each learned component matches one reference exactly, so $B$ is the identity matrix. Multiplying $BH^{(d)}$ would assign ten mutations to B in the first patient. What does a fresh refit do?

Run the following in an environment with Libretto installed. The two-channel example uses `cleanup=False` because the background cleanup thresholds are defined for SBS96.

```python
import numpy as np
import libretto as li

catalog = li.Matrix([[.8, .2], [.2, .8]], cols=["A", "B"])
learned = li.Matrix(catalog.values, cols=["u", "v"])
counts = li.Matrix([[794, 740], [206, 260]], cols=["one", "two"])

matched = li.match(learned, catalog, cleanup=False)
result = li.refit(counts, catalog, panel=matched.panel,
                  cutoff=.001, draws=100, seed=1, retain_draws=True)

print(matched.panel, result.selected)
print(result.H)
print(result.bootstrap.frequencies)
```

| Quantity | Patient one | Patient two |
|---|---:|---:|
| B exposure by matrix multiplication | 10 | 100 |
| References selected by refitting | A | A, B |
| Fitted exposure of A | 994.71 | 900 |
| Fitted exposure of B | 0 | 100 |
| B positive in 100 resamples | 16 | 100 |

These are constructed spectra. The two-column discovery is a premise of the example. We will run an actual discovery [later](#a-small-end-to-end-calibration). The bootstrap values use NumPy 2.5.5 with the recorded seed.

### Why multiplying the two fits answers a different question

$CBH^{(d)}$ describes a reconstruction obtained by replacing each discovered component with its reference mixture. This fixes the composition of that component across the cohort. If one learned component splits into two catalog profiles in a 3:1 ratio, every patient receiving that component inherits the 3:1 ratio for that contribution.

Libretto uses matching to choose **eligible columns**, then goes back to each observed spectrum. Those spectra usually have residuals from discovery, and the matches themselves can be imperfect. Refitting can use those residuals and can choose different ratios. In our exact example neither kind of residual exists. The difference comes entirely from one other choice. Each additional reference must earn its place in the patient's model by improving a score.

## How Libretto fits one spectrum

### Estimate the coefficients for an offered subset

Fix a target $x$ with total $t=\sum_f x_f>0$. It can be a tumor spectrum or a learned probability profile. Let $S$ be an ordered subset of the offered references and $C_S$ the corresponding columns. The [projection](src/libretto/fitting.py#L252-L275) solves a nonnegative least-squares problem, usually abbreviated NNLS.

$$
h_S=\arg\min_{h\geq 0}\lVert x-C_Sh\rVert_2^2,\qquad
z_S=C_Sh_S,\qquad s_S=\sum_f z_{S,f}.
$$

Think of all mixtures of two references as a wedge with an edge along each reference. A point inside the wedge can be reconstructed exactly. A point beyond one edge projects onto the edge, giving zero to one reference. In many dimensions, a projection onto a face can leave many coefficients at zero.

NNLS gives each channel the same weight in the sum of squared residuals. It allows fractional exposures. It also allows the fitted total $s_S$ to differ from the observed total $t$. If the panel contains only A, the scalar solution for patient one is

$$
h_A=\frac{0.8(794)+0.2(206)}{0.8^2+0.2^2}
=\frac{676.4}{0.68}\simeq 994.71.
$$

The fitted counts are about $(795.76,198.94)$. Simply setting B to zero in the two-reference solution would have left A at 990. **Every changed basis needs its own projection.** The other coefficients can move when one reference leaves.

### Score the shape of the reconstruction

To compare subsets, Libretto asks how well each projected spectrum explains the relative frequency of the observed channels. For $s_S>0$, the [score](src/libretto/fitting.py#L277-L282) is

$$
u_f=\max\left(\frac{z_{S,f}}{s_S},10^{-16}\right),\qquad
q_f=\frac{u_f}{\sum_g u_g},\qquad
\ell(S;x)=\sum_f\frac{x_f}{t}\log q_f.
$$

The natural logarithm puts differences in **nats per mutation**. The floor keeps the score finite if a trial predicts zero in an occupied channel. Renormalization keeps $q$ a distribution. The stored reconstruction still contains the actual fitted intensities, including any zeros. A projection of zero total mass cannot be turned into a distribution this way.

The multinomial log likelihood for an integer spectrum contains a combinatorial term that is constant across candidates. Dividing the remaining part by $t$ gives the expression above. It also works as a weighted mean log probability when $x$ is itself a profile. For $p=x/t$ we can write

$$
\ell(S;x)=\sum_{f:p_f>0}p_f\log p_f-D_{\rm KL}(p\Vert q).
$$

Thus higher scores correspond to a smaller Kullback–Leibler divergence for this fixed target. NNLS first chooses coefficients by squared error. The likelihood then **compares those projections**. In particular, the likelihood never gets to choose different coefficients within a trial.

When the target doubles, an NNLS optimum doubles with it. The estimated channel probabilities and the score stay the same in exact arithmetic. This explains how the same search can operate on a unit profile and on a tumor with thousands of mutations. Sampling variability still depends on the burden. Ten observations at proportions $(0.8,0.2)$ give a different basis for uncertainty than ten thousand observations at the same proportions.

### When is B worth keeping?

For patient one, A and B together reconstruct the empirical proportions $(0.794,0.206)$ exactly. Dropping B leaves the shape $(0.8,0.2)$. The loss is

$$
\ell(AB;x)-\ell(A;x)
=0.794\log\frac{0.794}{0.8}+0.206\log\frac{0.206}{0.2}
\simeq 0.00011167.
$$

The default cutoff is $0.001$. The reduction in fit is small enough to drop B. For patient two the corresponding calculation uses $(0.74,0.26)$ and gives about $0.0105$ nats per mutation. That patient keeps B. The cutoff applies to the change in score, so a rule such as “drop every exposure below 20 mutations” would describe a different analysis.

### Search in both directions

[The search](src/libretto/fitting.py#L285-L342) starts with every strictly positive coefficient from the full offered fit. At each iteration it makes up to two moves.

1. **Deletion.** With at least two members in $S$, try leaving each one out in turn. Take the smallest loss $\ell(S;x)-\ell(S\setminus\{j\};x)$. Delete that member only if the loss is strictly smaller than the cutoff.
2. **Addition.** From the resulting set, try each absent member, including any just removed. Take the largest gain $\ell(S\cup\{j\};x)-\ell(S;x)$. Add that member only if the gain is strictly larger than the cutoff.

An exact tie between candidates goes to the first in the original offered order. A gain or loss equal to the cutoff leaves the set unchanged in that direction. An iteration with no move ends the search. An immediate reversal or reaching 1,000 iterations without settling is a calculation failure.

The difference between the two objectives matters here. A loss can be negative. Adding a column always leaves the previous least-squares solution feasible, yet the new least-squares optimum can have a worse likelihood score. The greedy search also examines just one deletion and one addition at a time. It offers no certificate that it found the best subset among all possible subsets.

### How a signature that started at zero can enter

Here is a case where the forward step changes the conclusion. The [worked search](libretto-clean-room-specification.md#a-signature-initially-at-zero-enters-the-fit) has three channels, three reference columns A, B and C, and cutoff $0.005$.

$$
x=\begin{pmatrix}21\\7\\14\end{pmatrix},\qquad
C=\frac{1}{12}
\begin{pmatrix}
3&1&1\\
7&5&6\\
2&6&5
\end{pmatrix}.
$$

The full coefficients are $(15,15,0)$ and the fitted counts are $(5,15,10)$. Start with AB.

| Step | Trials in offered order | Decision |
|---|---|---|
| Delete from AB | Lose 0.24181 without A or 0.00262 without B | Delete B |
| Add to A | Gain 0.00262 with B or 0.00629 with C | Add C |
| Delete from AC | Lose 0.27586 without A or 0.00629 without C | Keep both |
| Add to AC | Gain −0.00367 with B | Stop at AC |

The last coefficients are $(20,0,8)$. The squared error rose from 336 to 364, while the score improved from about −1.37761 to −1.37394. A backward-only search would have stopped at A. A method that permanently excluded coefficients starting at zero would never have tried C.

```python
import numpy as np
import libretto as li

three = li.Matrix(np.array([[3, 1, 1], [7, 5, 6], [2, 6, 5]]) / 12,
                  cols=["A", "B", "C"])
fit = li.fit([21, 7, 14], three, cutoff=.005)
print(fit.H[:, 0])
for action, j, change in fit.diagnostics.fits[0].moves:
    print(action, fit.offered[j], change)
```

The move index refers to the ordered panel. If a study restricts the panel to a permuted subset of a larger catalog, `fit.offered[j]` is the identity to report. Rows of `fit.H` still follow the full catalog.

### What does an exact zero mean numerically?

Let $r=x-z$. Within the basis offered to an NNLS solve, each active column at the optimum has $c_j^\top r=0$ and each inactive column has $c_j^\top r\leq 0$. A positive value for an inactive column means that increasing its coefficient a little could improve the projection. Columns left out of this trial need not satisfy either condition. These optimality conditions help distinguish two situations that look similar in rounded output.

- **One answer lies close to a boundary.** A tiny computed coefficient may represent an exact zero, or a computed zero may hide a small positive value. A mistaken sign can change the starting set and all later moves.
- **Several answers are equally good.** If two catalog columns are identical, assigning their combined weight to either gives the same reconstructed spectrum. Additional decimal places cannot tell us which biological label is responsible.

Intermezzo's [numerical check](https://github.com/genomescale/intermezzo/blob/main/src/intermezzo/numerics.py#L219-L272) uses the residual, margins of inactive columns and conditioning of the active basis. For disputed supports the [refinement](https://github.com/genomescale/intermezzo/blob/main/src/intermezzo/numerics.py#L36-L131) treats the supplied binary64 values as exact rational numbers. It can report alternative supports. An ill-conditioned fit can also give a rare occupied channel a poor relative intensity estimate even with the correct coefficient signs. The [rare-channel tests](tests/test_sparse_scores.py) show why some score-only trials need a second check.

There is a scientific trade-off here. A coefficient of $10^{-11}$ expected mutations is negligible as a contribution to a tumor's burden. Its sign can still determine whether a reference competes in an earlier deletion, triggers a partner or counts toward a bootstrap frequency. Libretto protects those decisions without setting a universal minimum exposure. Numerical precision about the supplied matrix says nothing about uncertainty in the underlying catalog probabilities.

## How profile matches become a panel

### Direct matches and weak background contributions

Matching uses one learned profile $w_k$ at a time. After sparse selection and a final solve, many references can have small positive weights. A broad, weak background component may make a profile a little easier to reconstruct while adding a reference to every patient's panel. MuSiCal introduced a cleanup step for this problem. In Libretto it is enabled by default for matching and requires SBS96 channels.

Write $b_j$ for a fitted weight in one component and $v_f=C_{fj}b_j$ for the corresponding channel contributions. For $0<b_j<1$, [cleanup](src/libretto/fitting.py#L345-L359) measures

$$
m_j=\sum_{f:v_f>0.01}v_f,\qquad
r_j=\frac{\max_f v_f}{\max_f w_{fk}}.
$$

A reference is marked for removal when **both** $m_j<0.15$ and $r_j<0.25$. The first statistic asks how much probability mass the term places in channels where its own contribution exceeds one percentage point. The second asks whether even its highest peak is small compared with the target's highest peak. A low overall weight can still create a distinctive peak.

Consider an SBS96 example with all but the first three entries zero. Let A be $(0.5,0.5,0)$, B be $(0,0,1)$ and the learned profile be $(0.45,0.45,0.10)$. With a matching cutoff of $0.01$ the sparse fit keeps both columns at weights 0.9 and 0.1.

| Reference | Qualifying mass | Peak ratio | Cleanup decision |
|---|---:|---:|---|
| A | 0.90 | 1 | Keep |
| B | 0.10 | $0.10/0.45\simeq 0.22$ | Remove |

All removals are marked together. Libretto projects once more onto the remaining positive columns. In this example the columns do not overlap, so A stays at 0.9. The final fitted profile sums to 0.9. With overlapping columns a surviving weight can rise, fall or reach zero. There is no second round of background removal.

If a different component keeps B, the joint panel can still offer B to patients. A refit of counts $(450,450,100)$ with both columns offered at the same cutoff gives exposures $(900,100)$. A panel containing only A cannot explain any mutation in channel three and fails the coverage check. Thus a decision at the **component** level can determine whether a downstream **patient** analysis is possible.

A component that loses every term has a zero column in `matched.B`, an empty direct-match list and an undefined cosine. It remains in the result, including its place in calibration alignment. If the whole analysis loses every direct reference, matching raises `NoPanelError`. Inspect `matched.diagnostics.fits[k].before_cleanup` and `.removals` to explain the transition for each component.

### Why there are several lists of signatures

| Field | When it is defined | Question it answers |
|---|---|---|
| `matched.selected[k]` | At the end of sparse selection | Which references survived the moves for component $k$? |
| `matched.direct[k]` | After re-estimation and any cleanup | Which have positive final matching weights? |
| `matched.panel` | After taking the union and adding any requested partners | What can we offer in a later fit? |
| `result.selected[n]` | After the patient's own sparse search | What did that patient's score retain? |
| `result.diagnostics.fits[n].restored` | Before the final patient projection | Which connected partners were returned to eligibility? |
| `result.positive[:, n]` | After fitting the final eligible columns | Which exposures are strictly positive? |

These lists have different axes. Component index $k$ refers to a learned pattern, while specimen index $n$ refers to a patient sample. Even the order of the references can differ. Results with a full catalog axis keep the catalog order. A list of candidates can deliberately use a different order.

### What does connecting two signatures do?

The optional connection policy groups SBS2 with SBS13, SBS17a with SBS17b, and SBS10a, SBS10b, SBS10c, SBS10d and SBS28 together. It assumes an aligned SBS96 catalog with named references. The groups are a modeling choice about which competitors to offer together. They impose no fixed ratio of exposures.

During matching, a direct hit triggers the addition of available partners to the joint panel. The component weights stay as fitted. [Panel construction](src/libretto/fitting.py#L203-L229) first collects direct matches from the requested components and any base references, preserving catalog order. Missing available partners of the direct hits follow in lexicographic order. A signature present only in the base cannot trigger further expansion.

During fitting or refitting, a selected member brings back its partners **within the offered panel** for the final NNLS solve. No second sparse search follows. A supplied panel containing SBS2 alone cannot be expanded to SBS13 by this step. Look for a partial-group warning. A restored partner whose coefficient ends at zero still competed for exposure.

As a check, take two artificial reference columns that put all their mass on different channels. Label them SBS2 and SBS13 solely to exercise this rule. For one mutation in each channel the deletion losses tie. At the deliberately high cutoff of 20, the first offered column is deleted. Reversing the order reverses that choice. With connections on and both columns offered, the last projection restores both exposures to one. Two analyses can therefore agree on the reported exposure vector and disagree about the search that led there. The [tie example](libretto-clean-room-specification.md#equal-losses-and-connected-partners) gives the arithmetic.

## From exposures to mutation assignments

### Which denominator belongs in a percentage?

Consider the earlier three-channel example. Its fitted exposures were $(20,0,8)$, the reconstructed counts were $(17,47,20)/3$ and the observed counts were $(21,7,14)$. Three useful questions have three distinct denominators.

| Question about reference A | Calculation | Result |
|---|---|---:|
| How large is its fitted contribution relative to the observed burden? | $20/42$ | 47.6% |
| What fraction of the fitted exposure belongs to A? | $20/(20+8)$ | 71.4% |
| Of the fitted intensity in channel one, what fraction came from A? | $5/(5+2/3)$ | 88.2% |

The second row is `result.fractions`. For patient $n$ with exposures $h$, each fraction is $h_j/\sum_i h_i$. These fractions sum to one. When an analyst divides fitted exposure by the observed burden instead, the resulting numbers can sum to more or less than one. The fitted count total $\sum_f z_f$ and $\sum_j h_j$ also differ slightly when supplied catalog columns sum only approximately to one.

### Where did an individual mutation come from?

For an event known to fall in channel $f$, the fitted mixture assigns

$$
a_{fj}=\frac{C_{fj}h_j}{z_f},\qquad z_f=\sum_i C_{fi}h_i
$$

when $z_f>0$. In the two-patient example, B accounts for 10% of patient two's exposure. In the second channel B supplies $0.8\times100=80$ of 260 expected mutations, giving an assignment of about 30.8%. In the first channel B supplies just $20/740\simeq 2.7\%$.

Every observed mutation in a given patient and channel receives the same vector of weights. Sequence context outside the channel definition, position, mutation timing and clonality never enter this calculation. The weights express conditional attribution under the fitted mixture. They cannot identify an individual mutation's history.

A useful identity for checking [the implementation](src/libretto/fitting.py#L403-L413) is

$$
\sum_f z_f a_{fj} = h_j\sum_f C_{fj}.
$$

The right side equals $h_j$ for a unit-mass reference. Substituting the **observed** counts $x_f$ for the fitted $z_f$ on the left generally breaks this identity. A downstream analysis that sums event-level probabilities and one that reads `result.H` can legitimately produce different totals. Decide which quantity the study intends to use.

### Why can a channel with zero fitted intensity have an assignment?

The [coverage check](src/libretto/fitting.py#L240-L249) occurs before the sparse search and considers the entire offered panel. Every observed channel must have positive support somewhere in that panel. A maximum reference probability between zero and $10^{-16}$, strictly excluding the endpoints, raises a weak-support warning. A zero maximum in an occupied channel makes `refit` unavailable. The basic `fit` calculation allows partial coverage.

Selection can drop the only column supporting a channel. It can also happen that a channel with no observations receives zero fitted intensity. The expression for $a_{fj}$ would then divide by zero. Libretto fills that row with the patient's fitted fractions. This convention supplies a complete array and carries no evidence specific to that channel. Compare `result.reconstruction` with `result.assignments` before interpreting a row.

### Read residuals alongside cosine similarity

A high cosine indicates similar directions. Multiplying every fitted intensity by ten leaves the cosine unchanged. To see what the approximation costs, examine

- `result.residuals[:, n]` for the signed pattern $x-z$ across channels,
- `result.diagnostics.fits[n].residual_norm` for the size of the discrepancy,
- `observed_total` and `fitted_total` in that same record for the scale, and
- `result.cosines[n]` for shape agreement.

Patient one's cosine is about 0.99996. The residual in channel two is still about seven mutations. This small difference is where the evidence for adding B resides. For a low-exposure process, reporting the cosine alone can hide the part of the spectrum that decides the biological question.

### Counts, proportions and sequencing depth

Count-scale refitting takes integer spectra. If only normalized proportions are available, `units="proportions"` with `draws=0` keeps that scale. With known integer burdens, supply `burdens=...` in specimen order to express the fits in counts and enable resampling. A unit profile alone contains no information about whether it came from 50 or 50,000 mutations. Any interval conditional on a supplied burden inherits that choice.

## What a bootstrap frequency measures

### Repeat the selection, including the chance of a zero

For a spectrum $x$ of $n$ mutations, the [specimen bootstrap](src/libretto/fitting.py#L594-L678) draws fresh counts according to

$$
x^{(b)}\sim\operatorname{Multinomial}\left(n,\frac{x}{n}\right),
\qquad b=1,\ldots,R.
$$

Every draw has the same total as the original. A channel absent in $x$ remains empty. Crucially, the probabilities come from the observed spectrum. Drawing from the fitted reconstruction would change the question. For patient one, sampling from A alone would replace the observed second-channel probability of 0.206 with 0.2, erasing the small excess under investigation.

Each draw starts with the **entire offered panel**, repeats the bidirectional search and any connected expansion, and re-estimates exposures. Let $h_j^{(b)}$ be the final exposure for reference $j$ in draw $b$. Its positive frequency is

$$
\widehat f_j=\frac{1}{R}\sum_{b=1}^R\mathbf{1}\{h_j^{(b)}>0\}.
$$

The observed fit contributes no extra draw. A frequency of 0.16 means 16 positive estimates in 100 resamples. It does not give a 16% probability that the process was present in the tumor. The panel, cutoff, mutation burden and observed channel probabilities were all held fixed.

The array order changes when we move from a matrix of estimates to the draws for one patient. Let `b = result.bootstrap`. In the example, reference B is at index 1 and patient one is at index 0.

| Quantity | Axis order | Example |
|---|---|---|
| Observed exposure | Reference, specimen | `result.H[1, 0]` |
| Positive frequency | Reference, specimen | `b.frequencies[1, 0]` |
| Lower and upper exposure limits | Endpoint, reference, specimen | `b.intervals.exposures[:, 1, 0]` |
| Exposure in every retained draw | Specimen, draw, reference | `b.draws.exposures[0, :, 1]` |
| Observed assignments to B in all channels | Specimen, channel, reference | `result.assignments[0, :, 1]` |

Reference indices always follow the catalog on these arrays, even when the offered panel is shorter or in a different order.

### The one count that changes the answer

For patient one, the full resampled spectrum is determined by the second count $Y$. Conditional on this patient's empirical frequencies,

$$
Y \sim \operatorname{Binomial}(1000,0.206),\qquad x^*=(1000-Y,Y)^\top.
$$

A mixture of A and B can reproduce any second-channel fraction from 0.2 to 0.8 exactly. In this interval the unrestricted exposure of B is $(Y-200)/0.6$. As the second count moves up from 200, the loss from deleting B is

$$
L(Y)=\left(1-\frac{Y}{1000}\right)
\log\frac{1-Y/1000}{0.8}
+\frac{Y}{1000}\log\frac{Y/1000}{0.2}.
$$

| Second count | Approximate loss on dropping B | Exposure of B at cutoff 0.001 |
|---:|---:|---:|
| 206 | 0.000112 | 0 |
| 218 | 0.000991 | 0 |
| 219 | 0.001103 | 31.67 |
| 260 | 0.010523 | 100 |

For the two offered references, B is positive in the final solution exactly when $Y\geq219$. Beyond the point where A itself can drop out, B remains positive. There are just 1,001 possible count pairs. We can check the whole rule against the implementation, then evaluate its probability without simulation.

```python
import numpy as np
from scipy.stats import binom
import libretto as li

catalog = li.Matrix([[.8, .2], [.2, .8]], cols=["A", "B"])
y = np.arange(1001)
all_splits = li.fit(np.stack((1000 - y, y)), catalog, cutoff=.001)
np.testing.assert_array_equal(all_splits.H[1] > 0, y >= 219)
print(binom.sf(218, 1000, .206))  # about 0.1641
```

The exact probability for this **resampling experiment** is about 16.4%. We observed 16%. The threshold also explains the jump in exposure at 219. The smallest positive fitted B contribution among these splits is already about 32 mutations. A collection of zeros and positive estimates separated by a gap is a natural consequence of sparse selection.

### Which uncertainty can more draws reduce?

If a reference has conditional selection probability $p$, the Monte Carlo standard error of its estimated frequency is $\sqrt{p(1-p)/R}$. At $p=0.164$ with 100 draws this is about 3.7 percentage points. With 10,000 draws it is about 0.37 percentage points. Both calculations still take the very same empirical spectrum as given. Greater precision about that spectrum's resampling behavior cannot settle whether a different panel or a different catalog release would favor B.

Libretto starts a fresh PCG64 stream with the same seed for every specimen. Each draw visits occupied channels in input order. One patient therefore receives the same stream in a batch as when run alone with the same inputs. Repeated specimens can produce identical sequences. Across patients, treating equal draw indices as independent realizations of a cohort would introduce an unintended dependence. The [sampling conventions](libretto-clean-room-specification.md#specimen-resampling) and [extreme burden caveat](docs/fitting.md#refitting-and-bootstrap-uncertainty) matter when reproducing a study.

### How the intervals are formed

For an interval level $c$ and $R$ draws, the lower and upper positions in a sorted series, counting from zero, are

$$
r_{\rm lo}=(R-1)\frac{1-c}{2},\qquad
r_{\rm hi}=R-1-r_{\rm lo}.
$$

At a fractional position $i+w$ the value is interpolated between entries $i$ and $i+1$ with weight $w$. Libretto determines the positions from the exact rational value of the round-tripping decimal representation of the level. For example, 41 draws at level 0.95 use entries 1 and 39 exactly. This preserves integer counts at integer positions. With 100 draws the positions are 2.475 and 96.525.

Take [five draws of two mutations](libretto-clean-room-specification.md#five-resamples-with-repeated-spectra). Use three unit reference profiles, offer only the first two and observe $(1,1,0)$. The following sequence occurs at seed 1 in the reference build.

| Draw | Counts | Exposures | Fractions |
|---:|---|---|---|
| 1 | 1, 1, 0 | 1, 1, 0 | 0.5, 0.5, 0 |
| 2 | 2, 0, 0 | 2, 0, 0 | 1, 0, 0 |
| 3 | 0, 2, 0 | 0, 2, 0 | 0, 1, 0 |
| 4 | 2, 0, 0 | 2, 0, 0 | 1, 0, 0 |
| 5 | 1, 1, 0 | 1, 1, 0 | 0.5, 0.5, 0 |

The first reference has positive frequency $4/5$. Its sorted exposures are $(0,1,1,2,2)$. A 75% interval uses positions 0.5 and 3.5, giving $[0.5,2]$. The second has frequency $3/5$ and interval $[0,1.5]$. The third has frequency zero and interval $[0,0]$ because it was excluded by design.

The same calculation runs separately for counts, exposures, fractions, reconstruction, residuals and channel assignments. Each bound is marginal. The upper endpoints of the two exposure intervals sum to 3.5 even though each draw contains two mutations. To study a sum or ratio, calculate it **within each retained draw** first. Then summarize its own distribution. Decide how to treat draws with a zero denominator before computing ratios.

## How calibration tests the cutoffs

### A different resampling question

The specimen bootstrap asks how a patient's result varies if the observed mutations are sampled again. [Calibration](docs/calibration.md) asks whether a proposed explanation of the **cohort** would let discovery recover profiles resembling the ones that were learned.

| Feature | Specimen bootstrap | Calibration |
|---|---|---|
| Starting probabilities | Observed spectrum of the patient | Each trainer's fitted reconstruction under the candidate |
| Number of mutations | Observed or supplied integer burden | Nearest integer to the fitted total, ties to even |
| What varies | Sampled counts and selection within the fixed panel | Panel or cutoff, simulated counts and rediscovered profiles |
| What stays fixed | Catalog, ordered panel and cutoff | Training population, observed rank, catalog and effective discovery settings |
| Output | Frequencies and percentile intervals | Candidate history, winning cutoff or cutoffs, panels and matching weights |

A **trainer** is a specimen in the observed population used for this search. No longitudinal or treatment outcome enters this procedure. Its criterion is profile recovery.

### What gets inherited from discovery?

For a verified calibration, give Libretto the original counts and the completed Cornetto discovery. It checks the count identity, channel and specimen order, selected pass and the relevant discovery evidence. Separate profile and diagnostic files are also accepted. A set of profiles supplied alone cannot establish its population, resampling settings or original selection history. That route records an unverified analysis and uses default discovery settings for the missing information.

The simulated discovery inherits the settings of the observed experiment with the rank fixed to the observed $K$. It therefore repeats replicate fitting, filtering, consensus and projection. It does not reselect $K$, repeat the cohort screen or use gap reference populations. Even an unmatched observed component occupies a place in that rank. The [verification rules](libretto-clean-room-specification.md#verify-the-observed-discovery) distinguish checking the full original population from checking an identified survivor subset.

### Two searches in order

There are two cutoffs. The matching cutoff $\varepsilon_m$ changes the references available to the cohort. The refit cutoff $\varepsilon_r$ changes which of those references patients use. Libretto takes a strictly increasing grid $g_1,\ldots,g_L$. The [default grid](src/libretto/calibration.py#L22-L26) has 15 values spanning 0.0001 to 5. It searches in two stages.

1. **Choose a matching panel.** Match $W$ to $C$ at each $g_i$. For each distinct set of candidates after any expansion, take its first occurrence, preserve that order, and fit the training counts at the provisional refit cutoff $g_1$. A duplicate records the earlier representative and consumes no simulation draws.
2. **Choose the refit cutoff.** Keep the winning matching panel and its exact order. Fit the training counts at each $g_i$. Every cutoff receives its own simulation, even if two sets of fitted counts are identical.

With $U$ distinct matching panels, a full search runs $U+L$ simulated discoveries. A 15-value grid producing seven distinct panels requires 22. A matching-only search stops after the first stage and yields no refit cutoff or active training panel. Even if every matching panel is distinct, the default search visits just 29 of the 225 possible cutoff pairs. The first refit pair was already evaluated during matching and gets a fresh simulation. The winning pair depends on the order of the searches and on the provisional cutoff.

### What happens to one candidate?

For a trainer $n$, let $h_n$ be the candidate refit, $z_n=Ch_n$ the predicted counts and $s_n=\sum_f z_{fn}$. [The simulator](src/libretto/calibration.py#L42-L62) generates

$$
x_n^* \sim \operatorname{Multinomial}
\left(\operatorname{round}(s_n),\frac{z_n}{s_n}\right).
$$

For example, if the fitted total is 994.71 for a tumor with 1,000 mutations, the simulation draws 995. The specimen bootstrap used 1,000. A candidate can change the predicted shape **and** the amount of information presented to discovery. A fitted total of 0.5 or less cannot round to a positive burden and stops the calculation.

All trainers are simulated in order. The same stream then supplies a 64-bit child seed for Cornetto. Separate streams drive the two searches. Because a skipped matching duplicate consumes no draws, counting grid entries alone cannot recover the seed sequence. Each evaluated candidate records its own child seed and fitted burden range.

[The evaluation](src/libretto/calibration.py#L165-L202) now hands $X^*$ to Cornetto. Its recovered $K$ columns can arrive in any order. Comparing column 1 with column 1 can penalize a perfect recovery simply because two labels exchanged places.

### How the recovered profiles line up

Call the observed profiles $w_i$ and the recovered profiles $w^*_j$. [Alignment](src/libretto/calibration.py#L65-L79) starts with all $K^2$ cosine distances

$$
D_{ij}=\max\left(0,1-\frac{w_i^\top w^*_j}
{\lVert w_i\rVert_2\lVert w^*_j\rVert_2}\right).
$$

The lower bound handles a similarity slightly above one through rounding. Taking each row's favorite independently could give the same recovered component to two observed profiles. Cornetto's assignment routine finds a permutation $\pi$ minimizing the total cost, with the lexicographically first solution for exact ties in the supplied costs. Libretto keeps two summaries of this **same pairing**.

| Summary | Calculation | Role |
|---|---|---|
| Mean cosine distance | $\sum_i D_{i,\pi(i)}/K$ | Which trial will serve as the reference for this search? |
| Absolute errors | $e_{fi}=\lvert W_{fi}-W^*_{f,\pi(i)}\rvert$ | Where does a challenger do worse across the $FK$ entries? |

Suppose two components are recovered exactly in reverse order. In exact arithmetic the two off-diagonal costs are zero. Swapping the columns back makes both summaries zero, even if the two components have completely different shapes. Every component contributes equally to the mean, regardless of how many patients used it.

### Why the closest reconstruction can lose

The [first trial with the smallest mean distance](src/libretto/_calibration.py#L48-L57) automatically qualifies. Here *reference* means that trial. It plays a different role from a reference signature in the catalog. Each other evaluated trial faces [two one-sided comparisons](src/libretto/calibration.py#L82-L101) against this fixed trial.

1. Compare all $FK$ absolute errors with a Mann–Whitney test. The alternative is that the reference tends to have smaller errors. Reject the challenger if $p\leq0.05$.
2. For a survivor, pool the two error vectors and take the linearly interpolated 95th percentile. In **each** vector replace every entry at or below that value with zero. Repeat the test and apply the same rejection rule. Identical constant vectors give $p=1$.

Why keep the zeros? In [a 96-entry example](libretto-clean-room-specification.md#a-challenger-rejected-only-by-the-upper-tail), both trials have 48 errors of 0.0001. The reference has another 48 of 0.0002. The challenger has 40 of 0.0002 and eight of 0.0004. The full comparison gives $p\approx0.286$. The pooled threshold is 0.0002. Now the reference has 96 zeros and the challenger has 88 zeros and eight large errors. The tail comparison rejects the challenger at $p\approx0.002$. Throwing away the zeros would have left the reference with no observations.

Among qualifying trials, **choose the fewest distinct references with positive exposure in any observed trainer**. A signature used by 50 trainers counts once. A signature offered to all 50 and used by none counts zero. Ties go to the largest value of the cutoff being varied among evaluated qualifiers. Matching duplicates never enter this tie break.

This is a model selection rule. The errors come from normalized columns, the best recovery was chosen using the same data, and several challengers can share one reference. Failure to reject does little to establish equivalence. Look at the distances and the sizes of individual errors as well as the decisions.

### A small end-to-end calibration

Add two tumors rich in the second channel. This time let Cornetto discover the two components. Fixing rank two lets us study the handoff without making an inference about the number of processes from four constructed tumors.

```python
import cornetto as co
import libretto as li

catalog = li.Matrix([[.8, .2], [.2, .8]], cols=["A", "B"])
trainers = li.Matrix([[794, 740, 220, 200],
                      [206, 260, 780, 800]],
                     cols=["one", "two", "three", "four"])
discovery = co.discover(trainers, min_rank=2, max_rank=2,
                        seed=17, replicates=4)
cal = li.calibrate(trainers, catalog, discovery=discovery, seed=3,
                   grid=[.0001, .001, .01, .1], cleanup=False)
print(discovery.W)
print(cal.matching_cutoff, cal.refit_cutoff)
print(cal.panel, cal.active_panel, cal.positive_trainers)
for trial in cal.refitting.trials:
    print(trial.refit_cutoff, trial.decision, trial.distance, trial.complexity)
```

The learned profiles are almost the two coordinate axes, unlike the assumed $W=C$ in the opening calculation. Several different factorizations can explain these four spectra. All four matching cutoffs offer the same pair A, B. The first represents that pair, so the matching cutoff is 0.0001. The search performs **five** simulated discoveries, one for matching and four for refitting.

| Refit cutoff | Mean distance | Distinct active references | Decision |
|---:|---:|---:|---|
| 0.0001 | 0 | 2 | Reference |
| 0.001 | $1.05\times10^{-12}$ | 2 | Rejected on all errors |
| 0.01 | 0.000430 | 2 | Rejected on all errors |
| 0.1 | 0 | 2 | Accepted and selected |

At 0.1, each reference is positive in two trainers. The reference trial and this challenger use equally many distinct signatures. The larger cutoff wins.

The run above used NumPy 2.5.5 and SciPy 1.18.1. The two rejections both have $p\approx0.0143$ despite markedly different distances. Four errors per trial are enough for their ranks to separate completely. Conversely, a cosine distance can round to zero while the absolute errors remain distinguishable. Numerical builds and random draws can affect these near ties. The lesson for a real study is to examine the size of the discrepancy and repeat the search across seeds before drawing conclusions from a narrow victory.

## Which panel should a new patient receive?

### Eligible in training or positive in training?

A complete calibration keeps three related pieces of information.

| Field | Meaning | Value in the four-tumor run |
|---|---|---|
| `cal.panel` | All candidates offered to the winning training fits, in order | A, B |
| `cal.positive_trainers` | Number of trainers with positive final exposure, in that order | 2, 2 |
| `cal.active_panel` | The subsequence with nonzero trainer counts | A, B |

The two panels happen to coincide here. To see how they can differ, take [two disjoint references](libretto-clean-room-specification.md#one-matching-panel-and-four-refit-trials) $A=(1,0)^\top$ and $B=(0,1)^\top$ and a learned profile containing them in equal parts. Offer both to a single trainer with counts $(990,10)^\top$. Deleting B costs about 0.3124 log units per mutation under the score floor. At a refit cutoff of 0.5, the complete panel is A, B but the active panel contains only A.

A recipient with mutations in the second channel now presents a problem. A alone gives that channel zero probability. The training calculation uses a basic fit that allows a residual there. The patient-facing `refit` checks that the **offered panel** covers every occupied channel, so this active-only refit fails before selection. With both references offered the check passes. Whether B then survives selection depends on the recipient.

Choose the complete panel to repeat the competition the trainers faced. Use the active panel when the study deliberately restricts eligibility to processes estimated in training. Even a reference that finishes at zero can affect the route through the search. Define the policy before looking at outcomes and keep it consistent for comparable patients.

Continuing from the calibration above, fit a fifth patient with the complete panel. Pass the same catalog with the same labels, values and column order.

```python
recipient = li.Matrix([[250], [750]], cols=["five"])
patient = li.refit(recipient, catalog, panel=cal.panel,
                   cutoff=cal.refit_cutoff, connections=cal.connections,
                   channel_system=cal.channel_system, seed=1, draws=100)
print(patient.panel, patient.H[:, 0])
```

The fitted exposures here are zero for A and about 955.88 for B. The [command-line equivalent](README.md) takes the saved run through `--calibration` and requires the choice `--panel complete` or `--panel active`. An ordinary refit without a panel or calibration offers the entire catalog.

### When discovery removes a specimen

Suppose one tumor dominates a learned component and the cohort screen excludes it from the second discovery. The remaining tumors may no longer contain a trace of that component. A panel assembled solely from their profiles would give the excluded tumor little chance to recover its distinctive activity.

[`calibrate_cohort`](src/libretto/calibration.py#L388) follows the history of the discovery.

| Discovery history | Initial population | Survivors | Suggested recipient panels |
|---|---|---|---|
| No removals | Both searches | No second pass | None needed |
| One or more removals | Matching search only | Both searches | One per removed specimen |

For each excluded patient, [panel construction](src/libretto/_calibration.py#L305-L308) starts with the cleaned active references and adds the direct matches of the initial components that flagged **that patient**. The union follows catalog order. If connections are enabled, available partners of those direct matches can follow. Flagging components unique to another excluded patient supply no additional candidates.

For example, suppose the cleaned active panel is A, B. An initial component specific to patient five matches C, and a different one specific to patient six matches D. With connections off and catalog order A, B, C, D, their respective panels are A, B, C and A, B, D. Both patients keep access to the processes learned from survivors.

`cohort.removed_panels` records each suggestion with its original position, specimen name and flagging components. `cohort.final` identifies the full calibration supplying the refit cutoff. The analyst chooses which recipients to refit. Keep their results distinct from estimates for the tumors used to choose the cutoffs.

If the two calibrations ran separately, [`combine_passes`](src/libretto/calibration.py#L372-L386) checks that the discovery passes belonged to the same execution, with compatible evidence, catalog and policies. Two fresh discoveries with the same seed have different execution identifiers. An identified survivor subset can establish the retained counts, while checking the removed columns requires the full original matrix. The [verification record](docs/calibration.md#interpret-and-reuse-the-results) preserves this distinction.

## How to compare two refits

### Vary one assumption on the same draws

Return to the two original patients. Could the small B contribution depend on the cutoff? Use a fresh refit at each value, hold the panel fixed, and check that both fits saw the same resampled counts. The example also saves a temporary result, reads it back and verifies the exposures and positive decisions.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import libretto as li

catalog = li.Matrix([[.8, .2], [.2, .8]], cols=["A", "B"])
counts = li.Matrix([[794, 740], [206, 260]], cols=["one", "two"])
options = dict(panel=["A", "B"], draws=100, seed=1, retain_draws=True)
first = li.refit(counts, catalog, cutoff=.001, **options)
second = li.refit(counts, catalog, cutoff=.0001, **options)

np.testing.assert_array_equal(first.bootstrap.draws.counts,
                              second.bootstrap.draws.counts)
for fit in (first, second):
    b = fit.bootstrap
    print(fit.cutoff, fit.H[1], b.frequencies[1])
    print(b.intervals.exposures[:, 1, 0])

change = (second.bootstrap.draws.exposures[0, :, 1]
          - first.bootstrap.draws.exposures[0, :, 1])
print(np.count_nonzero(change > 0))

with TemporaryDirectory() as directory:
    path = Path(directory) / "first"
    li.save(first, path)
    restored = li.load(path)
    np.testing.assert_array_equal(restored.H, first.H)
    np.testing.assert_array_equal(restored.positive, first.positive)
    np.testing.assert_array_equal(restored.bootstrap.frequencies,
                                  first.bootstrap.frequencies)
```

| Result for B | Cutoff 0.001 | Cutoff 0.0001 |
|---|---:|---:|
| First patient's observed exposure | 0 | 10 |
| Smallest second-channel count retaining B | 219 | 206 |
| Positive draws for patient one | 16 of 100 | 46 of 100 |
| Exact conditional probability | 16.4% | 51.3% |
| Central 95% exposure interval for patient one | 0 to 54.21 | 0 to 54.21 |
| Second patient's observed exposure | 100 | 100 |
| Positive draws for patient two | 100 of 100 | 100 of 100 |

Thirty resamples fall in the disputed range from 206 through 218. Both cutoffs give a zero lower endpoint, and the largest exposures survive either rule. The endpoints alone would have hidden every change in selection. The first patient's weak B signal depends on a modeling decision that barely affects the second patient.

### Trace a discrepancy back to its first appearance

Read a [saved result directory](docs/files.md#result-directory-and-format-2) with `li.load`. For separate evidence, use `li.load_diagnostics` on `diagnostics.json`. Comparing only rounded exposures can hide both an eligibility change and a change in the sign of a small coefficient.

| Question | First evidence to compare |
|---|---|
| Did both analyses use the same observations? | Typed labels, channels, specimen positions, matrix fingerprints, units and burdens |
| Did they offer the same alternatives? | Catalog, `weights.tsv`, `panel.json`, direct matches, cleanup decisions and partner policy |
| Where did the training decisions diverge? | `calibration.json` or the initial and cleaned summaries, verification scope, first differing trial and its child seed |
| What did an excluded patient receive? | `removed-panels.json` and the panel actually passed to the refit |
| Which patient estimates changed? | `exposures.tsv`, `fractions.tsv`, fitted totals, residuals, selected and restored candidates, positive support and warnings |
| Did uncertainty change? | Draw count, seed, interval level, positive frequencies and, when retained, the resampled counts themselves |

The directory also contains `manifest.json`, `result.json` and `arrays.npz`. Keep it intact, alongside the inputs and their metadata. File checksums can reveal an accidental edit. Recovering the scientific reason for a difference requires the inputs, settings and decision history.

## What determines runtime and memory?

### How many projections does one fit need?

Suppose a patient is offered $P=101$ references and the full projection starts with $k=8$ positive coefficients. The first deletion step considers eight smaller fits. If one member leaves, 94 references are now absent. The addition step compares 94 possibilities, including reversal of the deletion. The previous score already answers the reversal question. With no deletion the step has 93 additions to try.

The [search](src/libretto/fitting.py#L285-L343) keeps the current score and can sometimes deduce a trial's score from the existing optimum or from disjoint channel support. It still checks changed bases where required. Trials differ in the number of columns, conditioning and whether a disputed solution needs refinement. A single count of solver calls cannot predict all of the runtime.

There is an important difference between matching four profiles once against 101 references and doing the same work for hundreds of patients and their resamples. A scientifically justified panel of eight substantially reduces the number of challengers in every patient fit. Restricting the catalog simply to save time would also remove competing explanations from the analysis.

### When can a result be reused?

Two examples illustrate what must remain unchanged.

- **Across bootstrap draws.** A patient with a single observed mutation has just one possible resampled spectrum. After the first draw, solving the same problem another 99 times would add no information. Libretto indexes the first 16 distinct valid count vectors for each specimen. Every draw is still generated, counted and assigned any applicable warning at its own position. The index ends with the specimen. High-burden tumors may never repeat a draw.
- **Across increasing cutoffs.** An accepted deletion stays acceptable as the cutoff rises. A rejected addition stays rejected. A previously rejected deletion or accepted addition can change the search. Libretto records the smallest corresponding loss or gain along the path and [repeats the fit at or above that boundary](docs/calibration.md). The target, basis and order must stay fixed. A new matching panel gets fresh training fits. Every evaluated calibration candidate still receives its own simulated cohort.

For example, the two-reference fit with 206 counts in the second channel keeps B at 0.0001. The rejected deletion has loss about 0.00011167. A cutoff of 0.00011 can reuse that decision, while 0.0002 requires a new search. [Tests at adjacent floating-point values](tests/test_cutoff_reuse.py) cover the transition.

### What occupies memory?

For $N$ patients, $R$ draws, $F$ channels and $J$ catalog signatures, the large array is often the one that answers a question about **each channel and each reference**. The following shapes describe channel assignments. Exposure arrays have no channel axis.

| Array | Shape | Stored for |
|---|---|---|
| Per-patient working buffer | $R\times F\times P$ | Offered references while summarizing one patient |
| Final interval endpoints | $2\times N\times F\times J$ | Whole catalog when resampling |
| Retained draws | $N\times R\times F\times J$ | Whole catalog only when requested |

Each floating-point entry takes eight bytes. With 100 draws and 96 channels the temporary buffer needs about 7.40 MiB for all 101 references or 0.59 MiB for eight. Saving full assignments for 1,000 patients and 100 draws takes about 7.22 GiB even with just eight offered references. Exposures, counts, other arrays and the Python process add to that figure.

[The implementation](src/libretto/fitting.py#L650-L678) copies requested draws in order before partitioning the working buffer in place to find the interval endpoints. Request `retain_draws=True` when a later calculation needs paired draws, such as a sum of activities or the comparison above. Frequencies and marginal intervals are available without that storage.

### Measured examples

The [performance study](docs/performance.md#current-implementation) used one native thread on arm64 macOS with Python 3.12.2, NumPy 2.5.5 and SciPy 1.18.1. The first five rows use a [synthetic SBS96 catalog](benchmarks/benchmark.py) with 101 references and six patients. The final two use [a separate calibration problem](benchmarks/reuse.py) with 12 references, 12 patients, rank four and two replicates.

| Workload | Median elapsed time |
|---|---:|
| Fit six patients against the whole catalog | 561 ms |
| Match four profiles | 266 ms |
| Refit on eight candidates, observed counts only | 4.97 ms |
| Same panel, 100 draws per patient, summaries | 314 ms |
| Same panel and draws, retain every draw | 319 ms |
| Search 15 cutoffs with discovery capped at ten sweeps | 211 ms |
| Search 15 cutoffs with ordinary discovery stopping rules | 4.68 s |

These are warm runs excluding input generation and panel preparation, six repetitions except for two with ordinary stopping. The short calibration ran 182 sparse searches in place of 324 and still needed 22 simulated discoveries. With ordinary stopping it used 208 searches in place of 336 and needed 23 discoveries. A short optimizer run can be useful for testing the handoff. Its timing and winning panel can both mislead when planning a full study.

## From a fit to a biological claim

### Are two processes active in the same tumors?

Return to the example of SBS2 and SBS13. Suppose several learned profiles match both reference signatures. That result motivates a question about co-occurrence. To answer it, return to the patient axis.

1. **Check eligibility.** For each patient, record whether both signatures were offered, whether they entered through direct matches or connections, and which were positive after refitting. A zero for an unoffered signature cannot serve as evidence that a process was absent.
2. **Inspect the joint estimates.** Compare exposures in counts and as fractions. High-burden tumors can have high counts for many signatures. Fractions share a denominator, so raising one can lower another even with no change to its count.
3. **Check competition.** Fit with and without connections and vary plausible cutoffs. Compare each patient's residuals, especially in channels where the two references differ. If the two exposures move in opposite directions while their sum remains stable, the data may support a combined contribution more strongly than the split.
4. **Compute the quantity of interest within each draw.** For joint selection count the draws in which both exposures are positive. Multiplying two marginal frequencies assumes independence. For a combined contribution add the two exposures before taking percentiles.
5. **Check independent evidence.** Assess whether the conclusion survives changes to catalog release, sequencing opportunity and cohort definition. Compare with independent observations relevant to the proposed mechanism. Fitting an aggregate spectrum alone cannot establish when mutations occurred or identify which enzyme produced an individual event.

The two-patient example suggests a precise way to report a weak signal. “At cutoff 0.001, B had zero fitted exposure in patient one and positive exposure in 16 of 100 resamples. Lowering the cutoff to 0.0001 raised the fitted exposure to ten and the frequency to 46 of 100. Patient two retained B in every resample under both settings.” This reports the evidence for instability without converting a fitted zero into a biological absence.

### What belongs in the methods?

Describe the variant set, callable territory, channel representation, catalog release and any adjustment of reference profiles. Identify the discovery population and which patients trained each panel. Give the matching and refit cutoffs separately, the background and partner policies, the panel offered to each group, the burden convention, the number of draws, seed and interval level. State how you handled excluded patients, failed coverage checks, nonunique fits and low-frequency estimates.

For calibration, report the observed rank, inherited discovery settings, grid, verification scope, competing trials and sensitivity to the simulated draws. Preserve software versions and the complete saved analyses so another group can recover both positive estimates and candidate eligibility.

## What the evidence establishes

The [fitting tests](tests/test_fitting.py) exercise the search, cleanup, connections and resampling. The [score tests](tests/test_sparse_scores.py) and [assignment tests](tests/test_assignment_signs.py) target rare channels and decisions near zero. The [calibration tests](tests/test_calibration.py) and [joint workflow tests](tests/test_tandem.py) check trial selection and the handoff between packages. Run the suite from the Libretto directory with the test and calibration dependencies installed.

```sh
python -m pytest -q -W error
```

The [comparison with MuSiCal](libretto-method-comparison.md#observed-tumor-spectra) checks matching and refitting on nine observed cohorts with **the same learned profiles supplied to both packages**. Agreement there isolates two steps of the workflow. Differences in discovery can still change which signatures reach matching. The [Cornetto comparison](https://github.com/genomescale/cornetto/blob/main/cornetto-method-comparison.md) examines that earlier question.

### Primary methods papers

- Jin H, Gulhan DC, Geiger B, Ben-Isvy D, Geng D, Ljungström V and Park PJ. [*Accurate and sensitive mutational signature analysis with MuSiCal*](https://doi.org/10.1038/s41588-024-01659-0). *Nature Genetics* **56**, 541–552 (2024).
- Jin H, Geiger B, Glodzik D, Gulhan DC and Park PJ. [*Correlation-aware discovery of co-occurring mutational signatures in cancer*](https://doi.org/10.64898/2026.09.14.751548). *bioRxiv* preprint (2026).
- Alexandrov LB and colleagues. [*The repertoire of mutational signatures in human cancer*](https://doi.org/10.1038/s41586-020-1943-3). *Nature* **578**, 94–101 (2020).

See the [original methods and software credits](README.md#original-methods-and-software) for the respective contributions of the MuSiCal, Cornet and Sonata authors.
