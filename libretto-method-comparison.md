# How MuSiCal and Libretto differ

17 December 2026 · [How Libretto works](how-libretto-works.md) · [Controlled comparisons](#controlled-comparisons) · [How to compare two analyses](#how-to-compare-two-analyses) · [Sources and versions](#sources-and-versions)

**MuSiCal and Libretto use the same idea to decide which reference signatures to keep.** Fit the coefficients by nonnegative least squares, then compare the resulting spectra by their likelihood per mutation. A signature that improves the fit can still be dropped if the improvement is too small. The matching threshold, background cleanup, the other tumors in the study and the calibration experiment all influence which signatures reach a patient's final fit.

Given the same learned profiles, catalog and settings, the packages [selected identical panels in nine cohorts](#observed-tumor-spectra) and agreed exactly on every refitted exposure. MuSiCal was faster in [three synthetic comparisons](#runtime-on-a-synthetic-sbs96-example). A [constructed example](#five-mutations-decide-the-fit) shows how even a tiny numerical difference can change selection.

[Hu Jin, Doga C. Gulhan and colleagues](https://doi.org/10.1038/s41588-024-01659-0) introduced the likelihood-based sparse fitting method in MuSiCal. [Libretto](README.md) is an independent, from-scratch implementation. This comparison follows MuSiCal's `likelihood_bidirectional` route, including the [standalone functions](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L22-L56) and the [`DenovoSig` workflow](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L1063-L1106). MuSiCal also offers other fitting methods. Calibration in Libretto uses Cornetto for discovery. The [Cornet comparison](https://github.com/genomescale/cornetto/blob/main/cornetto-method-comparison.md) deals with the discovery algorithm itself.

| Question | MuSiCal | Libretto |
|---|---|---|
| [Which calls correspond?](#which-calls-correspond) | The standalone functions and methods on a fitted discovery object have different defaults. | Separate operations for basic fitting, matching, refitting and calibration. |
| [What does a cutoff change?](#what-does-a-cutoff-change) | A standalone fit defaults to 0.001. `DenovoSig.assign` defaults to 0.01 for each stage. | A fixed-cutoff fit defaults to 0.001. Calibration searches a grid. |
| [Where does the solver spend time?](#which-solves-repeat) | Solves the current subset again before evaluating alternatives. | Carries the current score forward. Reuses a fit across cutoffs while its recorded decisions remain valid. |
| [When can roundoff change the answer?](#when-can-roundoff-change-the-answer) | Uses SciPy's coefficients directly in sparse selection. | Checks disputed signs and contributions to rare occupied channels. An ambiguous solution can trigger exact refinement. |
| [Can a weak contribution disappear?](#when-does-a-weak-match-disappear) | Background cleanup is optional and off by default. A cosine threshold can retain an unmatched profile as a new signature. | Cleanup is on by default and requires SBS96. Only catalog references enter the candidate panel. |
| [Which signatures reach the patient?](#which-signatures-reach-the-patient) | Matching can add connected partners. The fitted discovery object reports references active after refitting. | Records the complete panel, training-active panel and, after screening, recipient-specific panels. |
| [What uncertainty is measured?](#what-does-resampling-measure) | The standard refit gives point estimates. Validation simulates from fitted cohorts. | A specimen refit defaults to 100 resamples of the observation. Calibration separately simulates fitted cohorts. |
| [Which cutoff pair wins?](#how-many-discoveries-does-calibration-need) | Can validate a joint grid or run two sequential searches. | Runs matching first, then varies refitting on the winning ordered panel. |
| [How are simulations judged?](#how-are-simulations-judged) | Several selection options, including a distribution comparison and a distance rule. | Compares all profile errors and their upper tail, then favors fewer active references. |
| [What evidence shows agreement?](#controlled-comparisons) | Compare the same stage using the same target, catalog, settings and axes. | Check identities, zeros and decisions as well as reconstruction and timing. |

## Which calls correspond?

Suppose a study has $N$ tumor spectra in a matrix $X$, $K$ learned signatures in $W$ and $J$ reference signatures in a catalog $C$. All three matrices have the same $F$ channels in their rows. With SBS96, $F=96$. Each column of $W$ and $C$ is a probability distribution. This report uses $C$ for the catalog even where MuSiCal names an argument `W`.

Two fits answer different questions.

- **Matching** asks what combination of references could explain each learned signature. Its targets are the $K$ columns of $W$. If $B$ has shape $J \times K$, the fitted profiles are $CB$. A weight of 0.1 is on the probability scale of a learned profile.
- **Refitting** asks what combination of the offered references explains each observed tumor. Its targets are the $N$ columns of $X$. With counts as input, the entries of $H$ in $CH$ are estimated numbers of mutations. A weight of 0.1 here contributes a tenth of an expected mutation.

A match can support including a reference in every patient's candidate panel while only a few patients receive a positive exposure. Multiplying $B$ by the discovery exposures would constrain contributions to the mixtures learned during matching. Both workflows can instead estimate the coefficients anew from the observations.

| Task | MuSiCal entry point | Closest Libretto entry point | What to compare |
|---|---|---|---|
| Fit arbitrary positive-total targets to specified columns | `SparseNNLS(...).fit(X, C)` | `fit(X, C)` | Full-axis coefficients, reconstruction, fit cosine |
| Decompose learned profiles | `musical.refit.match(W, C)` | `match(W, C)` | Returned mapping after cleanup, direct matches and panel |
| Refit an offered panel | `musical.refit.refit(X, C_panel)` | `refit(X, C, panel=ids, draws=0)` | Coefficients on the same ordered references. Compare coverage requirements first. |
| Match and then refit | `musical.refit.assign(X, W, C)` | `m = match(W, C)` then `refit(X, C, panel=m.panel, draws=0)` | Both thresholds, panel, weights and fitted counts |
| Search for cutoffs after discovery | `DenovoSig.assign_grid` then `validate_grid` | `calibrate(X, C, discovery=run)` | Candidate sets, simulations, aligned errors and winning cutoffs |

The closest numerical comparison to a MuSiCal refit is often `fit`, especially with fractional targets or incomplete channel coverage. Libretto's `refit` enforces additional conditions for specimen-level assignments and uncertainty. Disabling draws removes the sampling step while preserving those conditions.

### Why channel and reference order matter

An array can have the expected shape while representing the wrong data. Reversing two SBS96 rows for a single input misidentifies the substitutions throughout the fit. Changing only the reference order can select a different winner at a tie.

[MuSiCal's standalone matching function](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L172-L185) checks channel indices and requires the learned and reference signatures to have disjoint names. The [`DenovoSig.assign` method](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L1074-L1086) can instead warn and replace a supplied catalog's row labels when they differ. Assigning labels does not rearrange the numerical rows. Verify and explicitly align them before the call.

[Libretto checks](src/libretto/fitting.py#L44-L92) that the channel axes have the same labels in the same order and agree about whether they are named. An unnamed matrix retains positional meaning. Two unnamed axes alone cannot establish the biological identity of a channel. A learned component and a reference can share an identifier because they occupy different axes. Each axis must itself have unique identifiers. The integer `2` and the string `"2"` remain distinct.

Libretto verifies that reference columns have approximately unit mass, retaining their supplied values within tolerance. This matters for coefficients. If a column is scaled by $b>0$, a positive fitted coefficient can scale by $1/b$ without changing the fitted counts. Comparing exposures therefore requires both the numerical columns and their units.

## What does a cutoff change?

### The common objective

For target $x$ and an ordered subset $S$ of the catalog, the fitted weights, intensities and fitted total are

$$
h_S \in \underset{h \geq 0}{\operatorname{argmin}}\,
    \lVert x-C_Sh \rVert_2^2,\qquad
z_S=C_Sh_S,\qquad s_S=\sum_f z_{S,f}.
$$

A nonzero reconstruction gives the probabilities used in the score. Write $t=\sum_f x_f$ and use natural logarithms.

$$
u_f = \max(z_{S,f}/s_S, 10^{-16}),\qquad
q_f = \frac{u_f}{\sum_g u_g},\qquad
\ell(S)=\sum_f\frac{x_f}{t}\log q_f .
$$

The floor prevents an occupied channel with zero fitted intensity from making the score infinite in magnitude. It affects only scoring. The fitted vector $h_S$ retains its zeros. Nor does this normalization force the fitted burden $s_S$ to equal the observed burden $t$.

[MuSiCal's likelihood function](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/nnls_sparse.py#L116-L139) and [Libretto's score](src/libretto/fitting.py#L252-L294) evaluate the same expression in different orders. MuSiCal divides a sum of count-weighted logarithms by the observed total. Libretto takes a dot product after dividing the target by its total. A positive rescaling of $x$ preserves the mathematical score. Rounding near an exact tie can affect which trial wins.

### A sparse search has two directions

The full fit gives the starting subset of positive coefficients. In each iteration both implementations first test deletions, provided at least two references remain. For each possible deletion $j$, calculate

$$
L_j=\ell(S)-\ell(S\setminus\{j\}).
$$

Drop the reference with the smallest loss if that loss is **strictly below** the cutoff. From the resulting subset, compute the gain $G_j=\ell(S\cup\{j\})-\ell(S)$ for every eligible addition. Add the best candidate only if the gain is **strictly above** the cutoff. The first candidate in offered order breaks a tie. A previously excluded reference can enter, including one whose full-panel coefficient was zero.

For the same cutoff $\epsilon$ in both directions, each accepted move improves the quantity

$$
\ell(S)-\epsilon\,\lvert S\rvert .
$$

A deletion saves one penalty at a cost of $L_j$, and an addition pays one penalty for a gain of $G_j$. A no-change iteration certifies that these single moves fail to improve the criterion. A two-reference exchange or a different starting set can still do better.

The relevant controls differ across interfaces.

| API | Deletion and addition cutoff for a fixed fit | Matching cleanup |
|---|---|---|
| [MuSiCal `SparseNNLS`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/nnls_sparse.py#L621-L634) | 0.001 by default. The lower-level routine allows separate thresholds. | Outside this solver |
| [MuSiCal standalone `match`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L159-L193) and [`assign`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L237-L252) | Defaults flow through to 0.001 for each applicable stage | `clean_W_s=False` |
| [MuSiCal `DenovoSig.assign`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L1083-L1106) | 0.01 for each stage if omitted | `clean_W_s=False` |
| [Libretto `fit` and `match`](src/libretto/fitting.py#L554-L566) and [`refit`](src/libretto/fitting.py#L689-L710) | 0.001 for each. A given stage has one threshold for both directions. | `cleanup=True` in `match` only |

The [lower-level MuSiCal routine](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/nnls_sparse.py#L201-L215) also supports a score summed over observations. If this option is used, a single numerical cutoff has a different meaning for tumors with different burdens. Use `per_trial=True` for a comparison with Libretto.

### Three cutoffs, three answers

Take the [three-channel example](libretto-clean-room-specification.md#a-signature-initially-at-zero-enters-the-fit) with catalog columns A, B and C in that order.

$$
x=\begin{pmatrix}21\\7\\14\end{pmatrix},\qquad
C=\frac{1}{12}\begin{pmatrix}
3&1&1\\
7&5&6\\
2&6&5
\end{pmatrix}.
$$

The starting coefficients are $(15,15,0)$. Deleting B costs about 0.002625 log units per mutation. Once B has been dropped, adding C gains about 0.006292. Running the bidirectional solver in each package at the same thresholds gives the following results.

| Cutoff | Surviving references | Coefficients in catalog order | Fitted total |
|---:|---|---|---:|
| 0.001 | A, B | $(15,15,0)$ | 30 |
| 0.005 | A, C | $(20,0,8)$ | 28 |
| 0.01 | A | $(840/31,0,0)$ | 27.10 |

The first and last rows are both plausible defaults from the preceding table. The difference can arise even if the two solvers agree at every common setting. At the intermediate cutoff, a backward-only search would miss C. The squared residual increases from 336 to 364 between the first two rows, while the log score improves. This is a consequence of using two different criteria for coefficient estimation and subset choice.

In a comparison, print both effective thresholds, the identities of the offered columns and the first decision where the paths separate. In Libretto, `result.diagnostics.fits[k].moves` records accepted actions, zero-based indices into the offered panel and deletion losses or addition gains. Record the offered order before translating those indices into catalog names.

## Which solves repeat?

[MuSiCal's backward pass](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/nnls_sparse.py#L225-L254) first solves the retained set to obtain the current score, then each deletion. Its [forward pass](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/nnls_sparse.py#L255-L285) solves the current set again before visiting the additions. [Libretto](src/libretto/fitting.py#L285-L342) carries the current score into the next decision. The rejected or accepted trials are still fits to the corresponding bases. Three facts simplify the arithmetic.

1. Restoring the member just deleted recreates the previous ordered subset. Its previous score is available.
2. If a trial contains the initial positive support, the full projection remains feasible. The corresponding residual already attains the minimum over the full catalog, so the fitted spectrum is unchanged. Even if the coefficients are nonunique, the projection onto a convex cone is unique.
3. Suppose an added column $c$ has zero mass in every occupied channel. At the current solution $c^\top(x-z)=-c^\top z\leq 0$. This is the optimality condition for keeping the new coefficient at zero. The spectrum and score can stay fixed.

For the last two cases, Libretto still runs and validates the solver on a changed basis. It can reuse the known *score*. Reusing an earlier coefficient vector after dropping an arbitrary positive signature would be incorrect. Every remaining coefficient may need adjustment.

In the three-channel example at 0.005, the first iteration tests two deletions and two additions. The second tests two deletions and one addition. Here are counts of the mathematical projection calls, including direct one-column projections.

| Work in the example | MuSiCal | Libretto |
|---|---:|---:|
| Initial full fit | 1 | 1 |
| Current subset before each direction | 4 | 0 |
| Deletion and addition trials | 7 | 6 |
| Final estimate | 1 | 1 |
| Total | 13 | 8 |

Libretto reuses the score for adding B straight back. The [last solve](src/libretto/fitting.py#L372-L401) remains necessary to report checked coefficients on exactly the final eligible panel. These counts exclude optional background cleanup, numerical refinement and bootstrap fits. Call counts alone do not predict a speedup. The cost depends on the number of nonzeros, the width and conditioning of each trial basis and the evidence collected.

The paths also differ on failure. [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/nnls_sparse.py#L286-L304) warns on immediate deletion and re-addition of the same member or on reaching its iteration limit, then attempts a final fit. Libretto treats an immediate reversal as a calculation failure. Without a no-change iteration by iteration 1,000, it raises an error. A no-change iteration exactly at the limit succeeds.

## When can roundoff change the answer?

A very small coefficient can make a visible difference when it provides the only explanation for an observed channel. This happens because the log score measures **relative** differences in probability. Changing a probability from $10^{-16}$ to $2\times10^{-16}$ adds $\log 2$ to each event's log score. The change in squared residual can be undetectable.

### Five mutations decide the fit

Consider a [test case with a known solution](tests/test_sparse_scores.py). Label the columns A, B and C.

$$
x=\begin{pmatrix}47278\\78808\\5\end{pmatrix},\qquad
C=\begin{pmatrix}3/8&1/2&0\\5/8&0&1\\0&1/2&0\end{pmatrix}.
$$

The full fit is exact with coefficients $(126061\tfrac13,10,19\tfrac23)$. Now try deleting C. The remaining columns are independent. With coefficients $(126088,0)$, the residual $(-5,3,5)$ is orthogonal to both. This verifies the unique optimum, including the zero for B. All five observations in the third channel must therefore be scored at the floor in this trial.

The table shows what happened with the [versions below](#sources-and-versions). Both solvers used 0.001 in each direction. The extra digits show which side of the threshold a decision falls on.

| Quantity | MuSiCal using SciPy directly | Libretto with refinement |
|---|---:|---:|
| B coefficient in the trial without C | $4.23\times10^{-11}$ | 0 |
| Third-channel probability before flooring | $1.68\times10^{-16}$ | 0 |
| Loss on deleting A | 0.25952 | 0.25952 |
| Loss on deleting B | 0.00101935 | 0.00101935 |
| Loss on deleting C | **0.00099888** | **0.00101935** |
| Accepted deletions | C, then B | None |
| Final positive coefficients | A only | A, B and C |

An error of much less than one mutation in a **trial** solution changes whether two signatures survive. This is a deliberately sensitive example. It says little about how often such cases occur. The [observed workloads](#observed-tumor-spectra) provide a separate check.

### Which calculations get extra precision?

For a basis $M$, the nonnegative least squares optimality conditions can be written

$$
h\geq0,\qquad g=M^\top(Mh-x)\geq0,\qquad h_jg_j=0.
$$

Both packages ordinarily use SciPy NNLS. Libretto uses a direct dot-product ratio for a single column. It applies two further checks where the result can affect a decision.

- **Signs.** For example, a small positive gradient at a zero coefficient can conceal a negative gradient once rounding is taken into account. Intermezzo's [support check](https://github.com/genomescale/intermezzo/blob/main/src/intermezzo/numerics.py#L219-L272) considers residuals, uncertainty in the dot products and conditioning of the active columns. A well-separated solution can pass using ordinary floating-point arithmetic.
- **Magnitude.** In a [scored projection](https://github.com/genomescale/intermezzo/blob/main/src/intermezzo/numerics.py#L282-L311), write $a=t\sqrt{16\,\epsilon_{\rm mach}\max(\operatorname{shape}(M))}$. If a coefficient is below $a$ and some occupied row has $z_f<a\max_j M_{fj}$, the implementation checks for a small positive coefficient to refine. With only zero coefficients in doubt it checks the signs. This scale controls when to investigate, never the minimum reported exposure.

When needed, [refinement](https://github.com/genomescale/intermezzo/blob/main/src/intermezzo/numerics.py#L36-L131) represents the supplied binary64 numbers as rationals, solves the equations on the active columns and checks excluded columns, changing the active set if necessary. The result returns to binary64 for scoring. This protects specific discrete decisions. It cannot recover precision lost in the original data or remove uncertainty in the biological interpretation.

Even an exact solve need not identify a unique mixture. Suppose $A=(1,0)$, $B=(0,1)$ and $D=(A+B)/2$. A learned profile equal to D has exact representations using either D alone or equal parts A and B. For a tumor with counts $(9,1)$ these two panels can give $(5,5)$ and $(9,1)$ respectively. [Libretto records some alternative supports](docs/fitting.md#numerical-decisions-and-evidence) when it finds them. Absence of a warning does not establish uniqueness.

## When does a weak match disappear?

A catalog component can survive the likelihood search and still be excluded from the panel. [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L122-L144) and [Libretto](src/libretto/fitting.py#L345-L360) implement the same background rule when enabled. For each matched profile $w$ consider a weight $0<h_j<1$ and its contribution $v_f=h_j C_{fj}$. Remove the contribution if **both** conditions hold.

$$
\sum_{f:v_f>0.01}v_f<0.15,\qquad
\frac{\max_f v_f}{\max_f w_f}<0.25.
$$

Exactly 0.01 does not enter the sum. Reaching either 0.15 or 0.25 protects the reference. The packages sum the included entries with NumPy and `math.fsum` respectively, so check the stored numbers if a decision falls at the boundary. Both flag the removals using the original contributions and refit the survivors once.

[MuSiCal's matching function](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L159-L193) defaults to no cleanup, with a suggestion to enable it for 96 rows. Libretto enables cleanup by default and requires recognized or declared SBS96 channels. For a different channel system turn cleanup off. The meaning of a 1% per-channel contribution depends on the resolution of the spectrum.

### A 10% match and a 100-mutation exposure

Let $A=(0.5,0.5,0)$, $B=(0,0,1)$ and $w=(0.45,0.45,0.10)$, padded with 93 zero rows and declared SBS96. Use cutoff 0.01 and disable connections. Both implementations produce the following results.

| Stage | A | B | Interpretation |
|---|---:|---:|---|
| Matching before cleanup | 0.9 | 0.1 | The profile is reconstructed exactly. |
| Matching after cleanup | 0.9 | 0 | B contributes 0.10 above the channel threshold. Its peak ratio is $2/9$. |
| Refitting $(450,450,100)$ with both offered | 900 | 100 | There is no background cleanup for patient exposures. |

Compare MuSiCal's returned `sig_map` to Libretto's `B`, inserting zeros for absent rows. In this example MuSiCal's returned model still has the raw 0.1 in `model.H`. Libretto saves the pre-cleanup coefficients and removal evidence in `diagnostics.fits[k]`.

If only A reaches the panel, a basic fit still estimates 900 for A. [Libretto's specimen refit](src/libretto/fitting.py#L238-L250) rejects this panel because it offers no support for the occupied third channel. This check is on the **offered** columns. Sparse selection may subsequently set the only covering coefficient to zero.

There is also a separate decision about novel signatures. With a positive `thresh_new_sig`, [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L104-L120) can carry a learned profile forward under its own name when its match cosine is below that threshold. The default is zero. Libretto builds panels from catalog entries only. A component left empty by cleanup has zero weights and an undefined cosine. If none of the components supplies a match, `NoPanelError` identifies the failed panel.

## Which signatures reach the patient?

Both packages can use [MuSiCal's connected groups](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/utils.py#L72-L83) for SBS96. These are SBS2 with SBS13, SBS17a with SBS17b, and SBS10a, SBS10b, SBS10c, SBS10d with SBS28. Connections are off by default in the standalone fits. When enabled, the stage matters.

| Stage | What connections do | What to inspect |
|---|---|---|
| Matching | Append available missing partners of direct hits after matching and cleanup. | The candidate panel can include a reference with no matching weight. |
| Fitting or refitting | Restore offered partners of selected references before the final least-squares solve. | A restored member may still receive zero exposure. No absent column is fetched from elsewhere. |

The [MuSiCal panel builder](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L146-L157) and [Libretto panel builder](src/libretto/fitting.py#L111-L123) append extra partners in sorted order. In Libretto, `build_panel` takes the union of direct hits for the requested components and an optional base in catalog order. Only the direct hits trigger the extra partners. Both implementations can warn of incomplete groups in refitting.

For example, offer the first two unit vectors under the illustrative names SBS2 and SBS13, with the remaining SBS96 rows zero. For counts $(1,1)$ the cost of dropping either is about 17.73. At the deliberately large cutoff 20, the first loses the tie and is removed. [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/nnls_sparse.py#L296-L304) and [Libretto](src/libretto/fitting.py#L372-L401) can restore it through the second member, yielding exposures $(1,1)$ again. A final positive coefficient alone does not show whether that member survived selection independently.

### Which patients supplied the panel?

[MuSiCal's `DenovoSig.assign`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L1090-L1106) trims the fitted signatures to those with positive total exposure after refitting. Libretto's [calibration results](docs/calibration.md) distinguish the complete matching panel from its **training-active** subset. A training-active reference has a positive final coefficient in at least one trainer. The count of such references enters calibration.

A screened Cornetto discovery can supply an initial and a cleaned fit. Libretto can calibrate matching alone on the initial cohort and both cutoffs on the cleaned cohort. A [removed specimen](src/libretto/_calibration.py#L305-L338) can then draw on the cleaned training-active references plus matches to the initial components that flagged it. The [two-pass example](libretto-clean-room-specification.md#a-verified-two-pass-experiment) shows how the training columns change. A cleaned analysis supplied with the complete original observations can verify even the removed columns. A correctly identified subset verifies only the supplied survivors. Supplying learned profiles alone loses that evidence and triggers a warning.

## What does resampling measure?

A specimen bootstrap and a calibration simulation ask different questions, even when both start from the same count matrix.

| | Libretto specimen bootstrap | MuSiCal grid validation and Libretto calibration |
|---|---|---|
| Question | Would a new sample of this tumor's observed mutations support the same exposures? | Could the proposed catalog model generate a cohort from which the learned signatures can be recovered? |
| Sampling probabilities | Observed channel proportions | Fitted intensities divided by their sum |
| Number of trials per tumor | Observed or supplied burden | Rounded fitted burden |
| Repeated analysis | Sparse fit to the same offered panel, including any partner restoration | De novo discovery at the observed rank |
| Typical output | Exposure intervals and frequencies of positive coefficients | Recovery errors and a selected cutoff or pair of cutoffs |

[MuSiCal's standalone refit](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L22-L56) returns point estimates. [Libretto's refit](src/libretto/fitting.py#L689-L728) defaults to 100 draws, 95% intervals and seed 1. For a point comparison specify `draws=0`. A proportion vector alone gives no indication of whether it represents ten mutations or ten thousand. For proportions Libretto needs a supplied burden to resample.

[Each specimen](src/libretto/fitting.py#L596-L679) starts a fresh PCG64 generator at the same seed and samples only the occupied channels, in order. Identical observations and burdens therefore give identical draws. The intervals describe each specimen conditional on the panel and cutoff. Draw number 17 across specimens should not be treated as a joint simulation of the study.

For $R$ draws and central level $c$, the two zero-based percentile positions are $u=(R-1)(1-c)/2$ and $R-1-u$. Libretto [interpolates between neighboring values](src/libretto/fitting.py#L568-L593). It partitions one specimen's buffer in place and preserves the original draw order separately if requested. Repeated spectra are common at small burdens. The first 16 distinct spectra per specimen can supply fits for identical subsequent draws. Their multiplicities still count in the interval and frequency estimates.

### A frequency can change at a tie

Take counts $(448,64)$ and two connected columns $(7/8+d,1/8-d)$ and $(1/8,7/8)$, padded to SBS96. With both columns available in the final solve, the second is positive exactly when the resampled second-channel count $y$ satisfies

$$
\frac{y}{512}>\frac18-d.
$$

In the [100-draw example](tests/test_assignment_signs.py) at seed 1, 43 draws have $y>64$ and five have $y=64$. Moving from $d=0$ to $d=2^{-41}$ changes the frequency from 43% to 48% with exactly the same counts. At the tie the new exposure fraction is only about $6\times10^{-13}$. Strict positivity is a reproducible definition. It need not imply an appreciable biological contribution. Report the exposure magnitudes alongside their frequencies.

## How many discoveries does calibration need?

The [MuSiCal paper](https://doi.org/10.1038/s41588-024-01659-0) describes simulation to evaluate assignment thresholds. The authors' [full pipeline notebook](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/examples/example_full_pipeline.ipynb) illustrates joint and sequential searches. Specifying the search is essential to a comparison.

[MuSiCal's `assign_grid`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py#L254-L283) collapses matching thresholds that give the same set of signatures. The first representative supplies the refits. [`DenovoSig.validate_grid`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L1412-L1478) simulates for every distinct matching panel paired with every supplied refit threshold. A validation replicate is an entire simulated dataset and rediscovery. Each rediscovery may itself fit many replicates. The default number of **validation** replicates is one.

Grid functions can receive just one point. Without explicit arrays, the standalone grid uses 0.001 for both coordinates. [`DenovoSig.assign_grid`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L1108-L1157) uses 0.01 for both. [Libretto's default grid](src/libretto/calibration.py#L22-L26) has 15 values.

```text
0.0001  0.0002  0.0005  0.001  0.002  0.005  0.01  0.02  0.05  0.1  0.2  0.5  1  2  5
```

[Libretto searches sequentially](src/libretto/calibration.py#L165-L242).

1. Vary the matching cutoff while holding refitting at the first grid value. Evaluate the first occurrence of each panel **set**, retaining its order. Choose a winner from these candidates.
2. Hold the winning panel and its order fixed. Vary the refit cutoff over the entire grid. Evaluate the first cutoff afresh as well. A matching-only run omits this search.

A failed candidate stops Libretto's search with the stage and cutoffs recorded. For example, [a panel can become empty at the last matching threshold](libretto-clean-room-specification.md#an-empty-panel-late-in-the-search) even after several usable candidates. Removing that threshold changes the experiment.

Suppose the matching grid gives $P$ distinct panels and the refit grid has $G$ values. With one validation replicate per candidate the following costs apply.

| Search | Rediscoveries | Example with $P=7$, $G=15$ |
|---|---:|---:|
| Joint | $PG$ | 105 |
| Sequential matching only | $P$ | 7 |
| Both sequential stages | $P+G$ | 22 |

With one panel the sequential route actually costs one **more** discovery than the joint route. More importantly, the first-stage winner at a permissive refit threshold may lose at another threshold. The time saved by a sequential search can therefore change which model is selected.

### Reusing deterministic fits

A larger cutoff can turn a rejected deletion into an accepted one or an accepted addition into a rejected one. A deletion already accepted remains acceptable and an addition already rejected remains unacceptable **if the same subset is reached**. The earliest possible change on a recorded path is bounded by the smallest rejected deletion loss or accepted addition gain along it.

[Libretto records that boundary](src/libretto/fitting.py#L285-L342) per target and [repeats the fit at or above it](src/libretto/fitting.py#L495-L514). It reuses only fits on the same ordered basis within a search. The three-channel example illustrates why storing just the final subset would be insufficient. Its first breakpoint comes from a rejected deletion. Its next comes from an accepted addition.

In the [Libretto implementation benchmarks](docs/performance.md#current-implementation), the short calibration required 182 sparse searches in place of 324 and still performed 22 rediscoveries. With the usual stopping settings the corresponding counts were 208 and 336 with 23 rediscoveries each. The latter median runtime fell from 4.96 to 4.68 seconds. These comparisons concern two versions of Libretto. The expense of repeated de novo discovery remains.

### A fresh experiment for each candidate

For specimen $n$ let $z_n$ be the training fit and $s_n$ its sum. The simulation law is

$$
X^*_{\cdot n}\sim\operatorname{Multinomial}
\left(\operatorname{round}(s_n),z_n/s_n\right).
$$

The score floor never supplies synthetic mutations. [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/utils.py#L258-L269) draws from NumPy's global random state using the [reconstructed training counts](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/utils.py#L288-L311). [Libretto](src/libretto/calibration.py#L42-L62) computes fitted totals with `math.fsum`, requires totals greater than 0.5 and rounds ties to even. It checks that a structural zero received no counts.

Libretto derives separate PCG64 streams for matching and refitting from the root seed. Each stream starts again for each observed pass. Each evaluated candidate draws all training spectra in order over the full channel axis, then takes a 64-bit child seed for a fixed-rank Cornetto run. Duplicate matching panels consume no draws. A verified discovery supplies settings and the default root seed. With profiles alone, the defaults are current Cornetto settings and seed 1. [MuSiCal re-instantiates the discovery model](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L1167-L1217) without passing the original seed. Matching integer seeds across packages does not synchronize the simulations.

For a [worked example](libretto-clean-room-specification.md#one-matching-panel-and-four-refit-trials), take two unit vectors, a learned profile $(0.5,0.5)$ and one tumor $(990,10)$ with 94 trailing zeros. With cleanup enabled, connections off and grid $(0.0001,0.2,0.5,5)$, every match gives the same panel. At seed 1 the first-stage fit yields a simulated $(988,12)$ and its identical second-stage fit yields $(989,11)$. At 0.5 and 5 the weak reference drops out of the trainer fit. Those simulations contain only 990 mutations. The five evaluations have separate child seeds. Suppose every rediscovery recovers the original profile exactly. The two sparsest fits both pass, so the larger refit cutoff wins. The selected pair is $(0.0001,5)$. Both references remain in the matching panel and only the first is training-active.

## How are simulations judged?

Signatures can return in any order. Both workflows pair the simulated columns $w^*_j$ to the observed $w_i$ by finding a permutation $\pi$ minimizing

$$
D(\pi)=\frac1K\sum_i
  \left(1-\frac{w_i^\top w^*_{\pi(i)}}
  {\lVert w_i\rVert_2\lVert w^*_{\pi(i)}\rVert_2}\right).
$$

[MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/utils.py#L241-L255) uses SciPy linear assignment. [Libretto](src/libretto/calibration.py#L65-L80) calls [Cornetto's assignment routine](https://github.com/genomescale/cornetto/blob/848a1b024d71c426b7f92f8fa459653534a1a864/src/cornetto/selection.py#L18-L83), which compares sums of the represented cosine costs exactly and takes the lexicographically first optimal permutation. Libretto uses `math.fsum` for the reported mean's numerator. Different assignments at a tie can have the same cosine cost but different channel errors.

### A test of recovery before a preference for sparsity

The closest comparison is [MuSiCal's default `pvalue` selection](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L1332-L1398) with one validation replicate and `grid_selection_use_H=False`. [Libretto's comparison](src/libretto/calibration.py#L81-L129) uses the same two kinds of errors. Within the candidate list the first smallest mean cosine distance identifies the reference. Flatten the $F K$ absolute differences between observed and paired simulated profiles. Test whether the reference tends to have **smaller** errors than each challenger by a one-sided Mann–Whitney test.

Repeat on the upper tail. Compute the pooled 95th percentile and set entries **at or below** it to zero in both vectors, retaining their lengths. A challenger must have both probabilities strictly above 0.05. Among survivors, prefer the fewest distinct references with positive training exposure.

| Decision | MuSiCal | Libretto |
|---|---|---|
| Candidate population | Prefers points without new signatures when available. Can compare a joint grid. | Catalog entries only. Each search has its own reference. |
| Repeated simulations per point | Can average aligned profiles before taking absolute errors. | One simulated cohort per evaluated candidate. |
| Reference and tail | Compares the reference to itself. Computes both tests. A [constant masked sample](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/utils.py#L453-L486) gives 0.5 for a one-sided test. | Keeps the reference. Skips the tail if the full test fails. A common constant gives 1. Both conventions pass the constant tail. |
| Final tie under the default test | Largest matching cutoff, then largest refit cutoff. | Largest evaluated cutoff in the current search. A duplicate is ineligible. |
| Other criteria | Can consider de novo exposure errors or use a cosine-distance window. | Uses aligned profile errors and training complexity. |

In the [upper-tail example](libretto-clean-room-specification.md#a-challenger-rejected-only-by-the-upper-tail), the reference has 48 errors of 0.0001 and 48 of 0.0002. The challenger has 48 of 0.0001, 40 of 0.0002 and eight of 0.0004. The full test gives $p\approx0.286$. The pooled cutoff is 0.0002. After masking, the reference has 96 zeros, the challenger has 88 zeros and eight large errors, and $p\approx0.002$. Even a simpler challenger loses. Discarding small entries would leave the reference empty.

A passing result says that this procedure did not reject the candidate on the simulated data. Channels in a probability profile are constrained to sum to one. A single simulation can favor one candidate by chance. Neither the test nor equality of selected cutoffs establishes equivalence of the biological explanations.

## Controlled comparisons

### Observed tumor spectra

**The two implementations selected the same ordered panels in all nine cohorts.** All 142 positive matching weights and all 1,585 positive specimen exposures occupied the same entries in the two analyses. The largest absolute difference in a matching weight was $3.33\times10^{-16}$. Every refitted exposure agreed exactly in this run.

The inputs were SBS96 spectra from Hartwig's reanalysis of the TCGA subset of PCAWG. After excluding cases classified as MMRD or POLE, all diagnosis groups with 15–25 eligible tumors were included. The 23 bladder carcinomas include the 22 urothelial carcinomas. This gives 169 cohort memberships across **147 distinct specimens**. The two overlapping cohorts use different sets of learned profiles.

| Cohort | Specimens | Learned profiles | Panel size | Positive match weights | Positive exposures |
|---|---:|---:|---:|---:|---:|
| Endometrial endometrioid carcinoma | 15 | 6 | 15 | 21 | 161 |
| Oropharyngeal squamous cell carcinoma | 15 | 6 | 10 | 15 | 130 |
| Squamous cell carcinoma of the cervix | 16 | 6 | 16 | 17 | 191 |
| Dedifferentiated liposarcoma | 17 | 5 | 14 | 17 | 187 |
| Endometrial serous carcinoma | 19 | 4 | 6 | 7 | 113 |
| IDH-mutant diffuse glioma | 21 | 6 | 16 | 21 | 174 |
| Oral squamous cell carcinoma | 21 | 6 | 11 | 13 | 185 |
| Urothelial carcinoma of the bladder | 22 | 5 | 14 | 18 | 210 |
| Bladder carcinoma | 23 | 5 | 11 | 13 | 234 |
| **Total** | **169** | **49** | **6–16 per cohort** | **142** | **1,585** |

Within each cohort both packages received the **same** selected initial consensus profiles from Cornetto. The discovery run tested ranks 1–6 with five replicates each, seed 42, one worker and otherwise default settings. The catalog was COSMIC v3.6 SBS GRCh37 with 101 columns in file order. Channel rows were aligned by label, preserving the supplied values without renormalization.

Both implementations used 0.001 for matching and refitting, with matching cleanup enabled, connections disabled and no bootstrap. After comparing the panel orders, each package fit the original counts to the same panel. Results were expanded to 101 reference rows with zeros for missing entries. A positive entry means a coefficient strictly above zero. Each reference–component or reference–specimen combination counts separately.

This experiment isolates **fixed-cutoff assignment conditional on the supplied discoveries**. It does not compare the two discovery procedures, the cutoff searches, bootstrap uncertainty or the correctness of the biological labels. A different catalog, reference order or threshold can expose differences absent here.

### Runtime on a synthetic SBS96 example

The [benchmark generator](benchmarks/benchmark.py#L12-L25) creates 101 references, four noisy two-reference mixtures and six tumors. The matched panel contains eight references. Every matching weight and every coefficient in the two specimen comparisons agreed exactly after alignment.

| Timed operation | MuSiCal median | Libretto median |
|---|---:|---:|
| Match four profiles against 101 references | 236.74 ms | 260.40 ms |
| Refit six tumors on the eight matched references, no draws | 3.46 ms | 4.93 ms |
| Fit six tumors to all 101 references | 524.63 ms | 560.24 ms |

MuSiCal was faster in all three comparisons. The narrow panel made the biggest difference to the absolute time in both implementations. Restricting a catalog to a panel also changes the allowed biological explanations. The comparison on all 101 columns uses MuSiCal `refit` and Libretto `fit`. The eight-column comparison uses both specimen refit functions. The software returns different diagnostics and performs different numerical checks. These timings cannot isolate the cost of any one check.

Each operation ran once per implementation to warm up, then six times each with alternating order in the same process. The timings requested one native thread, excluded input conversion and panel preparation and included result construction. They describe this workload and environment. For repeated simulations or bootstrap intervals, the number of fits can matter far more than the cost of one.

## How to compare two analyses

The following recreates the synthetic comparison from a Libretto checkout with both packages importable and `benchmarks/` on the Python path. Use one native thread for the timing experiment. It prints the medians in milliseconds, checks both panel orders and reports support disagreements and maximum absolute coefficient differences after alignment.

```python
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import musical.refit as mu
import libretto as li
from benchmark import spectra


def timed(first, second):
    times = [[], []]
    results = [None, None]
    for trial in range(7):
        for index in ((0, 1) if trial % 2 == 0 else (1, 0)):
            operation = (first, second)[index]
            start = perf_counter()
            results[index] = operation()
            elapsed = perf_counter() - start
            if trial:
                times[index].append(elapsed * 1000)
    print("Median ms", *(round(median(t), 2) for t in times))
    return results


def matrix(frame):
    return li.Matrix(frame.to_numpy(), rows=tuple(frame.index),
                     cols=tuple(frame.columns), channel_system="SBS96")


def compare(frame, values, columns):
    assert frame.columns.equals(columns)
    assert frame.index.is_unique and frame.index.isin(C.columns).all()
    a = frame.reindex(C.columns, fill_value=0.0).to_numpy()
    assert a.shape == values.shape
    assert np.isfinite(a).all() and np.isfinite(values).all()
    print("Different positive entries", np.count_nonzero((a > 0) != (values > 0)))
    print("Largest absolute difference", np.max(np.abs(a - values)))


x, w, catalog = spectra(6)
X, W = pd.DataFrame(x.astype(float)), pd.DataFrame(w)
C = pd.DataFrame(catalog.values, columns=catalog.cols)
counts, profiles, references = map(matrix, (X, W, C))

(selected, weights, _), matched = timed(
    lambda: mu.match(W, C, thresh=.001, clean_W_s=True, connected_sigs=False),
    lambda: li.match(profiles, references, cutoff=.001, cleanup=True, connections=False),
)
assert tuple(selected.columns) == matched.panel
compare(weights, matched.B, W.columns)

panel = C.loc[:, list(matched.panel)]
(h, _), refitted = timed(
    lambda: mu.refit(X, panel, thresh=.001, connected_sigs=False),
    lambda: li.refit(counts, references, panel=matched.panel,
                     cutoff=.001, connections=False, draws=0),
)
compare(h, refitted.H, X.columns)

(h, _), fitted = timed(
    lambda: mu.refit(X, C, thresh=.001, connected_sigs=False),
    lambda: li.fit(counts, references, cutoff=.001, connections=False),
)
compare(h, fitted.H, X.columns)
```

### If the results disagree

| First difference | What to check next |
|---|---|
| Input profile or target | Align channel labels and check units, genome build, normalization and specimen membership. Preserve ordered column identities. |
| Positive matching weights | Compare the full NNLS support and first divergent move. Inspect contributions before cleanup and the peak and mass thresholds. |
| Candidate panel | Check novel-signature handling, connected partners, the screening pass and any trimming to training-active signatures. |
| Exposure at a fixed panel | Compare the trial projections, residuals and fitted channel intensities. Alternate mixtures can have the same reconstruction. |
| Bootstrap frequency | Supply the same observed counts, panel, burden and draw sequence. Check how many draws land on a positivity boundary. |
| Calibration winner | Compare the first occurrence of each panel, training complexity, fitted burdens, simulated counts, fixed-rank settings, alignment and test outcomes in order. |

For a difficult calibration comparison, first hold recovered profiles fixed and test only the winner selection. Then hold the simulated count matrices fixed and compare rediscovery. Only then reintroduce independent simulations. This separates disagreements over how to judge the same evidence from differences in the evidence each implementation generated.

## Sources and versions

- **Method.** Jin, Gulhan and colleagues, [*Accurate and sensitive mutational signature analysis with MuSiCal*](https://doi.org/10.1038/s41588-024-01659-0), *Nature Genetics* **56**, 541–552 (2024). See the [original software and method credits](README.md#original-methods-and-software) for MuSiCal, Cornet and Sonata.
- **MuSiCal.** The comparison uses [`2b0c246`](https://github.com/parklab/MuSiCal/tree/2b0c246972376911893b65868c1b756671ef3436), particularly [sparse fitting](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/nnls_sparse.py), [matching and refitting](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/refit.py) and [validation](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py).
- **Libretto.** Measurements use [`ac326cd`](https://github.com/genomescale/libretto/tree/ac326cdd77e4f770f48bfa17d9f35c4620497170). The [specification](libretto-clean-room-specification.md), [fitting notes](docs/fitting.md), [calibration notes](docs/calibration.md) and [implementation measurements](docs/performance.md) give further examples and checks.
- **Cornetto.** Observed discovery uses [`848a1b0`](https://github.com/genomescale/cornetto/tree/848a1b024d71c426b7f92f8fa459653534a1a864). For the discovery comparison, see [How Cornet and Cornetto differ](https://github.com/genomescale/cornetto/blob/main/cornetto-method-comparison.md).
- **Environment for the controlled comparisons.** macOS 26.7.3 arm64, Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1 and pandas 3.1.2. Dependencies and their numerical libraries can change runtime and behavior at a floating-point boundary.
