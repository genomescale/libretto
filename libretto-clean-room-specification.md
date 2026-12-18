# Libretto — matching, refitting and calibration of mutational signatures

**Mathematical and functional specification for independent implementation**

17 December 2026 · [Calibration](#8-simulation-based-calibration) · [Diagnostics](#diagnostic-outputs) · [Worked examples](#10-worked-examples) · [Verification](#11-verification-and-numerical-behavior) · [Method sources](#12-method-sources-and-scope)

Given a spectrum and a catalog of mutational signatures, which signatures help explain the spectrum, and how much does each contribute? **Nonnegative least squares (NNLS) estimates the coefficients. A change in multinomial log likelihood determines which signatures to keep.** These two criteria can favor different fits.

The same calculation serves two purposes. **Matching** decomposes a learned signature into contributions from reference profiles. **Refitting** estimates contributions to an observed specimen. Matching can remove weak background contributions before building a panel. Refitting can resample the observed mutations to measure the stability of the estimates.

**Calibration** chooses the two sparsity cutoffs for a cohort. It asks whether a catalog model fitted to the training specimens can generate a synthetic cohort from which Cornetto recovers the observed de novo profiles. Among models that pass the recovery tests, Libretto prefers the one using the fewest distinct reference signatures across training specimens.

This specification describes the calculations, the information needed to interpret the results and the numerical decisions that affect reproducibility. Only calibration depends on a conforming implementation of Cornetto. The [reference reproducibility appendix](#reference-reproducibility) describes how to repeat specific random draws.

**Contents**

| Section | Question |
|---|---|
| [1. Scope of the analysis](#1-scope-of-the-analysis) | Which calculations belong together? |
| [2. Inputs and settings](#2-inputs-and-settings) | What is a valid target, catalog or panel? |
| [3. Fitting and scoring one subset](#3-fitting-and-scoring-one-subset) | How do count and probability inputs relate? |
| [4. Bidirectional selection](#4-bidirectional-selection) | When does a signature leave or re-enter? |
| [5. Matching](#5-matching) | How does cleanup affect the decomposition and the candidate panel? |
| [6. Refitting](#6-refitting) | What do the coefficients, assignments and residuals mean? |
| [7. Bootstrap uncertainty](#7-bootstrap-uncertainty) | What varies across draws and what stays fixed? |
| [8. Simulation-based calibration](#8-simulation-based-calibration) | How does calibration [verify inputs](#verify-the-observed-discovery), [inherit settings](#inherit-the-discovery-experiment) and compare rediscovered profiles? |
| [9. Results and failures](#9-results-and-failures) | Which [diagnostics](#diagnostic-outputs) establish how the result was obtained? |
| [10. Worked examples](#10-worked-examples) | What numerical answers should an implementation produce? |
| [11. Verification and numerical behavior](#11-verification-and-numerical-behavior) | Which properties should survive optimization and serialization? |
| [12. Method sources and scope](#12-method-sources-and-scope) | Which conventions are defined here and how do they compare with the published methods? |
| [Reference reproducibility](#reference-reproducibility) | Which conventions reproduce the seeded examples? |

## 1. Scope of the analysis

Basic fitting, matching and refitting each analyze one target spectrum at a time. A fixed cutoff governs selection within a fit. Calibration evaluates the training cohort as a whole to choose cutoffs for subsequent analyses.

| Analysis | Target | Available profiles | Primary result |
|---|---|---|---|
| Basic fitting | One or more nonnegative spectra in the supplied units | An ordered basis | Sparse coefficients and reconstruction |
| Matching | De novo probability profiles | The supplied reference catalog | Component-to-reference weights and an ordered panel |
| Refitting | Specimen mutation counts or proportions | A selected panel, possibly the whole catalog | Exposures, fractions, channel assignments and optional uncertainty |
| Calibration | Original counts and corresponding de novo profiles from one discovery pass | The supplied reference catalog | Matching cutoff, decomposition and ordered candidates, optionally the refit cutoff, positive trainer counts and training-active panel |

A **panel** is the ordered list of signatures allowed to compete for a target. A **selected set** is the subset reached by the stepwise search. A **positive assignment** is a strictly positive coefficient in the final estimate. These sets can differ.

```text
                 One target and an ordered basis
                               │
                 NNLS on all offered profiles
                               │
              Alternate deletion and addition
                 using fresh NNLS trial fits
                               │
                 Selected set of signatures
                   ┌───────────┴─────────────┐
                Matching                  Refitting
                   │                         │
              Final NNLS           Optional partner expansion
                   │                         │
           Optional cleanup              Final NNLS
            and one refit                    │
                   │                Specimen estimates
        Decomposition weights                │
                   │                Optional repetition from
           Union of matches         the full offered panel for
         and optional partners      each resampled spectrum
```

The study design determines cohort eligibility, catalog composition and which candidates each specimen receives. Libretto excludes no signature by name. The observed discovery and any screening precede calibration. Calibration uses Cornetto for a single pass at a fixed rank on each simulated cohort. If that capability is unavailable, calibration stops before fitting and reports the missing requirement. Analyses with prescribed cutoffs remain available.

## 2. Inputs and settings

### Matrices and units

Let $F$ count mutation channels, $J$ reference signatures, $K$ de novo components and $N$ specimens. Every dimension in use is positive. Write $C$ for the reference matrix and $\mathcal P$ for the ordered list of indices offered to a fit. A subscript on a matrix selects columns in the stated order.

| Symbol | Shape | Meaning and units |
|---|---|---|
| $C$ | $F\times J$ | Reference profiles, probabilities within each column |
| $W$ | $F\times K$ | Learned profiles supplied for matching, probabilities within each column |
| $X$ | $F\times N$ | Specimen spectra, normally counts of mutations |
| $B$ | $J\times K$ | Final matching weights on the supplied profile scale |
| $H$ | $J\times N$ | Final refit coefficients, normally estimated mutation counts |
| $CB,\quad CH$ | $F\times K,\quad F\times N$ | Reconstructions in the respective target units |

A profile describes the distribution of mutations among channels, conditional on the process that produced them. An observed count of zero and an unobserved channel carry different information. An empty, masked or missing observation invalidates the input.

A single target spectrum of length $F$ in basic fitting, matching or refitting represents one column. Its identity is the supplied name or, if unnamed, position 0. The result retains the target axis even for one specimen or one component. Reference bases and the inputs to calibration always have two axes. Calibration concerns either the initial or the cleaned discovery pass, with the appropriate training counts for that pass.

### Validation and order

**Numerical validity.** All entries are real, finite and nonnegative. Each target and basis column has a finite, strictly positive total. Counts are nonnegative integers. Sum each observed count column in exact integer arithmetic before conversion for fitting. Preserve that burden through specimen resampling. Real-valued calculations use binary64 precision. Integer inputs to those calculations must convert exactly. Unsafe integer accumulation or a total outside the range that fitting or sampling can represent invalidates the analysis before fitting or drawing. The input values remain unchanged.

**Channel correspondence.** Every spectrum uses the same channel system. Named channel axes agree in both identity and order. An explicit alignment by name can precede the analysis. Unnamed axes have equal lengths and a shared positional interpretation. A recorded positional axis matches the original unnamed axis in its original order. Mixed axes with uncertain alignment are invalid. Stripping a label cannot resolve a disagreement.

**Identity and order.** An identifier is a nonempty string or an integer. Identifiers are unique within each axis and retain their types. Missing values and booleans cannot serve as labels. Component, specimen and reference identities occupy separate axes, so a name may recur across them, as when matching a catalog to itself. An unnamed axis receives zero-based positions once, before any subsetting. These positions convey order alone. Two profiles with identical values remain distinct candidates if their identifiers differ. A specified panel is a nonempty ordered list of distinct available reference identifiers. Without a restriction, the panel is the entire catalog in its supplied order. Ties are resolved in panel order.

**Profile mass.** For every probability column $p$ of $C$ or $W$, the admissible rounding error satisfies

$$
\left\lvert\sum_f p_f-1\right\rvert\leq \eta,
\qquad \max_f p_f\leq 1+\eta,
\qquad \eta=10^{-6}+10^{-10}.
$$

These limits accommodate small rounding discrepancies in stored profiles. Fitting uses the values as supplied. Normalization of a rounded catalog and adjustment for sequence opportunity are separate preparation decisions recorded with the inputs.

**Channel systems.** The general calculation accepts any positive number of channels. Two features require exactly 96 aligned rows representing the pyrimidine-oriented single-base substitution channels (SBS96). These are background cleanup in matching, including during calibration, and connected signatures wherever enabled. Connections also require named references.

Each of the six substitutions from C or T to a different base occurs once for every ordered pair of flanking bases. A recognized one-to-one mapping from row labels or an explicit study declaration of the channel system and order establishes this correspondence. Custom or unnamed rows are valid with that declaration. Row count alone is insufficient. Before fitting, reject conflicting mappings, an unknown system or a different system when an enabled feature requires SBS96, identifying the affected feature. For example, a 96-row matrix of unrelated features can be matched with cleanup and connections disabled. Default matching on that matrix fails because cleanup is enabled.

### Defaults

| Setting | Default | Interpretation |
|---|---|---|
| Selection cutoff $\varepsilon$ | 0.001 | Finite and nonnegative. One cutoff governs both directions in a fit. Matching and refitting may use different values. |
| Background cleanup | Enabled | Applies only to SBS96 matching, including during calibration. |
| Connected signatures | Disabled | The groups and timing of expansion are described in Sections 5 and 6. |
| Specimen bootstrap count $R$ | 100 | Nonnegative integer for specimen refitting only. Zero gives the observed fit alone. |
| Root seed | 1 for refitting. Calibration inherits the discovery seed when available, otherwise 1. | Unsigned 64-bit integer from 0 through $2^{64}-1$, inclusive. |
| Interval level $c$ | 0.95 | Finite, $0<c<1$ |
| Calibration grid | 15 cutoffs in [Section 8](#8-simulation-based-calibration) | One strictly increasing sequence shared by both searches |
| Calibration scope | Both cutoffs | Matching alone is also possible. |
| Parallelism during calibration | One worker | A positive integer specifies the workers available to each fixed-rank discovery. |

Cutoffs are in natural log units per mutation. Calibration explores its grid independently of the standalone cutoff. A subsequent calibrated fit uses the selected value for that analysis. Settings are validated before fitting. Logical switches have two states. Truth values are invalid as numbers, as are fractional values for integer settings.

**Seeds.** Every root and every child seed is an unsigned 64-bit integer in $[0,2^{64}-1]$. An explicit root, including zero, takes precedence over the default. Explicit and inherited seeds undergo the same checks before fitting or sampling. Floating-point values, truth values and integers outside the permitted range are invalid. A fresh root may be drawn uniformly over the full range and supplied explicitly. Stream initialization, transfer to Cornetto and diagnostic storage preserve all 64 bits. The seed range places no restriction on the size of a generator's internal state.

### Specimen burden and proportions

The default interpretation of a specimen spectrum is mutation counts. Its burden is the observed column total, with no separate burden supplied. Counts summing to one describe a valid one-mutation specimen. Proportions require an explicit declaration of units because the sum alone cannot distinguish these cases.

For a proportion column $p$ satisfying the profile mass check, there are two possibilities.

- **Known or assumed burden.** A positive integer burden $n$ gives the count-scale target $x=np/\sum_f p_f$. Its entries can be fractional. The number of bootstrap trials is exactly $n$. Estimates from rounded proportions and an assumed burden depend on that assumption.
- **Unknown burden.** The fit uses $p$ as supplied, with coefficients in input units. Resampling is unavailable and $R=0$ is required.

When burdens accompany several proportion columns there is one burden per specimen in the same order, with matching identities if labeled. A single value never extends implicitly to several specimens. Basic fitting also accepts arbitrary positive-total real spectra without a sampling model.

## 3. Fitting and scoring one subset

For one nonnegative column $x$ with total $t=\sum_f x_f>0$, let $S$ be a nonempty subset of the offered panel. The corresponding matrix $C_S$ retains panel order. Every trial, including one subsequently rejected, starts with a projection and ends with a likelihood score.

### Estimate coefficients by Euclidean projection

$$
h_S \in \underset{h\geq 0}{\mathrm{argmin}}
       \lVert x-C_S h\rVert_2^2,
\qquad z_S=C_S h_S,\qquad s_S=\sum_f z_{S,f}.
$$

A converged NNLS solution gives the nonnegative coefficients $h_S$. These may be fractional. Their sum is unconstrained, even for a probability target. With exactly normalized profiles, $s_S=\sum_j h_{S,j}$, which can differ from $t$. A zero or nonfinite fitted total leaves no distribution to score and invalidates the trial.

**Numerical validity.** Every NNLS solve must succeed and return finite, nonnegative coefficients and fitted intensities with the expected dimensions. Implementations may establish these properties through documented solver guarantees, calculations already performed for the fit or explicit checks. A property already established for the current solve needs no separate check.

**Support.** Before using a coefficient, enforce an exact zero on any variable identified as fixed at its lower bound. The support is the set of strictly positive coefficients after that step. There is no minimum count, fraction or universal numerical cutoff. Even a tiny residue mistaken for a positive coefficient can change the first deletion and thus the entire search.

When rounding leaves a sign in doubt and the answer depends on it, check the disputed variables, for example by refining the fit on the candidate support and checking [optimality](#mathematical-checks) against the offered columns of that solve. A sign that remains numerically unresolved prevents a definitive decision based on it. Identify the affected target and operation. A trial scored only on the reconstructed spectrum needs a valid projection, without a separate proof of the support.

**Refinement and termination.** Refinement must terminate with a nonnegative solution satisfying the optimality conditions on all columns of $C_S$ for that solve, or report failure. A restricted optimum can still admit improvement by a column fixed at zero. If refinement cycles without progress, recover with a different step or solution method, or report the [failed solve](#failure-semantics). Revisiting the same set of columns can be legitimate if the fit has progressed. Do not accept an unresolved iterate or introduce an exposure cutoff to break a cycle. These steps occur inside one projection. They do not change the trial subset $S$ in [Section 4](#4-bidirectional-selection). See the [required checks](#nnls-refinement-checks) and [optional boundary guidance](#feasible-steps-in-nnls-refinement).

**Nonunique coefficients.** The projected spectrum is unique in exact arithmetic. Its decomposition can be nonunique. Use a deterministic choice for fixed basis order and numerical environment, preferably one with linearly independent positive columns when the support matters. Document the choice and identify known alternatives that change a reported decision. Two such independent sets can both be optimal. Where the choice differs, agreement of the projections alone cannot guarantee agreement of the search, panel, assignment frequency or calibration winner. No secondary optimization is required.

### Score the projected spectrum

The fitted intensities are normalized, a floor is applied to small probabilities, and a second normalization restores unit mass.

$$
q_f=\max\left(10^{-16},\frac{z_{S,f}}{s_S}\right),
\qquad p_f=\frac{q_f}{\sum_g q_g},
\qquad
\ell(S;x)=\frac{1}{t}\sum_f x_f\log p_f.
$$

The logarithm is natural. A measured channel with $x_f=0$ contributes zero. The floor applies only inside this score. It can affect which subset wins. For a fixed subset, the NNLS coefficients and fitted intensities are independent of the floor.

For integer inputs this is the multinomial log likelihood per mutation, up to a constant common to the trials. For $r=x/t$ it equals $\sum_f r_f\log r_f-D_{\mathrm{KL}}(r\Vert p)$ with $0\log 0=0$. This expression also defines the comparison for fractional targets.

**Why two criteria matter.** Each candidate gets the coefficients minimizing squared residuals. Its normalized reconstruction is then judged by the log score. Adding a column cannot increase the optimal squared error, yet it can lower the log score. Gains and losses therefore retain their signs. Direct maximum-likelihood estimation of mixture weights would define a different procedure.

### What rescaling preserves

For $a>0$, if $h_S$ solves the problem for $x$, then $ah_S$ solves it for $ax$. The scored probabilities agree and $\ell(S;ax)=\ell(S;x)$. With corresponding solutions and away from numerical ties, the same cutoff selects the same subset at either scale. This explains why one solver can serve a normalized profile and a tumor with thousands of mutations.

The scale still matters for reporting counts, for the absolute thresholds in matching cleanup, and for the number of trials in a specimen bootstrap. Dividing the final coefficients by their sum gives fitted fractions. Constraining their sum to one during the solve can change those fractions.

## 4. Bidirectional selection

Each target, including each bootstrap spectrum, undergoes its own search. A candidate set $S$ identifies **eligible columns for a trial**. Some can have zero coefficients in its NNLS solution.

**Starting set.** An NNLS fit to the full offered panel $\mathcal P$ determines the initial $S$. It contains exactly the indices with strictly positive coefficients. An empty starting set is a failure. Only this initialization derives the whole search set from coefficient signs. Later trial fits can produce zeros without automatically deleting those indices.

**One iteration** consists of one backward decision followed by one forward decision.

1. **Backward.** When $S$ contains at least two members, every single deletion is eligible. The loss for removing $j\in S$ is

   $$
   L_j=\ell(S;x)-\ell(S\setminus\lbrace j\rbrace;x).
   $$

   The member with the smallest loss leaves the set only if that loss is **strictly less** than $\varepsilon$. Otherwise $S$ stays unchanged. The final member cannot be deleted.

2. **Forward.** Starting from the set left by the backward decision, every offered index outside it is eligible, including initially zero indices and any index just removed. The gain for adding $j$ is

   $$
   G_j=\ell(S\cup\lbrace j\rbrace;x)-\ell(S;x).
   $$

   The member with the largest gain joins the set only if that gain is **strictly greater** than $\varepsilon$. With no qualifying addition the set stays unchanged.

3. **Termination.** An iteration with neither deletion nor addition completes the search. Any change requires another iteration, even a deletion alone. An immediate reversal of a deletion by the forward decision signals numerical failure. The limit is 1,000 iterations, with success allowed on the last iteration if it makes no change.

Every score uses an NNLS solution for exactly the trial subset. Deleting a coefficient from an old solution without re-estimating the others gives an invalid trial. In either direction, an exact tie is resolved by first occurrence in the original **offered panel order**. Reintroduced members return to that order. A loss or gain exactly equal to the cutoff preserves the current set. All comparisons, including positivity, use full precision.

**A useful invariant.** With a deterministic score and one cutoff, each accepted move strictly increases

$$
\Phi(S)=\ell(S;x)-\varepsilon\lvert S\rvert.
$$

A deletion improves this quantity by $\varepsilon-L_j$ and an addition by $G_j-\varepsilon$. This explains why an immediate reversal indicates a problem. The search visits only finitely many subsets and ordinary termination gives a local optimum under single additions and deletions. It need not find the best possible subset. Connected expansion and cleanup occur after this search and have no such improvement guarantee.

**Final estimate.** Ordinary NNLS on the final set, after any permitted expansion in Section 6, gives the coefficients. All other basis columns receive zero. Reusing a previously computed solution for that exact ordered set is equivalent. Basic fitting ends here, without cleanup or bootstrap.

## 5. Matching

Each $W_{\cdot k}$ is fitted separately against **all** supplied catalog columns in their original order at cutoff $\varepsilon_m$. The supplied catalog may itself be a subset of a larger collection. Signature names and connected groups have no influence on the sparse fit of a de novo profile.

Let $w$ denote one target and $b$ its full vector of coefficients after the final NNLS solve. These coefficients retain their fitted scale. The optional operation below is the only further adjustment to the decomposition.

### One pass of background cleanup

A learned profile can carry a small diffuse background from imperfect separation of processes. A catalog profile can explain that background without explaining a prominent feature of the learned signature. This heuristic limits how often such matches introduce candidates for the next stage.

For each $j$ with $0<b_j<1$, its **weighted contribution** is $u^{(j)}=b_jC_{\cdot j}$. Two statistics measure the mass in prominent channels and the height of the largest contribution relative to the target peak.

$$
m_j=\sum_{f:u^{(j)}_f>0.01} u^{(j)}_f,
\qquad
r_j=\frac{\max_f u^{(j)}_f}{\max_f w_f}.
$$

A signature qualifies for removal exactly when **both** $m_j<0.15$ **and** $r_j<0.25$. A contribution equal to 0.01 does not enter the sum. Equality at either removal cutoff protects the signature. Zero coefficients stay zero and coefficients at least one bypass this test. All decisions use the same original $b$ without dividing by its sum. The denominator of $r_j$ is the peak of the **target**, which may occur in a different channel from the contribution peak.

When no term qualifies, $b$ remains unchanged. Otherwise remove all qualifying terms together. If any positive terms survive, solve ordinary NNLS **once** against $w$ using **only those surviving positive columns**, in catalog order. Removed columns and columns already at zero stay at zero. A survivor can itself receive zero in this solve. Cleanup ends without retesting the mass or peak criteria.

If all positive terms disappear, the component remains in the result as unmatched. Its weights and reconstruction are zero and its cosine is undefined. It still counts toward the observed rank and participates in calibration alignment. If every component is unmatched, matching fails with no usable panel. A failed NNLS solve is a calculation failure even if other components have usable matches.

Disabling cleanup retains the sparse solution as fitted. The criterion has probability units and belongs to matching only. Applying the same cutoffs to specimen fractions would introduce a second selection rule that can discard a genuine minority contribution even at high mutation burden.

### Decomposition and panel

The resulting columns form $B$. Determine the direct matches of component $k$ from the indices with $B_{jk}>0$ **after** any re-estimation. Comparing the original positives, explicit removals and final positives identifies [terms lost during the last solve](#a-weak-match-disappears-while-a-specimen-exposure-remains). Such terms add no candidates or partners for that component. The reconstruction $CB_{\cdot k}$ and its cosine with $W_{\cdot k}$ describe the final decomposition. Rows of $B$ that are entirely zero can be omitted from storage if the full catalog axis remains recoverable.

The initial panel is the union of positive matches across the requested components in catalog order. The union may cover all components or a specified subset. There is no automatic cosine cutoff for declaring a novel signature. A combination of reference profiles may approximate a new process without identifying its cause.

### Connected signatures

The optional SBS relationships form three disjoint groups. Membership uses exact, case-sensitive identifiers. Positional column numbers convey no biological identity.

| Group | Members |
|---|---|
| 1 | SBS2, SBS13 |
| 2 | SBS17a, SBS17b |
| 3 | SBS10a, SBS10b, SBS10c, SBS10d, SBS28 |

For **matching**, a positive match makes all other members of its group in the supplied catalog eligible. Partners absent from the direct matches follow those matches, once each in ascending lexicographic order of their identifiers. This expansion leaves matching weights and reconstructions unchanged.

For example, take the catalog in the order SBS13, SBS5, SBS2. If the positive matches are SBS2 and SBS5, the expanded panel is SBS5, SBS2, SBS13. The first two follow catalog order. The partner comes last.

**Panel construction from a subset.** The component-level decomposition allows a new panel to be built from specified components and an optional base panel. Unknown components and unavailable base entries invalidate the request. Take the union of the base and the direct matches of those components in catalog order. Unmatched components add nothing. With connections enabled, **every direct match of the specified components** triggers expansion, even if already in the base. Base-only members trigger none. Append available partners still absent from the union once each in lexicographic order. An empty union offers no candidates for fitting. Exact replay of a training fit uses its original ordered candidate list.

For example, keep the catalog above and take SBS2 as the base. If the specified component directly matches only SBS2, the result is SBS2, SBS13. If it directly matches only SBS5, the result is SBS5, SBS2. In the second case SBS2 comes solely from the base, so SBS13 remains unavailable.

For **refitting**, group membership affects a different step, described below. Only named members present in the available panel can participate. A shared numeric prefix implies no further relationship.

## 6. Refitting

Each specimen is analyzed with the ordered panel $\mathcal P$ and refit cutoff $\varepsilon_r$. Offering the entire catalog allows all signatures to compete. Refitting a single specimen requires neither a minimum cohort size nor a previous matching result.

### Coverage and final selection

For each channel $f$, let $d_f=\max_{j\in\mathcal P} C_{fj}$ be the largest probability anywhere in the offered panel. Before selection, the observed specimen undergoes a coverage check, including when $R=0$.

| Condition | Consequence |
|---|---|
| $x_f>0$ and $d_f=0$ | The panel cannot explain an occupied channel. The refit is unavailable and the diagnostic identifies the specimen and channel. |
| $x_f>0$ and $0<d_f<10^{-16}$ | A warning identifies weak support below the likelihood floor. The original entries remain unchanged. |
| $x_f=0$ | The channel remains in the matrix with no coverage requirement. |

The coverage check concerns the entire **offered panel**. A trial subset or the final selected set can still predict zero in a channel. The score uses its floor in that situation. Basic fitting allows partial support, as needed to compare candidate panels during calibration. Absence of all overlap always makes a positive NNLS reconstruction impossible.

With connections enabled, compare the offered panel against the [full groups in Section 5](#connected-signatures) before selection. A group with some but not all members present triggers a warning even if none ultimately wins. For example, a panel offering SBS10a, SBS10b and SBS28 from group 3 lacks SBS10c and SBS10d even if the catalog itself omits them. List the present and missing members once per group and distinct ordered panel in an analysis. Repeated specimens, calibration trials using the same panel and bootstrap draws do not duplicate the warning. A completely absent group produces no warning.

After the search in Section 4, connected expansion, when enabled, takes place **before** the final NNLS solve. Each group represented in the selected set regains all partners **available in the offered panel**, including those removed during selection. The expanded set retains panel order. A single NNLS solve completes the fit without further sparse selection. A restored signature can receive zero exposure.

The same expansion is available in basic fitting to reproduce a training fit. Matching always uses the unexpanded search followed by the panel rule in Section 5.

**Why the ordered panel matters.** Two panels can give the same final positive signatures on a training set while taking different paths through the search. Repeating a previous estimate requires the original ordered list of candidates, including any that ultimately received zero. Whether to restrict a panel for a new specimen is a separate study decision.

### Exposures, fractions and fit quality

For one final coefficient vector $h$, the total $a=\sum_j h_j$ must be finite and strictly positive. On the full reference axis, signatures outside the offered panel have zero coefficients. Retaining the panel distinguishes these signatures from those offered and fitted at zero.

$$
z=Ch,\qquad e=x-z,\qquad
f_j=\frac{h_j}{a},\qquad I_j=\mathbf{1}\lbrace h_j>0\rbrace.
$$

The raw estimates $h_j$ are in the target units. The fitted fractions $f_j$ sum to one and use the fitted coefficient total $a$, which can differ from the observed total $t$. A positive assignment uses strict positivity without an extra minimum count or fraction. The residual $e$ is positive where the reconstruction falls short.

For matching and refitting, the cosine between a nonzero fitted vector and the target is

$$
\cos(x,z)=\frac{x^\top z}{\lVert x\rVert_2\lVert z\rVert_2}.
$$

Tiny overshoots due to rounding are clipped to the nearest boundary of $[0,1]$. A high cosine measures similarity of spectral shape. It can coexist with an inaccurate burden or with multiple nearly interchangeable explanations.

### Assignment within a channel

For each channel $v$ and reference $j$, the fitted contribution is $C_{vj}h_j$. The conditional distribution across signatures is reported for every channel, including those with no observed mutations.

$$
P_{vj}=
\begin{cases}
C_{vj}h_j/z_v & \text{if } z_v>0,\\
f_j & \text{if } z_v=0.
\end{cases}
$$

The denominator is the reconstructed intensity without the likelihood floor. At zero intensity the data supply no channel-specific preference under this fit. Reporting the fitted fractions in these channels is a convention. The zero remains visible in $z_v$. Where $z_v>0$, $z_vP_{vj}$ recovers the fitted contribution. Replacing $z_v$ by the observed $x_v$ in this identity need not reproduce the NNLS estimates.

These probabilities describe the fitted mixture conditional on channel. They do not express the probability that the signature is biologically present in the specimen.

## 7. Bootstrap uncertainty

### Draw the observed spectrum again

For a specimen with observed counts $x$ and integer total $n$, the bootstrap consists of $R$ independent count vectors conditional on its empirical channel distribution,

$$
x^{(b)}\sim\mathrm{Multinomial}\left(n,\frac{x}{n}\right),
\qquad b=1,\ldots,R.
$$

For supplied proportions, the trial count is the declared burden and the probabilities are the normalized inputs from Section 2. Every draw has exactly $n$ mutations. All channels absent from the empirical distribution remain empty. With one occupied channel all draws equal the original count vector.

The sampling distribution comes from the **observations**. Sampling from the fitted $z$ would answer a different question about a hypothesized generating model. Resampling whole channel labels uniformly would disregard the relative frequencies of their mutations.

### Repeat selection, then summarize

The observed specimen and the resamples have separate results. Each draw starts with the complete ordered panel offered to the observation. The full fit repeats with the same cutoff, including all sparse decisions and any enabled connected expansion. An exposure can therefore change between zero and positive in either direction.

Each draw has its own fitted total, reconstruction and assignment probabilities. Identical spectra can share a deterministic calculation, including the observed fit when the inputs coincide. Draw order and multiplicity remain unchanged. For $R>0$, the assignment frequency of signature $j$ is the fraction of positive fits among the requested draws,

$$
\widehat\pi_j=\frac{1}{R}\sum_{b=1}^{R}\mathbf{1}\lbrace h_j^{(b)}>0\rbrace.
$$

The observed fit contributes no extra draw. A failed draw leaves the requested bootstrap incomplete.

Equal-tailed percentile intervals summarize the resampled spectra, exposures, fitted fractions, reconstructions, residuals and channel assignment probabilities. Each entry has its own interval, including zeros in its distribution. Bounds on fractions or probabilities need not sum to one. Each draw also has a cosine as a fit diagnostic.

When $R=0$, the result contains only the observed fit. The absence of an assignment frequency has a different meaning from a measured frequency of zero.

### Percentile definition

For a scalar result, let $u_0\leq\cdots\leq u_{R-1}$ be the sorted bootstrap values. The zero-based fractional ranks are

$$
r_{\mathrm{lo}}=(R-1)\frac{1-c}{2},
\qquad r_{\mathrm{hi}}=R-1-r_{\mathrm{lo}}.
$$

Resolve the confidence level once. Whether supplied as text or as a number, its effective value is binary64 and must satisfy $0<c<1$ after conversion. Use the shortest decimal representation that round-trips to that value for both storage and the **exact rational** rank calculation. Thus 0.95 represents $19/20$ in these formulas. Two spellings that round to the same binary64 level give the same ranks. Compute the ranks once for each draw count and level, before converting any interpolation weight to binary64.

For $R=41$ and $c=0.95$ the ranks are exactly 1 and 39. A useful reload check uses two zeros followed by 39 ones. The lower endpoint is exactly zero for both 0.95 and 0.94999999999999999, including after a round trip through storage.

Let $i=\lfloor r_{\mathrm{lo}}\rfloor$, $w=r_{\mathrm{lo}}-i$ and $j=R-1-i$. At $w=0$ the interval is $(u_i,u_j)$. Otherwise the outer values $a=(u_i,u_j)$ and inner values $b=(u_{i+1},u_{j-1})$ give the pair of bounds by componentwise interpolation,

$$
\begin{cases}
a+w(b-a) & w\leq 1/2,\\
b+(1-w)(a-b) & w>1/2.
\end{cases}
$$

At a half-step the calculation starts from the lower neighbor for the lower bound and the higher neighbor for the upper bound. Conversion of the chosen weight to binary64 follows the exact branch decision. With one draw both endpoints equal that draw. At the defaults the ranks are 2.475 and 96.525.

### Reproducibility and interpretation

Each specimen starts a private stream from the same supplied seed, whether analyzed separately or in a batch. Draws proceed in index order over occupied channels in input order. Scheduling, duplicate detection and processing another specimen leave a seeded result unchanged within the same numerical environment. Unrelated random streams remain unaffected.

The [reference reproducibility appendix](#reference-reproducibility) describes exact seeded replay. Other generators may reproduce the same sampling law with different draws. Comparing the fitting and summary calculations on identical draw matrices isolates them from differences in random number generation.

Reusing a seed across specimens makes identical inputs reproduce the same sequence. These draws support **specimen-specific** summaries. They should not be treated as independent draws across tumors for a cohort-level calculation. Separate analyses with distinct derived seeds can provide independent streams.

The intervals describe sensitivity to resampling mutations at a fixed burden, catalog, panel and threshold. They omit uncertainty in cohort membership, de novo discovery, candidate selection during matching, threshold calibration, reference profiles and variant calling. Sparse selection within the panel is repeated and contributes to the variability. At the defaults a frequency of 0.9 means 90 positive fits in 100 draws. This does not establish a posterior probability of presence or guarantee interval coverage after selection.

For a fixed specimen and analysis, if the probability of a positive fit on an independent resample is $p$, the Monte Carlo standard error of its estimated frequency is $\sqrt{p(1-p)/R}$. At 100 draws this is at most 0.05. This describes repeated sampling of the frequency. It gives no tolerance for discrepancies on identical draws, interval endpoints or the stability of a selected panel.

## 8. Simulation-based calibration

### What calibration estimates

A close fit to one observed profile can arise from several different combinations of catalog signatures. Calibration asks a second question. If a candidate combination generated the mutations in this cohort, how well would a repeat of discovery recover the observed profiles?

A **pass** is one discovery on an ordered set of training specimens. Calibration concerns one observed pass at a time. Its inputs are the original training counts $X$, the corresponding consensus profiles $W$ and the catalog $C$. Libretto estimates new catalog exposures from $X$. Discovery exposures are useful for verifying an observed result but do not enter this fit.

For the selected pass, $N$ counts the specimens remaining in training and $K$ the observed de novo components, with $1\leq K\leq N$. The three matrices meet the conditions in Section 2, with integer counts, positive integer burdens and corresponding channels. Rank, matrix shape and nonzero exposure patterns alone cannot identify the training population.

For each evaluated pair of cutoffs, the observed profiles serve twice. They determine which catalog signatures can compete, then provide the target for assessing recovery.

```text
Observed profiles W  ─── match against C at εm ───► ordered candidates Q
                                                           │
Observed counts X ───────────── fit on Q at εr ◄───────────┘
                                      │
                              fitted counts CH
                                      │
                            multinomial simulation
                                      │
                             synthetic counts X*
                                      │
                         Cornetto discovery at K
                                      │
Observed profiles W ───── compare to aligned profiles W*
                                      │
                         recovery errors and distance
```

### Verify the observed discovery

Verification uses the matrix identities and diagnostic conventions of the Cornetto implementation that produced the observations. A compatible reader may interpret that evidence in memory or after storage. Unrelated implementations need not share a file format or fingerprint algorithm.

| Available discovery evidence | Consequence for calibration |
|---|---|
| A complete result for one pass | The result identifies the profiles, population and settings. Its embedded diagnostics suffice. |
| A complete cohort result with two passes | Explicitly choose initial or cleaned discovery. Use the profiles, rank, components, population and settings of that pass. The cohort record connects both passes. |
| Consensus profiles with separate Cornetto diagnostics | The diagnostics establish the pass when only one exists. With two passes, an explicit choice of initial or cleaned discovery is necessary. No separate exposure matrix is required. |
| Consensus profiles alone | The entire supplied $X$ is assumed to be the population behind $W$. One warning per calibration states that membership and settings are unverified and current discovery defaults will be used. This assumption remains visible in the result. |

The warning concerns calibration alone. It does not recur for each simulated cohort. An analysis with a fixed cutoff needs no discovery diagnostics.

**Validation precedes matching and simulation.** Supplied evidence must describe a completed run with an unambiguous pass, interpretable diagnostics and reproducible [active settings](#inherit-the-discovery-experiment). Conflicting or simultaneous sources, a pass without its promised diagnostics, an unsupported or unreadable record, an ambiguous pass, or a pass designation without evidence invalidate calibration. An explicitly selected pass must exist. A compatible change of producer version or build is acceptable. When the versions differ, identify both and warn of possible numerical differences. Only the deliberate absence of evidence permits the unverified analysis.

Four relationships establish which experiment the simulation should reproduce.

1. **Population history.** The initial pass spans the original ordered training population. A cleaned pass contains exactly the survivors of accepted removals in original order, with at least two specimens. Rejected proposals change no identities. Removed specimens refer to the initial components that flagged them. The selected rank and associated dimension agree with that pass's tested ranks and settings.
2. **Training counts.** For the initial or only pass, check the entire supplied matrix against that pass's count identity. For a cleaned pass supplied with the full cohort, first verify the full matrix against the initial identity. Then select survivors by recorded original position and verify the resulting matrix against the cleaned identity. A cleaned record without the initial identity cannot verify a full matrix. With sufficient population history it can verify **only the selected pass** from a subset bearing explicit original identities, exact counts and original order. An unnamed slice cannot establish the positions, even if all removals occurred at the end. Do not search for a permutation that happens to agree.
3. **Profiles and exposures.** Check the channel and component axes, shape, rank and exact logical values of $W$ against that pass. A complete result also supplies the original positions, seed and de novo exposures. Check these against the record, including the component and specimen axes of exposures. The same checks apply to any supplied discovery exposures. A rounded display table that changes even one binary64 value fails [identity verification](#matrix-identity) even if the columns still pass the mass check. Missing explicit labels cannot be inferred from order.
4. **Catalog.** The catalog has the same channel system and order. Its [identity](#matrix-identity) is recorded independently because the observed discovery does not depend on the catalog.

The result distinguishes a verified pass from an assumed one and identifies exactly which matrices were checked. The verification establishes agreement with the recorded experiment. Identical unnamed spectra carry no evidence of biological identity beyond their original positions.

**Example.** Removing the second of four specimens leaves original positions $(0,2,3)$. Original positions suffice for a complete unnamed matrix when Cornetto recorded that axis as positional. A new unnamed three-column slice cannot establish which specimen was removed. Its newly assigned positions $(0,1,2)$ would be wrong even if the last two spectra were identical. Supplying the full verified cohort or an identified subset resolves this ambiguity. For specimens named Z, B, A and Y, the valid subset is Z, A and Y in that order. An integer specimen name identifies a specimen independently of its column position. Both valid inputs yield the same selected counts, simulations and cutoffs for the same seed and numerical environment.

### Inherit the discovery experiment

Calibration is conditional on the procedure that produced $W$. A change in burden scaling, for example, changes the relative influence of the count likelihood and the prior during rediscovery. A comparison made after such a change could attribute an effect of discovery settings to the choice of catalog cutoffs.

With verified observations, the recorded settings of the chosen pass take precedence over present-day defaults. When only profiles are supplied, the conforming Cornetto implementation provides its current defaults once for the experiment. This keeps a single source of defaults. Explicitly disabled transformations, zero thresholds and automatically chosen dimensions retain their meanings. An active choice that cannot be reproduced makes the calibration unavailable before simulation begins. A choice used only to select among ranks, such as a custom gap dissimilarity, remains part of the historical record. Its identity, version and parameters must be intelligible. Its computation need not be available because fixed-rank rediscovery never invokes it.

| Part of discovery | Treatment during calibration |
|---|---|
| Replicate preparation | The number of replicates, resampling decision, normalization and burden scaling carry over from the observation. |
| Fitting | The initialization, embedding dimension, iteration limits, checking interval and tolerance carry over. An automatic dimension equals $K$. A fixed dimension stays fixed, even if different from $K$. |
| Filtering and consensus | The filter, multiplier, significance and tail settings, grouping method and all three stability thresholds carry over. Instability of the only rank does not exclude its consensus. |
| Rank and population | Discovery runs at $K$ alone, even above the ordinary search ceiling. There are no adjacent-rank tests, gap references, cohort eligibility decisions or outlier screening. The original search settings remain part of the observed history. |
| Randomness | An explicit calibration seed takes precedence, including zero. Otherwise calibration inherits the effective discovery seed, falling back to 1 only when no record was supplied. A supplied record's seed must be valid even when overridden. Each simulated cohort receives its own [derived seed](#reproduce-the-simulation-streams). |
| Execution | The current worker allocation applies, with one worker by default. The observed allocation is retained for provenance. |

### Search the two cutoffs in sequence

Both searches use the same strictly increasing grid. Its default 15 values are given below. An alternative grid is a nonempty sequence of distinct finite nonnegative values in ascending order. Let $g_1$ denote the first value.

```text
0.0001  0.0002  0.0005  0.001  0.002  0.005  0.01  0.02
0.05    0.1     0.2     0.5    1      2      5
```

**First search, matching.** The refit cutoff stays at $\varepsilon_r=g_1$. At each matching cutoff $\varepsilon_m$ in increasing order, Section 5 gives the decomposition of $W$ against $C$ and the ordered candidate panel $\mathcal Q$, including any requested cleanup and connected partners.

Different cutoffs can produce the same set of candidates. Only the first occurrence of each distinct set after expansion enters the simulation. Equality here ignores order. The first occurrence determines the cutoff, decomposition and actual order used for fitting, even if the later weights, component assignments or panel order differ. A duplicate consumes no random draws.

A component left unmatched by cleanup stays in the observed rank and the alignment. If **every** component is unmatched at a cutoff, the union of direct matches is empty and the entire calibration fails at that cutoff. Skipping it or retrying a shorter grid would change the experiment. A failed fit is an error even when another component has usable matches.

Each distinct panel generates one simulated cohort. The [selection rule](#choose-a-winner-within-one-search) chooses the matching cutoff, decomposition and ordered candidates. The matching weights establish eligibility but impose no constraints on training coefficients. A matching-only analysis ends here. Its provisional $g_1$ serves only to compare panels, so it supplies no calibrated refit cutoff, final positive trainer counts or training-active panel.

**Second search, refitting.** The winning matching result stays fixed. All its candidates in their original winning order compete at every refit cutoff $\varepsilon_r$. A new stream supplies a fresh simulation for each cutoff, including $g_1$, even when exposures or positive sets coincide. The same selection rule identifies the winner. Restriction to signatures active in training occurs only afterwards.

With $d$ distinct matching panels and $g$ grid values, matching alone requires $d$ rediscoveries. Full calibration requires $d+g$, at most 30 on the default grid. The sequential design can miss an interaction that a joint search over $g^2$ pairs would detect.

### Fit and simulate one candidate

For each observed training spectrum, basic fitting on $C_{\mathcal Q}$ uses $\varepsilon_r$ and the final connected expansion of Section 6 when enabled. Background cleanup applies only during matching. Training fits involve neither the strict coverage test for an observed specimen refit nor specimen bootstrapping. Partial support is permissible. A failed projection or an empty panel invalidates calibration.

Let $H$ denote the resulting **catalog** exposures, with zeros outside $\mathcal Q$. The positive trainer count $m_j$, training-active panel $T$ and reconstructed counts $\widehat X$ are

$$
m_j=\sum_{n=1}^{N}\mathbf{1}\lbrace H_{jn}>0\rbrace,\qquad
T=\lbrace j\in\mathcal Q:m_j>0\rbrace,\qquad
\widehat X=C_T H_{T,:}.
$$

The order of $\mathcal Q$ carries through to the selected columns of $C$ and rows of $H$. A connected partner contributes to complexity only with a positive estimate. The candidate's complexity is $\lvert T\rvert$, the number of distinct signatures used anywhere in training.

Specimen $n$ has fitted burden $s_n=\sum_f\widehat X_{fn}$. Each fitted count must be finite and nonnegative, and each $s_n$ finite and strictly greater than 0.5. The trial count is the nearest integer with ties to even. An unrepresentable trial count invalidates the simulation. The simulated columns are conditionally independent given the fit,

$$
X^*_{\cdot n}\sim\mathrm{Multinomial}
\left(\mathrm{round}(s_n),\frac{\widehat X_{\cdot n}}{s_n}\right).
$$

The reconstructed intensities determine both the probabilities and the trial count. The observed burden and the coefficient sum can each differ from the fitted burden. A channel with zero intensity stays empty because the likelihood floor is confined to scoring.

**Boundary check.** Offer the single probability column $c=(1,9,3,1,2,0,\ldots,0)^\top/16$ on 96 channels for a basic training fit to $x=e_3+499e_{96}$. Partial support is allowed. Since $c^\top x=3/16$ and $c^\top c=3/8$, the exact fitted burden is 0.5. Test the simulation decision directly with this value. It fails the strict lower bound before rounding. A supplied value just above 0.5 rounds to one trial. A numerical projection can round across this boundary, so check the fitted total itself as well as the trial count.

### Reproduce the simulation streams

The two searches use separate random streams derived from the full effective root seed. Within one search, evaluated candidates consume a single stream in grid order. Each candidate draws one spectrum per specimen in training order over all channels, then draws one child seed uniformly from $0$ through $2^{64}-1$ inclusive. That exact integer becomes the root seed for Cornetto's discovery of the simulated cohort. The next candidate continues from that point. Duplicate matching panels consume neither count draws nor a seed. The specimen bootstrap and unrelated random calculations have independent state.

The sequence restarts for each observed pass. The same root therefore gives the same starting streams to initial and cleaned calibration. Different populations and candidate sets can change later draws. The [reference conventions](#reference-reproducibility) allow individual draws to be replayed. Supplied count draws and recovered profiles isolate the deterministic choices from the random generator.

### Rediscover at the observed rank

A single Cornetto discovery on each simulated matrix preserves the selected training identities and uses the [inherited settings](#inherit-the-discovery-experiment) with the candidate's derived seed. The fixed rank $K$ counts **all observed de novo components**, including any that failed to match. It can differ from both the candidate panel size and the number of training-active signatures. Replicate fitting, filtering and consensus formation still occur at this rank. Parallelism within this discovery suffices without an additional pool of workers across candidates.

The recovered consensus $W^*$ is a finite, nonnegative $F\times K$ probability matrix in the observed channel order. Each column must pass the same [profile mass check](#validation-and-order) as $W$, without renormalization. An unconverged replicate retained by Cornetto contributes to this consensus. Preserve its warning and any numerical recovery warnings with the search and cutoff. A failed discovery or invalid consensus invalidates calibration.

### Align the discoveries

The order of components in $W^*$ need not match the order in $W$. For candidate $c$, a minimum-cost one-to-one assignment over permutations $\pi$ uses the $K\times K$ matrix of cosine distances,

$$
D_{k\ell}=1-\cos(W_{\cdot k},W^*_{\cdot\ell}),\qquad
\pi_c\in\underset{\pi}{\mathrm{argmin}}\sum_{k=1}^K D_{k,\pi(k)}.
$$

One minimizing permutation determines both the mean recovery distance and the individual absolute errors,

$$
d_c=\frac{1}{K}\sum_{k=1}^{K}D_{k,\pi_c(k)},\qquad
e_{c,fk}=\left|W_{fk}-W^*_{f,\pi_c(k)}\right|.
$$

The cosine roundoff rule in Section 6 applies before computing distances. A tiny negative distance from rounding becomes zero. Invalid costs end the search. Ties in assignment require a deterministic choice for the given input order because equally optimal permutations can yield different error vectors. Keep the observed profiles in row order and the recovered profiles in their returned column order. Use the same permutation for both quantities. Do not use the subsequent test results to choose among optima or turn merely close costs into ties. The [reference convention](#alignment-and-tests) gives a reproducible choice at equality.

Each component has equal weight in $d_c$. The $FK$ absolute errors form one vector including all zeros. They describe differences in probability entries between discoveries, distinct from both count residuals $X-CH$ and matching cosines. The comparisons use unrounded values.

### Choose a winner within one search

1. The first candidate $b$ attaining the smallest mean distance $d_b$ is the reference. It qualifies automatically. Every other candidate $c$ is compared with this same reference.
2. The one-sided Mann–Whitney test below asks whether $e_b$ tends to be **smaller** than $e_c$. A probability $p\leq0.05$ rejects $c$.
3. For a surviving challenger, the pooled original error vectors define a 95th percentile $q$ by linear interpolation at zero-based sorted position $0.95(M-1)$, where $M$ is the pooled length. Entries strictly above $q$ retain their values. All others become zero, so both vectors keep their original lengths. The same one-sided test on these vectors must give $p_{\mathrm{tail}}>0.05$ for the challenger to qualify.
4. Among qualifying candidates, the smallest $\lvert T\rvert$ wins. Ties favor the **largest varied cutoff**. The first search considers only the representatives that were simulated. The total number of positive specimen assignments and the mean distance play no further role.

**One-sided test.** For vectors $a=e_b$ and $b'=e_c$ of lengths $u,v$, the pooled ranks start at one and ties receive their average rank. Let $U$ be the sum of ranks of $a$ minus $u(u+1)/2$. If $\min(u,v)\leq8$ with no ties, the exact null probability is the probability of a statistic **at most** $U$ under uniform assignment of $u$ pooled ranks to the first group. Otherwise the calculation uses a tie-corrected normal approximation with continuity correction. For pooled multiplicities $t_i$ and $M=u+v$,

$$
\sigma^2=\frac{uv}{12}\left(M+1-\frac{\sum_i(t_i^3-t_i)}{M(M-1)}\right),
\qquad
p=\Phi\left(\frac{U-uv/2+1/2}{\sigma}\right).
$$

Here $\Phi$ is the standard normal cumulative distribution function. When all pooled values are identical the probability is 1, including for an all-zero tail. Comparisons use full precision without a multiple-testing adjustment. A nonfinite score or probability invalidates the search.

### The winning panels

Both modes yield a matching cutoff, component decompositions and the complete ordered candidate panel $\mathcal Q$. Full calibration adds one cohort-wide refit cutoff and the number of positive trainers for every member of $\mathcal Q$, including zeros. The training-active panel $T$ is the ordered subsequence with $m_j>0$ in the winning refit of the **observed training counts**. Simulations choose the cutoff. They cannot establish that a signature occurred in an observed specimen.

The difference between these panels matters when repeating a training fit. Dropping a zero row after fitting preserves the other coefficients. Excluding that signature before sparse selection can change the sequence of moves. Reproducing a trainer's estimate therefore requires the complete original panel, cutoff and connection policy.

For example, a complete panel can contain both SBS2 and SBS13 while only SBS2 is training-active. With connections enabled, a refit offered just the active panel reports a partial group. Automatically adding SBS13 back would change eligibility. A partner can re-enter during refitting only if it was offered to that fit.

### Use with one or two observed passes

When discovery ends with its initial pass, one full calibration suffices. If Cornetto produces a cleaned pass, the two populations support different questions.

| Observed pass | Calibration | Use |
|---|---|---|
| Initial, before actual removals | Matching search alone on all original trainers | Identifies catalog contributions to the initial components that flagged individual specimens |
| Cleaned | Both searches on survivors | Supplies the cohort's complete and training-active panels and the refit cutoff |

Each pass uses its own observed profiles and rank. For example, if the cohort was discovered with burden multiplier 3 and seed 17, both calibrations inherit 3 and 17 unless the calibration seed is explicitly changed. Four workers during discovery and two during calibration leave these scientific settings unchanged.

Before combining verified passes, establish a common screened experiment, the exact complement of the accepted removals and the initial components that flagged each removed specimen. The ordered catalog identities and profile values, cleanup policy and connection policy must agree. A repeated label alone cannot establish either common history or the same signature profile.

One possible study design replays final trainers on the complete final panel in its winning order and offers ordinary nontrainers the training-active panel. For each removed specimen, augment the cleaned active panel using **only its own** flagging initial components. Apply the [subset rule](#connected-signatures) even when a direct match already belongs to the base. Use the cleaned refit cutoff throughout. This recipient policy is a study choice. A full catalog is also a valid offered panel.

For example, suppose the cleaned active panel contains SBS1. The two removed specimens were flagged by different initial components, one matching SBS2 and the other SBS5. With connections enabled and SBS13 present in the catalog, the first specimen receives SBS1, SBS2 and SBS13. The second receives SBS1 and SBS5. Pooling all initial matches across both specimens would allow SBS2 to compete in the second specimen without evidence from its flagging component.

### Interpret the result

The procedure measures recovery conditional on the training cohort, selected rank, effective rediscovery settings and catalog. A plausible but incorrect catalog mixture can reproduce the same observed profiles. One simulated cohort per candidate leaves Monte Carlo variation in the winner. Errors within a normalized profile are dependent, and the reference is selected from the same candidates. Passing the two tests establishes neither biological correctness nor statistical equivalence.

For a sensitivity analysis, hold the observed discovery fixed and repeat calibration under prespecified root seeds. Compare frequencies of both winning cutoffs and of individual active signatures. Inspect convergence, distances, how close each evaluated probability was to 0.05, counts of active signatures and cutoff tie-breaking. These decisions cannot be summarized by one margin. Varying the original discovery seed in a separate experiment assesses a different source of variation. Neither repetition is a required calibration step.

| Experiment | Source of counts | What repeats | Question |
|---|---|---|---|
| Calibration | Fitted catalog intensities, rounded fitted burden | One simulated cohort and fixed-rank discovery per evaluated candidate | Which cutoffs reproduce the observed profiles? |
| Discovery replicates | Each input column of that discovery, including a simulated cohort during calibration | Resampling, optimization and consensus within Cornetto | Which profiles recur at this rank? |
| Specimen bootstrap | Observed specimen, fixed observed burden | Sparse selection and refitting on a fixed offered panel | How variable are this specimen's estimates conditional on the chosen model? |

## 9. Results and failures

### Required results

A result preserves the order and units of each estimate. A coefficient that was estimated as zero, a reference that was never offered and an unavailable fit have different meanings. Derived quantities can be recovered from the underlying estimates when the relationship is unambiguous.

| Operation | Information to return |
|---|---|
| Reported basic fits, component matches and observed specimen refits | Channel, target and offered reference order, target units, effective cutoff, selected indices before group expansion, final coefficients, reconstruction, residuals and cosine or unmatched status per target |
| Matching | Component weights after cleanup, direct matches per component, unmatched status, ordered candidate panel, cleanup and connection settings. The reported reconstruction and cosine use the final weights. |
| Refitting | Exposure matrix, fitted fractions, positive-assignment indicators, per-channel assignment probabilities and the references actually offered |
| With resampling | Draw count, confidence level, seed, generator convention, positive frequencies and all intervals in Section 7. Individual draws can be retained for examining the uncertainty calculation. |
| Calibration, either mode | Winning matching cutoff, decomposition, component cosines, complete ordered candidates, grid, seed, search mode, observed rank, training order, worker allocation, Cornetto version and warnings |
| Full calibration | Winning refit cutoff, number of positive trainers for each candidate including zeros, and training-active panel in candidate order. These quantities are undetermined in matching-only calibration. |
| All analyses | [Diagnostics](#diagnostic-outputs) identifying the evidence for the result and the operation, target and context of any warning or failure |

The natural dimensions of individual bootstrap results for **one** specimen are shown below. For $N$ specimens there is an additional ordered specimen axis. For example, exposure draws can be indexed by specimen, draw and catalog signature, giving dimensions $N\times R\times J$. The observed fit is separate from the $R$ draws. Equivalent representations preserve axis identities and multiplicities, even for one specimen.

| Quantity | Shape |
|---|---|
| Counts, reconstructions, residuals | $R\times F$ each |
| Exposures, fractions, indicators | $R\times J$ each |
| Channel assignment probabilities | $R\times F\times J$ |
| Cosines | $R$ |

An analysis can retain summaries alone or make individual draws available for audit. The two approaches give the same summaries. When draws are retained, the complete sequence and multiplicities can be recovered even if repeated spectra were fitted only once.

### Diagnostic outputs

The estimates describe what each signature contributed. The diagnostics explain how the analysis reached its decisions. Information in both tables can be stored once, referred to or derived unambiguously from the result. For example, subtracting explicit removals and final positives from the pre-cleanup positives identifies any terms that became zero during re-estimation.

The record identifies the operation, outcome, implementation and numerical library versions, solver and choice among nonunique solutions, ordering and tie conventions, effective settings including disabled choices, units and [matrix identities](#matrix-identity). A stochastic experiment also records the generator, stream convention, effective seed and origin of that seed. Warnings identify the condition, cause and affected target, channel, group, search, cutoff or draw. Include known alternative optima that change a reported decision. A failure identifies the point and cause of termination.

A saved result becomes complete only when all required outputs have succeeded. A single writer can prepare the result privately and publish it atomically. An interruption followed by a retry must leave a completed result distinguishable from partial or mixed outputs.

| Analysis | Evidence needed to interpret the result |
|---|---|
| Basic fitting | For each target, the cutoff, offered panel, selection before expansion, restored partners, final positive references, observed and fitted totals, residual norm, cosine and termination |
| Matching | For each component, the positive weights before cleanup, removals with their qualifying masses and peak ratios, final positive weights, cosine or unmatched status, direct matches, added partners and ordered candidates |
| Calibration | Source and scope of discovery verification, both observed and executing implementations, chosen pass, original positions and training identities, rank, inherited or assumed settings, effective fixed-rank settings, worker allocation, seed and its origin, grid, searches performed and winning match |
| Refitting | Specimen identities, units and burdens, ordered panel, cutoff, original selection and positive assignments, exposures and fractions, fit quality, coverage and partial-group warnings. When resampling is requested, the requested and completed draw counts, confidence level, assignment frequencies and exposure and fraction intervals are also recorded. |

When profiles arrive without discovery evidence, mark the historical implementation, pass, original positions and discovery settings as unknown. Record the supplied order, assumed population, executing implementation and effective defaults separately. A matching-only search has no refit winner.

**Calibration history.** Within each search trials follow grid order. Every trial identifies both cutoffs and its ordered panel or the first trial representing that panel. The history distinguishes duplicates, the distance reference, accepted challengers and rejections by the full or tail test. The winning trial is identified separately because the reference can itself win. A duplicate consumes no simulation and has no derived seed, scores or probabilities.

For each evaluated trial, the evidence includes the derived seed, fitted-burden range, number of distinct training-active signatures, mean aligned cosine distance, component alignment, available test probabilities, tail cutoff when evaluated, convergence summary and warnings. The reference has no comparison probabilities. Rejection by the full test leaves the tail test unevaluated. An absent statistic is distinguishable from a measured zero.

These summaries and the winning panels remain available after discarding simulated matrices, rediscovered profiles and individual errors. Each positive trainer count stays associated with its candidate, including zero counts. Full channel tables and optional individual draws can remain in the numerical results.

### Matrix identity

Verification binds a matrix's numerical contents to its shape and ordered, typed row and column identities. Libretto follows the conventions of the associated Cornetto implementation when verifying discovery products. The observed profiles and **original training counts** are checked before any numerical transformation. If the de novo exposures accompany the pass, the same convention applies to them. Exposures refitted against a catalog have different axes and cannot substitute for discovery exposures.

The full supplied catalog has its own identity even when a smaller panel is offered. Each numerical result preserves the link to its inputs and the order of its axes. For retained draws this includes the number of draws, their order and a way to verify the saved collection. Direct comparisons or reproducible content fingerprints can establish consistency. A file name or dimensions alone cannot.

An integer identifier and a string spelling the same number remain distinct. A permutation of named columns changes the ordered identity even for identical spectra. Missing explicit labels cannot be restored by assuming the expected order. Formatting differences and either sign of zero are immaterial when the logical values agree, including implicit zeros.

Storage preserves integer counts, burdens, positions and seeds exactly. A reader limited to floating-point numbers can round integers above $2^{53}$. Decimal digits read directly as integers preserve the entire unsigned 64-bit seed range. For binary64 values use lossless storage. In machine-readable text use the shortest representation that round-trips through the intended reader, including the effective [interval level](#percentile-definition). Round only for display. Check threshold decisions again after reloading.

### Failure semantics

A result distinguishes an unavailable assignment from invalid input and a failed calculation. A batch is complete only if every target succeeds. A failure identifies the affected operation and target, including the specimen and occupied channels for unsupported data. Separate specimen analyses allow independent recovery. An unavailable fit cannot be represented by zero exposures, and uncertainty estimates from only the successful draws are invalid.

| Situation | Consequence |
|---|---|
| Invalid values, labels, axes, options or panel | The invalid input is identified before fitting. |
| No overlap with any offered profile | There is no usable fit. A probability floor cannot rescue the initial NNLS projection. |
| An occupied specimen channel is unsupported | The specimen refit is unavailable under the coverage rule. |
| A component loses every match in cleanup | The component is explicitly unmatched. If every component is unmatched there is no usable matching panel. |
| NNLS fails, a required sign remains numerically unresolved, a trial total is invalid or a score is nonfinite | Identify the affected fit and fail the dependent calculation. An invalid trial cannot be treated as a losing candidate. |
| Immediate reversal or no terminating iteration within the limit | Sparse selection has failed. The last iterate does not qualify as a converged fit. |
| A bootstrap fit fails | The failed draw is identified and uncertainty is incomplete. The observed fit remains distinguishable from a completed bootstrap. |
| Cornetto is unavailable | Calibration cannot begin. All fixed-cutoff analyses remain available. |
| Profiles are supplied without diagnostics | Calibration issues one warning, records the unverified assumption and uses Cornetto's current discovery defaults. |
| Supplied discovery evidence is incomplete, incompatible or inconsistent | Calibration stops before the search and identifies the affected pass and inconsistency. |
| A matching cutoff produces an empty panel | The whole search fails even after a successful cutoff. The report identifies the first search, both cutoffs and the reason for losing the last match. |
| Invalid training fit or simulated burden, failed rediscovery, invalid alignment or comparison | Calibration fails with the search, cutoff pair, relevant specimen or failed operation identified. There is no removal or redraw of failed candidates. |
| Successful rediscovery with a convergence warning | The consensus remains eligible and the warning identifies the candidate. |

A very small fitted burden can indicate poor catalog support even for a specimen with many mutations. The observed and fitted totals, panel and cutoff help distinguish this problem from low observed burden. A separate, prespecified sensitivity analysis can examine another grid after checking channel compatibility and catalog support.

## 10. Worked examples

The examples use the defaults unless a different setting is given. Letters denote arbitrary reference labels except where a biological group is explicitly named. Values are rounded for display. All decisions use unrounded comparisons.

[Cleanup](#a-weak-match-disappears-while-a-specimen-exposure-remains) · [Coefficient boundaries](#zero-and-positive-coefficients) · [Bootstrap](#five-resamples-with-repeated-spectra) · [Calibration](#one-matching-panel-and-four-refit-trials) · [Two-pass verification](#a-verified-two-pass-experiment)

### A signature initially at zero enters the fit

Consider basic fitting with a three-channel target, three profiles and $\varepsilon=0.005$.

$$
x=\begin{pmatrix}
21\\
7\\
14
\end{pmatrix},
\qquad
C=\frac{1}{12}
\begin{pmatrix}
3&1&1\\
7&5&6\\
2&6&5
\end{pmatrix}.
$$

The columns are A, B and C in that order. The full NNLS solution is $(15,15,0)^\top$, giving $z=(5,15,10)^\top$. For example, $C^\top(z-x)=(0,0,1)^\top$ satisfies the optimality conditions in Section 11. The initial selected set is AB.

| Iteration | Direction and starting set | Signed trial differences in natural log units per mutation | Decision |
|---|---|---|---|
| 1 | Delete from AB | Loss for A 0.24180548, for B 0.00262473 | Drop B |
| 1 | Add to A | Gain for B 0.00262473, for C 0.00629165 | Add C |
| 2 | Delete from AC | Loss for A 0.27585933, for C 0.00629165 | Keep both |
| 2 | Add to AC | Gain for B −0.00366693 | Stop |

The final coefficients are $(20,0,8)^\top$ and the reconstruction is $(17,47,20)^\top/3$. The observed total is 42, the fitted total is 28 and the fractions are $(5/7,0,2/7)^\top$. In channel one, the two positive contributions are 5 and $2/3$, giving assignment probabilities $(15/17,0,2/17)$.

The squared residual norm rises from 336 to 364. The score improves from approximately $-1.37760836$ to $-1.37394144$. The search can therefore select a subset with a larger squared error. A backward-only implementation would have stopped at A. Dividing the entire target by 42 gives the same decisions with all coefficients divided by 42.

### Equal losses and connected partners

The first two channels of an SBS96 specimen have counts $(1,1)^\top$ and the other 94 counts are zero. Its panel consists of unit vectors $e_1,e_2$ in that order. There is no bootstrap. The full fit is exact. Removing either signature costs about 17.72753 natural log units per mutation because the other channel receives only the score floor.

- At cutoff 20, the first offered signature is deleted. Adding it back gains less than 20. The unexpanded fit gives $(0,1)^\top$. Reversing panel order reverses which identity survives.
- If the profiles are SBS2 and SBS13 and connections are enabled at the same cutoff, the search still selects the second member. The final solve restores both available columns and returns $(1,1)^\top$.
- At a cutoff equal to the **computed** common loss, neither deletion qualifies. At the next larger representable cutoff one does. A forward gain exactly equal to the cutoff also leaves the current set unchanged.

### A weak match disappears while a specimen exposure remains

Only the first three coordinates of this SBS96 example are shown. The remaining 93 entries are zero. The profiles are $c_A=(0.5,0.5,0)^\top$ and $c_B=(0,0,1)^\top$. The target is $w=(0.45,0.45,0.10)^\top$ and $\varepsilon_m=0.01$.

| Stage | Coefficients | Reason |
|---|---|---|
| Sparse selection | $(0.9,0.1)$ | Either deletion loses more than the cutoff. |
| Cleanup test | Mark B | Its qualifying mass is 0.10 and its peak ratio is $0.10/0.45=2/9<0.25$. |
| Re-estimation | $(0.9,0)$ | The remaining column is orthogonal to the removed one. Its coefficient stays at 0.9. |
| Reconstruction | $(0.45,0.45,0)$ in the first three channels | The fitted sum is 0.9. The reconstruction retains this scale. |

With cleanup disabled, both original coefficients survive. A separate specimen refit of $(450,450,100)^\top$ with **both** profiles offered, $\varepsilon_r=0.01$ and no bootstrap returns $(900,100)^\top$. If only A were offered, the observed third channel would fail the coverage check. This distinguishes the effect of restricting the panel upstream from the effect of fitting the specimen itself.

**Overlapping profiles.** At the same cutoff, consider $c_A=e_1$, $c_B=(e_1+e_2)/2$ and $w=0.95e_1+0.05e_2$. The initial weights are again $(0.9,0.1)$. Cleanup removes B. The final weight of A must rise to 0.95 because the two profiles overlap in the first channel.

**Two three-column checks.** Use SBS96 with only the first three entries shown, catalog order A, B, C, cleanup enabled and connections disabled. Both checks finish with A alone.

| Input or decision | An unused column stays out | A survivor becomes zero |
|---|---|---|
| A | $(0.5,0.5,0)$ | $(0.75,0.25,0)$ |
| B | $(0,0,1)$ | $(0.65,0.35,0)$ |
| C | $(0.4,0.2,0.4)$ | $(0.9,0,0.1)$ |
| Target | $(0.45,0.45,0.10)$ | $(0.748,0.240,0.012)$ |
| Matching cutoff | 0.01 | 0.001 |
| Sparse weights | $(0.9,0.1,0)$ | $(0.68,0.20,0.12)$ |
| Explicit removal | B | C |
| Columns re-estimated | A | A and B |
| Final weights | $(0.9,0,0)$ | $(0.9936,0,0)$ |

In the first check, including the unused C in the last solve would give it weight $2/9$. In the second, B's qualifying mass of 0.20 protects it from explicit removal. Once C is removed, the best nonnegative projection onto A and B uses only A. Keeping B as a direct match would admit a signature with zero final weight.

**Empty-component check.** With only $e_1$ in an SBS96 catalog, consider $0.1e_1+0.9e_2$ and $e_1$ as separate components. Cleanup removes the first component's only term. The second has weight one and survives. The two cosines are undefined and one, respectively. Matching the first component alone yields no usable panel.

### Zero and positive coefficients

**Unique support near a boundary.** Use artificial SBS96 profiles $A=(7/8+d,1/8-d)$ and $B=(1/8,7/8)$ with all other entries zero. Give them the names SBS2 and SBS13 solely to exercise the connection rule. Offer both, enable connections and use cutoff 0.001. Both columns participate in the final fit. For counts $(512-y,y)$, the second coefficient is positive exactly when $y/512>1/8-d$.

| Supplied second-channel count $y$ | Positive for B at $d=0$ | Positive for B at $d=2^{-41}$ |
|---:|---|---|
| 63 | No | No |
| 64 | No | Yes |
| 65 | Yes | Yes |

At 64 the second solution has fraction $d/(3/4+d)$, approximately $6.06\times10^{-13}$. The first has an exact zero. These three supplied spectra test the decision independently of any random generator. The [reference resampling check](#specimen-resampling) repeats the comparison on a particular set of draws.

**Nonunique support.** Offer $A=e_1$, $B=e_2$ and $D=(A+B)/2$ in that order, with SBS96 zero padding. Match the target $D$ at 0.001 with cleanup on and connections off. Both $(1/2,1/2,0)$ and $(0,0,1)$ are exact optima on the full basis, each with linearly independent positive columns. Starting from either support, no single move improves the penalized score and cleanup preserves the weights. The resulting panels are (A, B) and (D) respectively. A later specimen with counts $(9,1)$ refitted at 0.001 reconstructs as $(9,1)$ or $(5,5)$ depending on the panel. A test can supply the two starting supports separately. A comparison of complete runs must identify which optimum supplied the actual starting set.

### Five resamples with repeated spectra

A three-channel catalog contains the unit vectors $e_1,e_2,e_3$, of which only the first two are offered. For $x=(1,1,0)^\top$ the experiment uses $\varepsilon_r=0.01$, $R=5$, seed 1 and $c=0.75$. The observed fit has exposures $(1,1,0)^\top$ and fractions $(0.5,0.5,0)^\top$.

The following draws can be supplied directly to test the summaries. They are also the expected sequence under the [reference bootstrap convention](#reference-reproducibility).

| Draw | Counts and exposures | Fitted fractions |
|---:|---|---|
| 1 | 1, 1, 0 | 0.5, 0.5, 0 |
| 2 | 2, 0, 0 | 1, 0, 0 |
| 3 | 0, 2, 0 | 0, 1, 0 |
| 4 | 2, 0, 0 | 1, 0, 0 |
| 5 | 1, 1, 0 | 0.5, 0.5, 0 |

The percentile ranks are 0.5 and 3.5. For the first signature the sorted exposures are $0,1,1,2,2$, so the endpoints are 0.5 and 2.

| Reference | Positive frequency | Exposure interval | Fraction interval |
|---|---:|---|---|
| First | 0.8 | [0.5, 2] | [0.25, 1] |
| Second | 0.6 | [0, 1.5] | [0, 0.75] |
| Third, unoffered | 0 | [0, 0] | [0, 0] |

Every reconstruction is exact. Every residual is zero and every cosine is one. Channel three has zero predicted intensity in every draw. Its assignment vector equals the fitted fractions in the corresponding row. In draw 2 the same rule applies to channel two. The third reference's all-zero interval records its exclusion from this experiment.

### One matching panel and four refit trials

Consider catalog columns $A=e_1$ and $B=e_2$ in that order, padded with 94 zeros for SBS96. The experiment has $W=(A+B)/2$, $X=990A+10B$, seed 1 and grid $(0.0001,0.2,0.5,5)$. Cleanup is enabled and connections are off. For this calculation only, every rediscovery is taken to recover $W^*=W$. This isolates simulation and cutoff selection from variation in a real rank-one fit.

Matching keeps weights $(0.5,0.5)$ at all four cutoffs. Both pass cleanup. Only 0.0001 represents this candidate set in the first search. In training, dropping B costs approximately 0.312412 log units per mutation. At cutoffs 0.5 and 5, B therefore disappears and the fitted burden falls from 1,000 to 990. The underlying catalog and matching weights remain unchanged.

When the observed profiles and counts arrive without discovery evidence, the analysis emits one warning and records its reliance on unverified membership and default discovery settings. Knowing the seed alone cannot verify those settings. The three duplicate panels consume no draws.

Under the [reference streams](#calibration-streams) the five simulations occur in the following order. Each simulated vector has 94 trailing zeros and each rediscovery uses rank one. The child seeds are drawn and recorded even when the test supplies the recovered profiles. The displayed counts and fixed recoveries can also be supplied directly to test the decisions independently of the generator.

| Search | $\varepsilon_m$ | $\varepsilon_r$ | Fitted counts in channels 1, 2 | Simulated counts in channels 1, 2 | Child seed |
|---|---:|---:|---:|---:|---:|
| Matching | 0.0001 | 0.0001 | 990, 10 | 988, 12 | 10931060598503623554 |
| Refitting | 0.0001 | 0.0001 | 990, 10 | 989, 11 | 8682697907780455812 |
| Refitting | 0.0001 | 0.2 | 990, 10 | 991, 9 | 760356732646740581 |
| Refitting | 0.0001 | 0.5 | 990, 0 | 990, 0 | 6893768014316384069 |
| Refitting | 0.0001 | 5 | 990, 0 | 990, 0 | 9101395820401907810 |

All candidates reproduce the supplied profiles exactly, so every comparison passes. The last two refit cutoffs each use only one signature. The larger wins. The selected cutoffs are $\varepsilon_m=0.0001$ and $\varepsilon_r=5$. The complete panel contains A then B, with positive trainer counts $(1,0)$. Only A is training-active, although B retains its matching weight of 0.5. A matching-only analysis yields the first row and its decomposition without a refit decision. A strict specimen refit of this trainer with only A offered would fail the observed-channel coverage check.

### An empty panel late in the search

One SBS96 target has 63 counts in each of channels 1–12, 744 in channel 13, 3,500 in channel 14 and zero elsewhere. Its observed profile is $W=X/5000$. A is uniform on channels 1–12 and B puts all its mass on channel 13. Cleanup is enabled and connections are off. As in the preceding example, $W^*=W$ isolates the search.

The full coefficients are $(0.1512,0.1488)$. Dropping A costs about 4.987 and dropping B about 5.274. At cutoffs 0.0001 and 2, both survive sparse selection. Cleanup protects A by its mass and removes B, whose mass is 0.1488 and peak ratio is $0.1488/0.7$. The grid $(0.0001,2)$ succeeds with A. At cutoff 5 the search first deletes A. Cleanup then removes B. The grid $(0.0001,2,5)$ fails at the last matching cutoff despite the high burden and earlier usable panel. The failure identifies cutoff 5 and the loss of the last match. A prespecified smaller grid tests a different experiment.

### A verified two-pass experiment

Use the two-channel, four-specimen experiment below to test a saved discovery and the two [calibration modes](#use-with-one-or-two-observed-passes) together. The rows and columns retain the same identities throughout. The two-channel system requires cleanup and connections to be off.

**Observed discovery.** Take the columns $x,y,x,x$ with $x=(3,1)^\top$ and $y=(1,3)^\top$. Use original positions 0 through 3. Run Cornetto cohort discovery over ranks 1 and 2 with two replicates per rank, a minimum of two iterations, cap three and checks every iteration. Record the root $2^{63}+1$ and use the other discovery defaults. Mark the following draws as supplied. Regenerating them from the seed would describe a different observed fit.

- In both passes each replicate starts with zero embeddings. For every rank-two gap reference use uniform fractions $(1,3,5,7)/8$ on the first channel and their complements on the second before scaling to the observed ranges.
- Initially the resampled columns are all $(2,2)^\top$. The starting profiles are uniform at rank one and $(49,15)^\top/64$, $(15,49)^\top/64$ at rank two.
- On the cleaned pass all resampled columns equal $x$ and all starting profiles equal $x/4$.

| Pass | Original positions | Rank | Consensus in the displayed order |
|---|---|---:|---|
| Initial | 0, 1, 2, 3 | 2 | $(49,15)^\top/64$, $(15,49)^\top/64$ |
| Cleaned | 0, 2, 3 | 1 | $(3,1)^\top/4$ |

The second initial component flags position 1. Save the result with its evidence and reload it. Use catalog columns $e_1,e_2$ in that order, grid $(0.001)$ and the inherited root. The supplied draws fix **only the observed discovery**. Each simulated cohort undergoes a fresh Cornetto fit at its observed rank with the inherited settings and its own child seed.

**Expected decisions.** Run matching alone on the initial pass and both searches on the cleaned pass. All three trials use the full ordered pair of references. Each training fit reconstructs the supplied counts exactly. The initial result has no refit cutoff. Both cleaned cutoffs are 0.001 and the two positive trainer counts are $(3,3)$. Carry forward convergence warnings from the short fits. A singleton grid checks the handoff and [stream order](#calibration-streams). The other examples exercise competition between cutoffs.

**Verification controls.** For the cleaned pass compare the complete original counts against an explicitly identified survivor subset. With identical draws, the selected counts, simulations, alignments, panels and winners agree. Only the former path verifies the removed column. Changing a removed count must fail that full check. An anonymous slice, a changed profile value, lost typed labels, incorrect exposure axes or a missing pass choice must fail their respective checks before simulation. Combining passes from different screened experiments or with different catalog values also fails. A separate test with nondefault burden scaling, fixed embedding dimension and a custom rank-only metric checks which settings must run again. No routine result needs to retain the simulated matrices used by the test.

### A challenger rejected only by the upper tail

Suppose the reference has the smaller mean cosine distance and the challenger uses fewer active signatures. Their absolute errors have the following distributions.

| Absolute error | Occurrences in the reference | Occurrences in the challenger |
|---|---:|---:|
| 0.0001 | 48 | 48 |
| 0.0002 | 48 | 40 |
| 0.0004 | 0 | 8 |

The full comparison gives $p\approx0.28649$. The pooled 95th percentile equals 0.0002. After masking, the reference contains 96 zeros and the challenger contains 88 zeros and eight values of 0.0004. The tail probability is approximately 0.0020012. The challenger is rejected before its lower complexity can influence the result. Discarding the masked entries would make the reference vector empty and invalidate this comparison.

## 11. Verification and numerical behavior

### Mathematical checks

For each ordinary NNLS solve let $M=C_S$ and $g=M^\top(Mh-x)$. At an optimum,

$$
h\geq0,\qquad g\geq0,\qquad h_jg_j=0\quad\text{for every }j.
$$

These conditions apply **on the columns used for that solve**. A withheld signature can have a negative gradient after sparse selection. Useful scales for evaluating violations are $\lVert M\rVert_2(\lVert Mh\rVert_2+\lVert x\rVert_2)$ for the gradient and that quantity times $\lVert h\rVert_2$ for complementarity. A tolerance for testing optimality introduces no minimum exposure into the selection algorithm. These checks are useful for tests and questionable projections. Routine scoring requires a successful fit, without a separate spectral norm calculation or uniqueness test for every subset.

For simple, well-conditioned examples with unique coefficients, a relative or absolute tolerance of $10^{-12}$ suffices for comparing nonzero coefficients and scores computed from the equations. Rounded tables support checks only to the displayed precision. Check the [support](#zero-and-positive-coefficients) separately. With nonunique solutions compare projections and optimality, then identify any different supports and their consequences. Tests at a cutoff use the actual computed score difference.

### NNLS refinement checks

**Required projection.** For this isolated projection, use all four profiles A, B, C and D in order as the columns of $M=C_S$. Fit the count vector $x$ before likelihood selection, cleanup or expansion.

$$
M=\frac{1}{256}
\begin{pmatrix}
22&21&26&13\\
19&25&1&26\\
16&10&29&3\\
199&200&200&214
\end{pmatrix},
\qquad x=(21,26,12,197)^\top.
$$

The columns are linearly independent. The unique solution and the gradient of $\tfrac12\lVert Mh-x\rVert_2^2$ at that solution are

$$
h=\frac{(56626944,694803200,0,0)^\top}{2973923},
\qquad
M^\top(Mh-x)=\frac{(0,0,3541045,6012109)^\top}{95165536}.
$$

The solve must succeed with positive coefficients for A and B and exact zeros for C and D. Check the nonzero values and optimality to numerical accuracy. The fractions give reference values without requiring rational arithmetic.

**Exercise refinement.** An ordinary solve can find the optimum immediately and bypass refinement. If refinement accepts an initial support, also start it from A alone at its single-column optimum $h=(5164928/20351,0,0,0)^\top$, with all four columns available. It must recover the same solution. This check requires no public option for specifying a starting point.

For example, admitting the omitted column with the most negative gradient and dropping all nonpositive trial coefficients at once can cycle through the sets $A\to AD\to ABD\to B\to BC\to ABC\to A$, even in exact arithmetic. On the trial with A, B and D, both A and D have negative trial values. D reaches zero first. Keeping A and B and solving again gives the optimum. Other solution paths are valid.

**Simultaneous boundary hits.** For implementations using [first-boundary steps](#feasible-steps-in-nnls-refinement), test the step from $h=(2,4,4,0)^\top$ toward $u=(-1,-2,-1,1)^\top$ separately. A and B reach zero together at $\alpha=2/3$. C would reach zero at $4/5$. The boundary vector is $(0,0,2/3,2/3)^\top$, so both C and D remain positive for the next solve.

### Additional conformance tests

| Check | Expected property |
|---|---|
| One column, exact match | It survives any finite nonnegative selection cutoff. Its exposure is the input scale. |
| Matching versus refitting | With the same ordered basis and cutoff and no cleanup, connections or resampling, scaling a probability target by a positive count scales its fitted coefficients and preserves its score and fractions away from ties. |
| Swapping target columns in fixed-cutoff operations | Results follow the target permutation. A specimen run alone and in a batch has the same seeded bootstrap draws. Calibration draws advance in training order. |
| Changing reference order | With unique, well-separated choices, labeled coefficients follow the corresponding permutation. At a search tie the earlier offered position wins the decision. |
| Channel system | Exercise cleanup and connections individually. A compatible declaration accepts custom SBS96 labels. Detectable contradictions, unknown channel meaning and non-SBS96 inputs fail with either feature active. With both features off, aligned general data remain admissible. |
| Proportions | At a declared burden of 512, $(7/8,1/8)$ and counts $(448,64)$ give the same fit and seeded draws. Without a burden only the proportion-scale fit is available. A fractional discovery matrix is invalid as calibration counts even if its columns have integer totals. |
| Cleanup boundaries | Varying one criterion at a time distinguishes strict from inclusive comparisons just below, at and above channel contribution 0.01, mass 0.15, peak ratio 0.25 and weight 1. |
| Partners | A partner added to a matching panel has no new decomposition weight. A restored refit partner competes in the last NNLS solve and can still finish at zero. |
| Partial coverage | A missing occupied channel invalidates a specimen refit. In the unconnected cutoff-20 example both channels are covered initially, yet the final $z_1=0$. That channel receives the fitted fractions. |
| Very weak support | For a single offered profile $(1-\delta,\delta)^\top$, $\delta=10^{-18}$, and counts $(1,1)^\top$, the second channel produces a warning. The reported $z_2=\delta h_1$ uses the actual tiny entry. |
| Conditional assignments | Each row sums to one. Rescaling all fitted coefficients by a common positive factor leaves these probabilities unchanged. |
| Resampling | Draws preserve burden and structural zeros. Informative edge cases include $R=0$, $R=1$, one occupied channel, ties among order statistics and a signature absent from the observed fit but positive in some draws. |
| Failure injection | An invalid NNLS result, a reversed move, an exhausted iteration budget or a failed draw produces the identified failure even in a parallel run. |
| Calibration dependency | With Cornetto unavailable, basic fitting, matching and refitting still work. Only calibration requires discovery. |
| Grid and rank | Empty, repeated, descending, negative or nonfinite grid values and ranks above the number of trainers are invalid. A singleton grid gives two evaluations in full calibration. |
| Matching representatives | Equal sets with different weights or partner order retain the first order, weights and cutoff. Subsequent occurrences consume no draws. |
| Simulation boundaries | Fitted totals of 0.5 or less are invalid. Totals 1.5 and 2.5 both give two trials. The fitted total governs even when the observed total differs. Channels with zero probability stay empty. |
| Alignment | A permutation of distinct profiles gives zero errors and mean distance up to rounding. Missing components and reordered channels invalidate rediscovery. |
| Statistical comparisons | The [tail example](#a-challenger-rejected-only-by-the-upper-tail) isolates rejection by the second test. Constant pooled errors give probability 1. Equal minimum distances favor the first reference. Equality at 0.05 rejects a challenger in either test. |
| Winning panels | Repeating the training fits on all ordered candidates at the chosen cutoff reproduces the positive trainer counts. Zeros survive storage and retrieval. |
| One or two observed passes | Each pass has one matching search. Only the final population has a refit search. Each removed specimen is associated with its own flagging initial components. |
| Fixed-rank rediscovery | Independent Cornetto discovery on the same simulated counts with the same settings and derived seed agrees with rediscovery during calibration. Worker count leaves seeded results unchanged, and unrelated random state is preserved. |
| Verified inputs | A complete discovery result, profiles with diagnostics and full counts, and the same evidence with an identified subset produce the same selected counts, simulations and winners. The scope of verification differs. |
| Specimen identity | Removing position 1 of four original specimens leaves $(0,2,3)$. Checks cover identical spectra with distinct names, mixed string and integer labels, renamed components, reordered channels, a renumbered subset, a changed count and changed discovery exposures. Inconsistencies fail verification. |
| Missing or invalid evidence | Profiles alone generate one warning per calibration. Unreadable or unsupported records, failed runs, missing settings, incompatible passes and contradictions prevent simulation. |
| Inheritance | A nondefault multiplier, resampling decision, replicate count, iteration cap, dimension, filter, consensus and explicitly disabled choices survive rediscovery. A rank above 20 remains fixed when enough trainers are available. |
| Root seeds | Refitting and calibration preserve $0$, $2^{63}+1$ and $2^{64}-1$ exactly. Zero overrides an inherited seed. Negative values, $2^{64}$, booleans and floating-point seed arguments are invalid. An out-of-range discovery seed invalidates the record even with a valid override. |
| Child seeds | Supply $0$, $2^{63}+1$ and $2^{64}-1$ as controlled child draws. Each reaches Cornetto unchanged and agrees exactly with the value reloaded from the trial record. Duplicate matching panels consume no child draws. For [reference replay](#calibration-streams), verify the complete sequence of counts and seeds in both searches. |
| Positive trainer counts | A unique solution preserves its zero pattern. A connected partner with no positive trainers remains only in the complete panel. With connections enabled, a partial group produces one warning per distinct offered panel despite repeated fits. |
| Diagnostic replay | After interruption and retry, only completed results are accepted. Reload preserves typed axes, matrix identities, settings, decisions at thresholds, skipped trials, unavailable statistics and warnings. The [late empty panel](#an-empty-panel-late-in-the-search) still fails without automatic retry. |

For an independent check on the generator, let $p=x/n$ for a count target. Across many draws the sample means and covariance should agree within Monte Carlo error with $np$ and $n(\mathrm{diag}(p)-pp^\top)$. A deterministic example tests replay. Agreement on one seed alone cannot establish the sampling law.

### Feasible steps in NNLS refinement

This guidance is optional. An active-set method can admit a column that improves the fit and solve unconstrained least squares on the enlarged set. Several coefficients of the trial solution $u$ can be negative. Each would reach zero at a potentially different point along the segment from the last feasible solution $h$ to $u$.

One option when any $u_j<0$ is to take the largest feasible step along that segment,

$$
\alpha=\min_{j:\,u_j<0}\frac{h_j}{h_j-u_j},
\qquad h_{\mathrm{next}}=h+\alpha(u-h).
$$

Use the same column order for both vectors, with zero for a newly admitted column in $h$. Set all coefficients reaching zero together at the first boundary to zero and solve again on the remaining columns. A later optimality check can readmit a column. A coefficient still positive at the boundary can remain in the fit even if its trial value was negative. A zero-length step calls for a change in the working set or another way to make progress. Other NNLS methods can satisfy the same [projection checks](#nnls-refinement-checks).

### Efficient implementations

The implementation techniques below are optional. The fitting rules, sampling laws, draw order for replay and [required results](#required-results) apply throughout.

**Numerical work.** Exact count totals can be established during input preparation. Accurate summation is useful for occasional floating-point totals and dot products. Repeated reductions over channels, including likelihood calculations, can remain vectorized in binary64. The benefit of more costly accumulation can be assessed by checking its effect on selection and reported assignments.

Closely related profiles can make the support sensitive to numerical error. A converged NNLS solver that avoids explicit inversion of the normal equations can help. The reconstruction used to score a trial can also establish properties of its fitted intensities. The [projection checks](#estimate-coefficients-by-euclidean-projection) distinguish trials that only need a valid reconstruction from decisions that depend on a disputed coefficient's sign.

**Repeated subsets.** For a search set of size $k>1$ in a panel of size $p$, there are $k$ deletion trials and either $p-k$ or $p-k+1$ addition trials. After a deletion, the trial that tests adding the removed member back can use the previous score. The accepted solution can supply the starting score for the next step. Keeping these two results avoids storing every trial. Reuse depends on the same target, basis values, column order and numerical settings. A changed basis requires a new fit. The [rule for an immediate reversal](#4-bidirectional-selection) still applies.

**Bootstrap memory.** Raw channel assignment probabilities occupy $8RFJ$ bytes per specimen in binary64. With 100 draws, 96 channels and 101 signatures this is about 7.4 MiB per specimen, or 7.2 GiB for 1,000 specimens held together. Processing one specimen or a bounded batch at a time allows the arrays to be released after summarization and any requested export. Identical spectra can share a fit while each occurrence keeps its place and weight in the bootstrap.

The [percentile ranks](#percentile-definition) are common to every scalar summary with the same draw count and confidence level. At 100 draws and 95% confidence, only the values at zero-based sorted positions 2, 3, 96 and 97 enter the bounds. The exact rank calculation supplies the indices and interpolation weight once. Selecting those order statistics and applying the specified binary64 interpolation in blocks gives the same intervals as sorting every series in full.

**Calibration reuse.** The [sequential searches](#search-the-two-cutoffs-in-sequence) define which candidates receive simulations. Within that design an implementation can also reuse identical deterministic fits.

| Case | What can be shared | Effect on simulation |
|---|---|---|
| Repeated matching panel | The first occurrence of a candidate set after expansion supplies the order, cutoff and decomposition, even if a later occurrence orders the same members differently. | Only the first occurrence receives a simulation. Duplicates consume no draws. |
| First refit cutoff | The winning matching trial already fitted the trainers at $g_1$. Its deterministic fit can be reused if the observed counts, ordered profiles, cutoff and fitting settings agree. | Every refit cutoff, including $g_1$, receives a fresh simulation and discovery seed from the second stream, even when exposures coincide. |

One simulated cohort can be processed at a time. A deterministic assignment algorithm can [align the discoveries](#align-the-discoveries) without enumerating permutations. The same pairing supplies both the distance and the absolute errors. In the [tied example](#alignment-and-tests), the two optimal pairings have equal costs but different error vectors. Comparing the pairings directly tests agreement with the reference convention.

After scoring, the simulated counts and rediscovered profiles can be released. Keeping each evaluated trial's distance, error vector, complexity, cutoff and diagnostic summary allows the reference to be identified and compared with one challenger at a time. Retaining each candidate's decomposition or positive trainer counts until the winner is known can avoid repeating the winning fit. Once selection is complete, the [calibration history](#diagnostic-outputs) and winning results suffice for routine use.

**Verification and reporting.** The [discovery record](#verify-the-observed-discovery) and catalog can be verified once on entry to calibration and their identities reused while the matrices and axes remain unchanged. A new population or changed input needs its own verification. The calculations that produce the scores, alignments, warnings and positive trainer counts can supply the diagnostics directly, avoiding a second fit or repeated serialization of the inputs.

**Scheduling and sensitivity.** Independent specimens and bootstrap spectra can be processed concurrently. Predetermined draws or equivalent streams preserve input and draw order independently of scheduling. Limiting nested parallelism leaves the available workers free for each fixed-rank discovery. A [sensitivity study](#interpret-the-result) can repeat calibration on one observed discovery to isolate variation between calibration seeds. Varying the observed discovery seed or the specimen bootstrap seed separately addresses different questions. These extra runs are optional.

### Reproducibility

Separate agreement on supplied inputs and draws from exact seeded replay and from agreement of sampling laws. With fixed inputs, compare the initial projection, move sequence, final coefficients, cleanup, panels and reconstruction. Check numerical values and discrete decisions separately. A difference at a tied optimum has a different interpretation from a disagreement on a well-separated decision. Exact replay also needs the same generator, sampler, ordering and numerical environment. For independent streams, test the [sampling distribution](#additional-conformance-tests) over prespecified repetitions.

For calibration, the [fixed rediscovery example](#one-matching-panel-and-four-refit-trials) isolates cutoff selection. The [two-pass experiment](#a-verified-two-pass-experiment) tests actual rediscovery. Compare the ordered matching representatives, training coefficients, fitted burdens, simulated counts, derived seeds, alignments, errors, probabilities and winners. Inspect these intermediates during a test. The [routine record](#diagnostic-outputs) keeps the summaries needed to interpret the decisions.

## 12. Method sources and scope

The publications below provide scientific context for the choices described here.

- [Jin et al., Accurate and sensitive mutational signature analysis with MuSiCal (2024)](https://www.nature.com/articles/s41588-024-01659-0), Methods, “Matching and refitting”, equations 2–5 and Extended Data Fig. 5, motivates the projected coefficients, per-mutation score and backward and forward decisions. Figure 5 and Supplementary Fig. 8 discuss simulation-based parameter optimization. This specification chooses the sequential search, one simulation per evaluated candidate, a fixed rank and a pooled 95th-percentile tail.
- The same paper's PCAWG SBS analysis describes an inclusive 1% channel condition and a fivefold peak difference, corresponding to a ratio of 0.20. [Section 5](#one-pass-of-background-cleanup) uses a strict channel comparison above 0.01 and a peak ratio below 0.25.
- [MSA, reproducible mutational signature attribution with confidence based on simulations (2021)](https://doi.org/10.1186/s12859-021-04450-8) gives context for mutation resampling. Section 7 specifies the fixed-burden multinomial draw and the summaries for this experiment.

Only calibration assumes a conforming Cornetto implementation. It relies on the discovery settings, results and verification conventions of that implementation. No internal optimizer state is needed.

## Reference reproducibility

Agreement on fixed inputs and equivalent sampling distributions define the scientific calculation. Exact replay from a seed additionally depends on the generator, sampler, numerical environment and draw order. The following conventions reproduce the numerical examples. They describe one reference experiment and place no language requirement on an independent implementation.

### Specimen resampling

The [five-draw example](#five-resamples-with-repeated-spectra) uses the PCG64 generator and multinomial sampling convention of NumPy 2.5.5. Each specimen begins with a fresh stream initialized from the same recorded unsigned 64-bit seed under that generator's default seed mixing. Draws visit only the occupied channels in input order. Each draw retains its place in the sequence even when two spectra are identical.

For the [support example](#zero-and-positive-coefficients), draw 100 times from counts $(448,64)$ at seed 1. Use exactly the same resamples for both values of $d$. The second-channel count exceeds 64 in 43 draws and equals it in five. Thus the positive frequencies for B are 43/100 and 48/100 respectively. Those counts apply only to these reference draws. A different generator can exercise the same three decision cases with different frequencies.

### Calibration streams

The [one-panel](#one-matching-panel-and-four-refit-trials) and [two-pass](#a-verified-two-pass-experiment) examples use PCG64 with the SeedSequence mixing convention and multinomial sampler of NumPy 2.5.5. These details identify the reference draws. The [sampling rules](#reproduce-the-simulation-streams) also permit other generators.

1. For root seed $s$ and search number $t$ (1 for matching, 2 for refitting), the ordered entropy inputs are $(s,1,t)$ with an empty spawn key. The mixer receives the entire unsigned 64-bit root and initializes PCG64 directly, once per search.
2. Each evaluated candidate consumes a multinomial draw for each specimen in input order, over **all** channels including zeros. The next full unsigned 64-bit output word is the child seed. Cornetto receives it unchanged. The search stream then continues with the next evaluated candidate. Duplicate matching panels consume nothing.
3. Each observed pass restarts the search streams. A matching-only experiment uses just the first stream. Reproducing rediscovery itself requires the same Cornetto replay conventions and effective settings.

For the two-pass example the root is $2^{63}+1$. The reference draws below use exactly **two channels** throughout. The matching stream restarts on the cleaned population. Its different number of specimens changes where the child seed is drawn.

| Pass and search | Rank | Simulated count columns in trainer order | Child seed |
|---|---:|---|---:|
| Initial matching | 2 | $(4,0),(0,4),(4,0),(3,1)$ | 17308149877023393455 |
| Cleaned matching | 1 | $(4,0),(4,0),(4,0)$ | 6330270687929583104 |
| Cleaned refitting | 1 | $(3,1),(4,0),(3,1)$ | 17765971898362041266 |

As a separate sampler check, append 94 zero probabilities to each fitted distribution before drawing. All added channels stay empty. In the first two channels the last two simulated columns exchange values in initial matching and cleaned refitting. Cleaned matching is unchanged. The three seeds in table order are 4674132565987061277, 6330270687929583104 and 2617350537881919017. Changing the number of channels can change stream consumption. The padded draws cannot be substituted into a verified two-channel discovery.

### Alignment and tests

For reference replay take the lexicographically first tuple of recovered column indices among exactly minimum-cost assignments, reading the observed rows in order. The same tuple determines the distance and absolute errors. A deterministic alternative can change a decision at equality and limits replay claims for tied cases. No enumeration of all assignments is required.

**Tied assignment check.** Use observed columns $(1,2,3,5,5)/16$, $(1,3,3,3,6)/16$ and recovered columns $(4,2,2,2,6)/16$, $(6,3,3,1,3)/16$. The cost rows are $(10,23)/64$ and $(6,19)/64$. Both permutations cost $29/64$. Pairing first with first and second with second gives three zero entries among the ten absolute errors. The other pairing gives two. A comparison of the minimum total cost alone misses this difference.

The one-sided Mann–Whitney calculation uses the lower tail, automatic exact or asymptotic selection and the continuity correction described in [Section 8](#choose-a-winner-within-one-search). The explicit formulas and supplied vectors allow these decisions to be tested independently of a particular library.
