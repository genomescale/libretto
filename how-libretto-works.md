# How Libretto works

**From tumor mutation counts to de novo profiles and named exposures**

[Quick start](README.md#quick-start) · [Advanced use](docs/advanced.md) · [Specification](libretto-clean-room-specification.md) · [Methods and evidence](#what-the-evidence-establishes)

Libretto learns recurring patterns of mutations from a cohort of tumors. It then estimates how much each pattern contributes to each tumor. A study of APOBEC-associated mutagenesis, for example, might ask whether two patterns can be distinguished and whether the same patients show high activity of both. Those questions depend on different parts of the analysis.

[Libretto](README.md) includes an independent, from-scratch reimplementation of the [Cornet fitting algorithm](README.md#original-methods). Libretto’s discovery workflow uses the resulting fits to choose medoid restarts, align and average profiles, select the number of signatures by channel prediction and estimate named exposures by sparse KL refitting. This guide follows those decisions from the counts to the reported exposures. [How Cornet and Libretto differ](libretto-method-comparison.md) compares the workflow with Sonata and MuSiCal.

| Start with a research question | Follow the computation |
|---|---|
| [Can two processes be separated?](#what-can-a-mutation-spectrum-tell-us) | Count matrices, nonnegative mixtures and identifiability |
| [How does Cornet use co-occurrence?](#how-cornet-models-co-occurrence) | A Poisson model with low-dimensional interactions |
| [Which tumors influence discovery?](#which-tumors-influence-discovery) | Optional cohort screening, resampling, normalization and regularization |
| [How does one fit learn a profile?](#one-iteration-of-libretto) | A worked example, matrix operations, Newton steps and convergence |
| [What does an exposure measure?](#from-latent-activity-to-reported-exposure) | A second optimization and three different measures of fit |
| [How many signatures recur?](#how-libretto-chooses-the-number-of-signatures) | Starts, medoid restarts and consensus |
| [Which rank predicts best?](#which-rank-predicts-the-other-channels) | Sparse KL matching, held-out channel deviance and specimen refits |
| [Do two runs agree for the same patients?](#how-to-compare-two-discoveries) | A Python example for matching signatures and comparing exposures |
| [What determines runtime and memory?](#what-determines-runtime-and-memory) | Matrix operations, storage, parallel execution and measured trade-offs |
| [What evidence supports a biological claim?](#from-a-profile-to-a-biological-claim) | Catalog interpretation, patient-level checks and reproducibility |

## What can a mutation spectrum tell us?

### From variants to a matrix

A somatic mutation is a change acquired in a cell lineage. A tumor genome contains mutations accumulated over that lineage's history. Different sources of DNA damage and different ways of processing the damage can leave characteristic distributions of mutation types. A **mutational signature** describes such a distribution. Multiple processes can contribute to the same tumor, and one mechanism can give rise to several recognizable patterns.

For single-base substitutions, the common **SBS96** classification records the substituted base and the immediately adjacent bases. For example, `T[C>T]A` means that a C between T and A became T. Reading the appropriate DNA strand puts the central reference base in the C or T orientation. Six substitution classes, four possible left neighbors and four right neighbors give $6 \times 4 \times 4 = 96$ channels. See [Alexandrov et al. on mutational signatures in human cancer](https://www.nature.com/articles/s41586-020-1943-3).

Counting variants gives a matrix $X$ with $F$ channels in rows and $N$ tumors in columns. A column is the tumor's **spectrum**. Its sum is the observed mutation **burden** in the analyzed territory. Aggregation discards genomic positions, the order in which mutations arose and which mutations occurred together in a cell. A model of $X$ has no direct access to those facts.

With $K$ signatures, Libretto reports a reconstruction

$$
\widehat X = WH, \qquad
\widehat X_{fn} = \sum_{k=1}^{K} W_{fk} H_{kn}.
$$

Each column of $W$ is a **profile**, a distribution over mutation channels that sums to one. Each column of $H$ lists the fitted **exposures**, or contributions of the signatures to one tumor. With original mutation counts as input, a contribution of 100 means the component contributes 100 expected mutations to the reconstruction. The calculation does not identify which 100 variants came from that process. An exposure here is a statistical estimate and need not denote a dose of an environmental agent.

**De novo discovery** learns both matrices from the cohort. The proposed component count $K$ is called the rank. The essential difficulty is that observing their product may reveal much less about the factors than one might expect.

**Reading a discovery result.** The columns of `run.W` are the learned profiles and the rows of `run.H` give their [de novo exposures](#from-latent-activity-to-reported-exposure) by tumor. For [named signatures](#which-rank-predicts-the-other-channels), `run.match.B` describes each learned profile as a mixture of catalog references. Read `run.refit.E` for the expected mutation counts attributed to those references in individual tumors. A single learned profile can match several references, so the selected rank and the panel size can differ.

### Two different reasons for ambiguity

**Similar profiles.** Imagine two signatures over just two channels. One has probabilities $(0.51,0.49)$ and the other $(0.49,0.51)$. Consider two possible allocations of 100 mutations in a tumor.

| Exposure of signature 1 | Exposure of signature 2 | Expected channel 1 | Expected channel 2 |
|---:|---:|---:|---:|
| 75 | 25 | 50.5 | 49.5 |
| 25 | 75 | 49.5 | 50.5 |

Reassigning 50 mutations reverses which signature dominates the tumor, yet the prediction moves by just one count in each channel. In linear algebra terms, exchanging equal amounts between the two components changes the predicted spectrum by that amount times the **difference between the profile columns**. When the columns nearly coincide, the inverse problem is ill-conditioned. This ambiguity persists even if the profiles are known exactly. The [MuSiCal discussion of broad signatures](https://pmc.ncbi.nlm.nih.gov/articles/PMC10937379/#Sec9) gives relevant examples involving SBS3, SBS5 and SBS40.

**Similar activity patterns.** Two profiles can have clearly distinct peaks yet always occur in the same ratio. Suppose the second process contributes twice as much as the first in every tumor. A single composite profile $(W_1+2W_2)/3$ with the pair's combined exposure reproduces their contribution exactly. More tumors with that ratio refine the composite. A few tumors with a different ratio can be much more informative about its components. This ambiguity concerns the rows of $H$ across the cohort.

### Why the distinction matters for APOBEC

SBS2 and SBS13 are both associated with APOBEC-mediated cytosine deamination. Subsequent processing of the resulting uracil lesions helps determine the balance between C>T and C>G substitutions. [Petljak et al.](https://www.nature.com/articles/s41586-022-04972-y) investigated these mechanisms experimentally in human cancer cells.

In [Figure 1b of the Cornet preprint](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=3), simulated SBS2 and SBS13 activities varied together while SBS5 varied independently. Conventional nonnegative matrix factorization recovered an SBS13-like profile containing some of the SBS2 pattern. Consequently, a higher fitted SBS13 contribution could partly reflect SBS2-like mutations. The estimated correlation between the activities weakened.

A study of total APOBEC-associated mutagenesis might still obtain a useful estimate from the sum of the two contributions. A study of lesion processing depends precisely on the split. For that question, inspect the distinguishing peaks, the tumors in which the balance changes, and whether that change recurs across fits. The sum can also change if either component exchanges signal with a third signature.

## How Cornet models co-occurrence

The biological observation is that some signatures tend to be active in the same tumors. A high-burden tumor, however, often has large counts of many mutation types. To separate a general burden effect from preferences for particular combinations of signatures, [Cornet, equations 5–7](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=15), models the logarithm of each latent activity as a sum.

$$
\log A_{kn} = a_k + b_n + u_k^\top v_n,
\qquad M_{fn} = (PA)_{fn}.
$$

- The **signature baseline** $a_k$ allows a signature to be generally abundant or rare across the cohort.
- The **tumor offset** $b_n$ adjusts the overall activity of all signatures in tumor $n$ together.
- The **interaction** $u_k^\top v_n$ allows a particular combination of signatures to be unusually active or quiet in that tumor. Each signature and each tumor gets a vector of $D$ numbers, called an embedding. Their dot product measures alignment. Increasing the interaction by $\log 2$ doubles the rate when the offsets are held fixed.

$P$ and $A$ are the profiles and activities **inside one fit**. Cornet models channel counts as conditionally independent Poisson observations with means $M_{fn}$. This is a count model in which a channel with a higher expected count also has higher sampling variance. Libretto later computes the reported $W$ and $H$ in a [separate estimation step](#from-latent-activity-to-reported-exposure).

| Quantity | Dimensions | Interpretation |
|---|---|---|
| $X$, $Y$, $Z$ | $F \times N$ | Original input, prepared replicate and counts after the numerical floor, respectively |
| $P$, $W$ | $F \times K$ | Internal profiles and reportable profiles |
| $A$, $H$ | $K \times N$ | Latent activities and refitted contributions |
| $U$, $V$ | $K \times D$, $N \times D$ | One row vector per signature and per tumor |
| $UV^\top$ | $K \times N$ | Interactions on the log activity scale |

### Where the original counts enter the calculation

Discovery needs a count matrix and a reference catalog. Follow one candidate rank through these calculations. Each replicate gets its own prepared counts. Above rank one, several random starts compete on that same matrix. Libretto returns to the original counts to compare fits, estimate de novo exposures, score the matched panel and estimate named exposures.

```mermaid
flowchart TD
    X["Original tumor counts X"] --> Y["Prepare one bootstrap replicate"]
    Y --> Fit["Choose the best of four starts at K above 1"]
    Y --> One["Pool channels across tumors at K = 1"]
    Fit --> Filter["Fit exposures on X by NNLS and filter replicates by KL error"]
    One --> Filter
    X --> Filter
    Filter --> Restart["Above K = 1, try each restart medoid on every survivor"]
    Restart --> Pool["Align winners to their overall medoid and average profiles"]
    Filter -->|K = 1| Pool
    Pool --> H["Estimate de novo H by NNLS on X"]
    Pool --> Match["Match consensus profiles by sparse KL"]
    C["Reference catalog"] --> Match
    Match --> Select["Compare ranks by predicting held-out channels with each panel"]
    X --> Select
    Select --> E["Refit original tumors by sparse KL on the winning panel"]
    X --> E
```

Even when you fix the rank, discovery produces a consensus, a matched panel, channel losses and named exposures. Use `fit` on an already prepared matrix to study a single optimization in isolation. This operation needs no catalog.

### What the vectors let the model learn

Cornet assigns each embedding a centered Gaussian distribution with covariance $\tau I_D$. The shared variance $\tau$ is estimated during fitting. A small variance discourages large deviations from baseline. A larger variance gives the model more freedom to explain differences among tumors.

Hold the signature vectors fixed and imagine drawing a tumor vector $v$ from this distribution. The interaction vector for that tumor is $Uv$. Its covariance is

$$
\mathrm{Cov}(Uv \mid U,\tau) = \tau UU^\top.
$$

The $(k,j)$ entry is $\tau u_k^\top u_j$. For nonzero vectors the cosine of their angle gives the correlation of the **interaction terms on the log scale** under this Gaussian model. Vectors pointing in similar directions favor positive association. Vectors pointing in opposite directions favor negative association. Exponentiating the log activities and constraining their sum within a tumor can change the correlations. A cosine between **profile columns** measures a different property, the similarity of the mutation spectra.

The covariance has rank at most $\min(K,D)$. The [Cornet preprint, p. 17](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=17) reports using $D=K$ in every analysis. This is Libretto's default. Setting `embedding_dimension` to a positive integer fixes $D$ throughout the rank search. For example, at $K=6$ with $D=2$, the model still learns six channel profiles. Each profile and each tumor has a two-coordinate vector. Reducing $D$ at fixed $K$ restricts the patterns of co-occurrence the model can express. For instance, with $D=1$, every nonzero interaction is a multiple of the same random quantity, so each pair of nonzero interactions has correlation +1 or −1 under the model. This is a strong assumption even if the solver runs faster. Increasing $D$ beyond $K$ adds parameters without increasing the maximum rank of the covariance matrix.

Rotating all the vectors together leaves every dot product unchanged. There is no unique coordinate for smoking, age or a repair defect. An [isolated fit](src/libretto/discovery.py) returns `U`, `V`, `a`, `b` and `tau`. With `detail=True`, discovery keeps these quantities in `rank.fits` for ranks above one. The pooled rank-one fit has no embeddings. Each fit has its own coordinates. Raw embeddings from different fits cannot be averaged meaningfully without accounting for this freedom to rotate. A consensus combines profiles and has no single set of embeddings.

Correlating rows of $H$ measures empirical co-activity in the reported contributions. Absolute contributions share variation in tumor burden, fractions share a denominator, and taking logarithms requires a decision about zeros. None of these operations recovers $\tau UU^\top$.

**Reading the preprint alongside this guide.** In Supplementary Algorithm 1 the signature and specimen vectors are $\ell_k$ and $u_d$, the offsets are $\alpha_k$ and $\beta_d$, the shared variance is $\sigma^2$ and the embedding dimension is $m$. Here those quantities are $u_k$, $v_n$, $a_k$, $b_n$, $\tau$ and $D$, respectively.

## Which tumors influence discovery?

### Cohort membership and sequence opportunity

Libretto analyzes the columns supplied to it. The cohort definition is therefore part of the analysis. Keeping a hypermutated subgroup can give its mutations considerable weight in the learned profiles. Removing it can eliminate precisely the tumors that separate two processes. For example, a study of mismatch repair deficiency might focus on tumors excluded from a broader signature survey. Record how cases entered the cohort, especially if preliminary signature calls determined eligibility. That decision also determines the denominator for a prevalence estimate.

The DNA sequence also influences the observed spectrum. A trinucleotide that is common in the sequenced territory offers more sites for mutation than a rare one. Identical SBS96 row labels do not establish that exomes, genomes or differently filtered samples had the same opportunities. Consider [assay-specific opportunity adjustment](https://pmc.ncbi.nlm.nih.gov/articles/PMC9191211/) and [variant-calling effects](https://pmc.ncbi.nlm.nih.gov/articles/PMC12713130/) before comparison. The input matrix has no information about callable sequence, missing sites or confidence in individual variant calls. Libretto rejects masked counts. A measured zero and an unobserved count have different meanings.

[Libretto's input validation](src/libretto/data.py) keeps each tumor and channel identifiable throughout the analysis. Labels must be unique nonempty strings or integers. An integer and a string of the same digits are distinct. An unlabeled axis receives zero-based positions before any subsetting.

### When does screening change the cohort?

`discover(X, catalog=C)` runs one discovery pass on the full cohort. The optional [`discover_cohort(X, catalog=C)`](src/libretto/discovery.py) first runs the same discovery, then examines the **de novo NNLS exposures** of its selected consensus. Every tumor needs a positive original burden for this analysis. For each component separately, Libretto divides its exposure in each tumor by that tumor's **observed mutation total**. The sum of the tumor's fitted exposures across components can differ from this denominator.

The [screen](src/libretto/screening.py#L18-L95) measures concentration with the Gini coefficient of these ratios. A component with an initial Gini above 0.65 qualifies for testing. Libretto tentatively drops the largest ratio, taking the later input position first at a tie. It proposes that tumor for removal only if the Gini falls by **more than 0.05**. It repeats on the remaining ratios until the first failed test or a cap of 20% of the original cohort, rounded to the nearest integer per component. A set of all zeros has undefined Gini and stops testing.

For sorted ratios $r_1\leq\cdots\leq r_m$ the Gini coefficient is

$$
G=\frac{\sum_{i=1}^m (2i-m-1)r_i}{m\sum_{i=1}^m r_i}.
$$

After a proposed drop the weights change because $m$ changes. Libretto recomputes them on the shorter prefix, summing in ascending ratio order. Both thresholds are strict. Compare the saved decisions before rounding a value for display.

For example, take four tumors with four mutations each and component exposures $(2,66,2,2)/17$. The ratios have Gini $2/3$. Without the second tumor, all three remaining ratios are equal and positive, so their Gini is zero. The screen proposes removing the second tumor. Had the other three exposures been exactly zero, the shorter Gini would have been undefined and this component would have proposed no removal.

```python
import numpy as np
import libretto as li

counts = [[4, 4, 4, 4]]
H = np.array([[2, 66, 2, 2]]) / 17
screen = li.screen(counts, H)
trace = screen.diagnostics.evidence[0]
print(trace.initial_gini, trace.tests[0].gini)   # about 0.667, then 0
print(screen.proposed[0].position)                # 1, the second column
```

The cap applies separately to each component. The union of all proposals can therefore include more than a fifth of the tumors.

Libretto combines proposals across components. If at least one tumor was proposed and at least two would remain, it runs discovery once more on the surviving original columns in order. The cleaned pass uses the same settings and restarts the same random streams, capping the rank grid at the new cohort size. It receives no further screen. An invalid cleaned grid fails the experiment. When there are no proposals or too few survivors, the initial result stands.

Inspect `result.initial`, `result.diagnostics.screen`, `result.proposed`, `result.removed` and `result.cleaned` together. Each pass has its own rank and component labels. The `result.final` field gives the cleaned result when available and the initial result otherwise. A cleaned pass includes only the surviving tumors. Use `result.initial` for estimates covering the entire original cohort. To examine proposals for an existing exposure matrix alone, use `screen(X, H)`. Concentration is evidence about a signature's distribution in this cohort. A rare process of biological interest can also trigger the screen.

### Three operations that are easy to confuse

Each [discovery pass](src/libretto/discovery.py) includes repeated fits and consensus even at a fixed rank. `fit(Y, rank, X=...)` performs one optimization on an already prepared matrix $Y$. It skips the following three operations. The optional $X$ sets the target for reporting, which otherwise defaults to $Y$.

**1. Resample mutations within each tumor.** Libretto keeps the patient list fixed during a pass. It checks that each integer entry can be stored exactly and accumulates integral columns into exact totals. A column containing $2^{53}$ and 1 requires exactly $2^{53}+1$ trials. Individual integer counts must be exactly representable in binary64. For fractional counts, the total rounds to the nearest integer with ties to even. The [multinomial sampler](src/libretto/optimizer.py#L28-L90) draws that many mutations using the observed channel proportions. Absent channels stay absent. A column with only one occupied channel needs no random draw. Every [trial count](src/libretto/settings.py) must fit a signed 64-bit integer. The first most abundant occupied channel takes the final sampling position, where the multinomial sampler uses the remaining probability. Libretto restores the original channel order afterward. See the [limits at extreme burdens](docs/numerics.md#extreme-burdens). Consider three encodings of the same 3-to-1 balance.

| Two input channels | Draws per replicate | What the solver receives before further preparation |
|---|---:|---|
| 75 and 25 | 100 | Counts fluctuating around 75 and 25 |
| 0.75 and 0.25 | 1 | Either (1, 0) or (0, 1) |
| 0.375 and 0.125 | 0 | An empty column in every replicate |

If some positive totals are at most 0.5 and others receive draws, [Libretto warns for that pass](src/libretto/discovery.py). **A tumor that supplies no sampled mutations can still have positive reported exposures.** Its original spectrum remains available for the final refit. If all totals round to zero, discovery fails. Bootstrapping also requires strictly positive input totals. A separate warning covers the case where every tumor receives one draw and at least one spectrum spans multiple channels.

These replicates probe sampling variability within tumors and, through random starts, variability among fitted solutions. To see whether discovery depends on a single unusual patient, repeat the analysis without that patient or examine a prespecified stratum. Repeatedly drawing mutations from the same patients cannot establish generalization to an independent cohort.

**2. Decide how much weight to give each tumor.** The default preserves relative burdens after resampling. With `normalize=True`, [Libretto divides each positive resampled column by its total](src/libretto/optimizer.py#L93-L110). This gives a low-count tumor's imprecisely estimated spectrum the same total weight in the count model as a high-count tumor's spectrum. Supply original counts so that the bootstrap still reflects their different sampling uncertainties. If only proportions are available, use `bootstrap=False` or `--no-bootstrap`. Reported contributions then use the supplied scale. The original burdens cannot be recovered.

**3. Choose the common scale for fitting.** Libretto multiplies the entire prepared matrix by one factor to make the mean column sum equal to `burden_multiplier` times $F$. For SBS96, the default gives $10 \times 96 = 960$ fitted counts per tumor on average. The [Cornet supplement, pp. 7–8](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=30) describes scales from 960 to 3,840 across SBS analyses. These are internal fitting units. Clinical tumor mutational burden in mutations per megabase has a different denominator.

Why can one common multiplier change the result? For observed counts $X$ and predicted counts $M$, the Poisson discrepancy obeys $D_{\mathrm{KL}}(cX\Vert cM)=cD_{\mathrm{KL}}(X\Vert M)$ for $c>0$. The Gaussian cost of a given set of vectors at fixed variance stays the same. Quadrupling the counts therefore gives discrepancies in the spectra four times the weight relative to that cost, before the parameters are re-estimated. No new observations have been collected. Conversely, normalizing each sample to one and disabling rescaling can give the Gaussian term considerable influence. See the [input-scale warnings](src/libretto/discovery.py).

The resulting matrix is $Y$. For numerical stability the solver uses $Z_{fn}=\max(Y_{fn},2^{-23})$. An empty resampled column thus enters optimization with the same tiny value in each channel. That floor supplies no information about the tumor's original spectrum.

## One iteration of Libretto

At a fixed rank, discovery alternates between estimating how the current profiles explain the counts and revising the parameters that generated those profiles and activities. One complete round is a **sweep**. The most consequential implementation detail for understanding a sweep is **which estimates are held fixed while others change**.

### How are the starting profiles chosen?

Each ordinary start [draws a new set of profiles](src/libretto/optimizer.py#L113-L122) independently of the reference catalog. The $K$ columns each come from a Dirichlet distribution with concentration one for every channel. This gives equal probability to equal volumes of the space of possible profiles. For two channels, for example, draw $p$ uniformly between zero and one and start with $(p,1-p)$. The solver [normalizes and floors](libretto-clean-room-specification.md#initial-profiles) each starting profile.

Signature and tumor vectors start as independent standard normal draws. A change of seed can therefore affect both the starting spectra and how the model allocates their activities to tumors. [Medoid restarts](#why-choose-medoids-twice) take both profiles and vectors from an earlier fit. In either case the offsets start at zero and $\tau$ starts at one.

For a controlled experiment, Python accepts supplied profiles `P` and embedding vectors `U` and `V` through `draws`. These replace the corresponding draws in an isolated fit or the first start of a discovery replicate. Discovery at rank one pools counts directly and skips all profile and embedding draws.

### A mutation can be compatible with several signatures

At the start of each sweep, [Libretto adjusts the tumor offsets](src/libretto/optimizer.py#L405-L443) so that the activities in each tumor sum to its prepared total $T_n=\sum_f Z_{fn}$. This is a softmax over signatures, scaled by $T_n$. Subtracting the largest log weight before exponentiation keeps intermediate values in range.

$$
A_{kn} = T_n \frac{\exp(a_k + u_k^\top v_n)}
                       {\sum_j \exp(a_j + u_j^\top v_n)}.
$$

Now consider a mutation in channel $f$. Its expected contribution from signature $k$ depends on both the probability of that channel under the signature and how active the signature is in that tumor. The expected count allocated to this signature in that cell is

$$
R_{fkn} = Z_{fn}\frac{P_{fk} A_{kn}}{(PA)_{fn}}.
$$

For integer data this follows by conditioning independent Poisson counts from the different signatures on their observed sum. The same proportional calculation applies to fractional inputs. The allocations sum back to the observed cell count. They describe uncertainty over the possible sources of mutations.

### A worked example with two channels

Take two identical tumors, each with counts $(9,1)$. Start with profiles $(0.75,0.25)$ and $(0.25,0.75)$ and activities $(5,5)$ in each tumor. The model predicts $(5,5)$ across channels. For either tumor the allocation is

| Channel | Observed | Predicted | Allocated to signature 1 | Allocated to signature 2 |
|---|---:|---:|---:|---:|
| First | 9 | 5 | $9 \times 0.75 = 6.75$ | $9 \times 0.25 = 2.25$ |
| Second | 1 | 5 | $1 \times 0.25 = 0.25$ | $1 \times 0.75 = 0.75$ |
| Total | 10 | 10 | 7 | 3 |

The first signature gets seven expected mutations. Its revised profile is the distribution of those seven across channels, $(6.75/7,0.25/7)=(27/28,1/28)$. The second profile becomes $(3/4,1/4)$. Pooling over the identical tumors doubles numerator and denominator, leaving those proportions unchanged.

With contributions $(7,3)$, these revised profiles reproduce $(9,1)$ exactly. A **single** profile $(0.9,0.1)$ with contribution 10 also reproduces the observations exactly. Even perfect reconstruction cannot tell us whether the two tumors contain one process or two. The example also shows why the number of expected mutations allocated to a signature and the activity used to make the allocation must be distinguished.

### How the implementation avoids a large array

The conceptual allocation $R$ has $FKN$ entries. The next steps need only its sums over channels and over tumors. Define elementwise division and multiplication by $\oslash$ and $\odot$. Libretto computes

$$
J=Z\oslash(PA), \qquad
C=A\odot(P^\top J), \qquad
Q=P\odot(JA^\top).
$$

$J$ measures observed relative to expected counts, here $(9/5,1/5)$ in each tumor. $C$ contains the signature allocations per tumor, here $(7,3)$. Each entry of $Q$ is the expected count allocated to a signature in one channel, summed across tumors. Libretto [normalizes each column](src/libretto/optimizer.py#L387-L402), then raises entries below $2^{-23}$ to that floor. Internal profiles can therefore sum to slightly more than one. The vector updates still use the unit-sum formula, and Libretto restores unit sums for reporting. A nonpositive or nonfinite update total triggers a constant replacement profile. The replicate warning records the component, first affected iteration and number of recoveries, even if the fit later converges.

This is the same allocation expressed as matrix products. The code can use optimized linear algebra routines and overwrite the predictions with $J$ once the predictions are no longer needed. For 96 channels, 20 signatures and 10,000 tumors, explicitly storing $R$ in 64-bit floating point would require about 146 MiB **per active fit**. The ratio matrix $J$ takes about 7.3 MiB. Both calculations still require work proportional to $FKN$. The saving is primarily in storage and data movement.

### How Libretto updates the baseline and interactions

The allocation gives a new estimate of the total activity of each signature across tumors. [Libretto's fitting loop](src/libretto/optimizer.py#L427-L477) first adjusts the baseline $a_k$ so that, with the current interactions and tumor offsets held fixed, the modeled rates for signature $k$ sum to its allocated total. It then updates the signature vectors, the tumor vectors and their shared variance. Finally it updates the profiles using the allocation from the start of the sweep.

In the two-channel example, take the signature vectors to start at zero and the tumor vectors at one in a single dimension. Each tumor started with five expected mutations per signature. Both now allocate seven to the first and three to the second. The baseline changes are $\log(7/5)$ and $\log(3/5)$. These changes alone explain the common excess and deficit, leaving no discrepancy for the signature vectors to explain at their initial values.

The new baselines imply rates of seven and three, but the sweep still uses the **earlier** $A=(5,5)$ per tumor for the profile update and convergence check. Libretto recalculates $A$ at the start of the next sweep. [Sonata and Libretto share this update order](libretto-method-comparison.md#why-the-update-order-matters). The preprint's pseudocode places the signature baseline adjustment later.

### Why Newton's method is practical here

Consider the task of updating one tumor's vector $x$ while all signature vectors $u_k$ and the offsets are fixed. The allocated counts $C_{kn}$ tell us how much activity each signature should explain in this tumor. Write $\eta_k=a_k+b_n+u_k^\top x$ and $\rho_k=\exp(\eta_k)$. The part of the [row objective](libretto-clean-room-specification.md#row-objective) that varies with $x$ is

$$
f(x)=\sum_k \big(C_{kn}\eta_k-\rho_k\big)-\frac{x^\top x}{2\tau}.
$$

The first term rewards rates compatible with the allocations. The second penalizes large movements away from the origin. The gradient $g$ gives the direction of steepest increase. The negative Hessian $B$ describes how quickly the surface bends.

$$
g=U^\top(C_{\cdot n}-\rho)-x/\tau,
\qquad B=U^\top \mathrm{diag}(\rho)U+I_D/\tau.
$$

A Newton step solves $Bp=g$ for a proposed change $p$. For any positive finite $\tau$, the diagonal term makes $B$ positive definite in exact arithmetic. The individual row problem has a unique optimum even when some signatures always occur together. That guarantee holds **conditional on the other parameters**. Learning the profiles and both sets of vectors together remains a nonconvex problem.

[Libretto](src/libretto/optimizer.py#L153-L216) constructs the small $D \times D$ matrix and uses a Cholesky factorization. If the solve is unreliable it tries additional diagonal damping, then a scaled gradient direction. Backtracking halves the proposed step until the actual gain is sufficient. The algorithm can thus shorten a step that looks attractive under a local quadratic approximation.

To test a step $\gamma p$, let $s_k=\gamma u_k^\top p$ be the change in a log activity. The exact gain in the row objective is

$$
\gamma g^\top p-\frac{\gamma^2\lVert p\rVert_2^2}{2\tau}
-\sum_k \rho_k\big(\exp(s_k)-1-s_k\big).
$$

The [gain calculation](src/libretto/optimizer.py#L220-L227) evaluates the small remainder with a series for $|s_k|<10^{-4}$. This avoids subtracting two large, nearly equal objective values. Starting at $\gamma=1$, Libretto tests up to 80 step sizes and requires a finite gain at least $10^{-4}\gamma g^\top p$. It rejects trials with a log rate above 700. Exhausting the search raises an error.

In production, Libretto updates every signature vector using the current tumor vectors, then every tumor vector using the revised signature vectors. It allows up to 100 Newton steps per signature and three per tumor per sweep. A row that uses its budget keeps its estimate and can be refined on the next sweep. Libretto then updates $\tau$ to the mean squared coordinate across both sets of vectors, subject to the floor.

The [small-coordinate adjustment](src/libretto/optimizer.py#L229-L255) considers moving nonzero entries with magnitude below $2^{-23}$ to the same sign at that magnitude. It accepts the changes together only if the calculated row gain is finite and nonnegative. Exact zeros stay zero. This safeguard concerns the fitted embeddings. Applying that floor to reported exposures would destroy evidence about absent components.

### What the convergence flag certifies

For a changed, accepted step $\Delta x$, Libretto [checks two quantities](src/libretto/optimizer.py#L303-L342). The sum of absolute coordinate changes and the largest absolute change in any affected log activity must each be at most $10^{-5}D$. A small change in a coordinate could otherwise produce a large change in the predicted activity when its partner vector is large. A zero direction or a trial step too small to change any stored coordinate can also end a row solve. If an initially tiny step has a slope that rounds to zero, Libretto can rescale the dot product to check its sign and test the affected log activities before accepting convergence. In a detailed fit, `row_steps` counts accepted steps in the **last sweep**, with signatures first and tumors second. The corresponding flags are in `row_converged`.

The outer loop monitors a different quantity. With $M=PA$, the [checked objective](src/libretto/optimizer.py#L353-L367) combines the Poisson log likelihood with the Gaussian densities of the vectors.

$$
\begin{aligned}
\mathcal L ={}& \sum_{f,n}\big[Z_{fn}\log M_{fn}-M_{fn}-\log\Gamma(1+Z_{fn})\big] \\
&-\frac{(K+N)D}{2}\log(2\pi\tau)
-\frac{\lVert U\rVert_F^2+\lVert V\rVert_F^2}{2\tau}.
\end{aligned}
$$

Here the squared Frobenius norm sums squared entries. The gamma function extends the [log-factorial term](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=26) to fractional counts. Dropping this constant leaves the optimum unchanged but can change **when fitting stops**, because the test divides the absolute change by the magnitude of the previous objective, bounded below by $2^{-23}$.

Libretto starts with the initial objective at zero offsets and checks every ten sweeps by default. A fit can report `converged=True` from sweep 2,000 onward if the relative change is below $10^{-8}$ and both vector passes converged in the latest sweep. The check uses the revised profiles, vectors and variance with the earlier $A$ from the tumor-total adjustment. This timing precludes assuming that the [published improvement argument](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=26) guarantees a monotonic sequence of these diagnostics. A small decrease can satisfy the test.

In an iterative fit, `initial_objective` gives the baseline and `last_checked_objective` scores the final iterate. When the cap falls between scheduled checks, Libretto still evaluates that final objective to compare competing starts. Only the scheduled checks test for convergence.

Two limitations require different checks.

- **A fit can reach the 20,000-sweep cap.** Libretto returns the last estimates and records whether they converged. A capped, unconverged fit can still enter the consensus, in which case discovery warns at that rank and indicates whether it was selected. Repeat with the same seed and a higher `max_iter` to assess the effect of the cap. A fatal numerical failure instead aborts discovery.
- **A small step can occur far from the optimum.** Nearly collinear vectors and a large variance can leave very weak curvature in some directions. Damping or backtracking can then yield small accepted changes while quite different parameter values give similar predictions. Convergence supplies no bound on parameter error. Repeat across seeds, match the profiles and compare the exposures in the tumors driving the biological claim. Changing the seed also changes bootstrap draws when resampling is enabled.

## From latent activity to reported exposure

Libretto has so far learned the profiles and activities together on one prepared matrix. A researcher asking how many of a tumor's observed mutations are compatible with each signature usually wants a result on the scale of the original sample. Libretto answers that question by solving a second problem for each tumor.

First it normalizes the final profile columns of $P$ so each sums to one, giving $W$. Then it holds $W$ fixed and finds the nonnegative vector $h$ that best reconstructs tumor $n$ by least squares.

$$
H_{\cdot n}=\underset{h\geq 0}{\mathrm{argmin}}
\lVert X_{\cdot n}-Wh\rVert_2^2.
$$

This [nonnegative least squares fit](src/libretto/optimizer.py#L513-L555), or NNLS, uses the original counts in discovery. The cohort has already shaped $W$, but NNLS imposes no requirement that signatures that co-occurred in the cohort appear together in this tumor. Contributions may be zero. They may be fractional. Their sum can differ from the observed tumor burden.

A numerical residue at zero can make a Gini coefficient appear defined. Libretto [checks support](docs/support.md) after the solver returns. For ordinary multi-profile fits it shares gradient and conditioning calculations across tumors, then checks uncertain cases individually. Remaining ambiguities trigger [exact arithmetic](src/libretto/numerics.py) on the supplied binary64 values. A variable fixed at its lower bound becomes exactly zero. A genuine positive contribution counts however small it is. A one-component fit or a batch containing any target that needs rescaling uses the scalar path throughout.

The optimality conditions are useful for checking a disputed fit. For $g=W^\top(Wh-x)$, each coefficient and each entry of $g$ must be nonnegative, with $h_jg_j=0$ for every component $j$. A positive coefficient can move up or down, so its gradient must vanish. A zero coefficient can only move up. A negative gradient there would show that allowing the component back in can improve the reconstruction. When multiple coefficient vectors give the same reconstruction, Libretto warns about alternative optimal supports it detects. It cannot rule out every alternative. Check whether the biological conclusion or a screening decision depends on how the signal is divided.

In the two-channel example, the updated profiles allow NNLS to report $(7,3)$ while the saved latent activities are $(5,5)$. Here the refit happens to recover the provisional allocation totals. There is no general equality. Try this with [one sweep in which the embeddings move](libretto-clean-room-specification.md#a-sweep-with-moving-embeddings). Read $Y$ down each column. The first tumor has counts $(1,8)$ and the second has $(9,1)$.

```python
import numpy as np
import libretto as li

Y = np.array([[1., 9.], [8., 1.]])
P0 = np.array([[7/8, 1/4], [1/8, 3/4]])
start = dict(P=P0, U=[[1.5], [0.5]], V=[[0.25], [-2.]])
fit = li.fit(Y, rank=2, embedding_dimension=1, seed=0, draws=start,
             max_iter=1, check_interval=1)
C = fit.A * (P0.T @ (Y / (P0 @ fit.A)))
for matrix in (fit.A, C, fit.H):
    print(matrix[:, 1].round(3))
print(fit.row_steps, fit.row_converged)
```

| Quantity for tumor 2 | Signature 1 | Signature 2 | Question answered |
|---|---:|---:|---|
| Latent activity $A$ | 1.192 | 8.808 | How much activity does the model expect after adjusting the tumor total? |
| Allocated count $C$ | 2.915 | 7.085 | How do the starting profiles and activities divide the observed spectrum? |
| Reported exposure $H$ | 11.322 | 0 | Which mixture of the updated profiles fits this tumor best by least squares? |

The first two rows both sum to ten by construction. The third minimizes discrepancies across channels. The first updated profile assigns about 72% of its mass to channel one, the second only 45%. The tumor puts 90% there, a proportion no nonnegative mixture of these profiles can reach. The closest projection uses only the first profile, predicting about $(8.17,3.15)$ counts.

For fractions of the fitted mixture, divide by the sum of fitted contributions when it is positive. Using the observed count of ten as the denominator here would give a share above 100% for signature 1. The row step counts are 5, 4, 3 and 3. The last row is still unconverged. This controlled single sweep demonstrates the difference between the three quantities. It gives no basis for judging the final biological solution.

A prevalence analysis based on positive $H$ would call the second signature absent even though its latent activity is positive. A defensible presence rule needs evidence about detection at the mutation burdens in the study.

### Why several measures of fit appear in the output

For observed counts $x$ and predictions $y$, Libretto uses generalized Kullback–Leibler divergence to score reconstructions. It sums the following expression over channels in a tumor.

$$
D_{\mathrm{KL}}(x\Vert y)=\sum_f
\left[x_f\log\frac{x_f}{y_f}-x_f+y_f\right].
$$

A channel with zero observations contributes $y_f$. For a positive observation close to its prediction, the term is approximately $(x_f-y_f)^2/(2y_f)$. A discrepancy of two mutations can therefore matter much more in a channel expected to contain three mutations than in one expected to contain 300. Squared error gives those two discrepancies equal weight. The [scoring code](src/libretto/optimizer.py#L481-L510) uses a series expansion near equality to avoid losing precision when subtracting nearly equal numbers.

| Stage | Data and prediction | Role |
|---|---|---|
| Stop a replicate | Floored $Z$ and $PA$, with the Gaussian terms | Monitor the relative change in $\mathcal L$. |
| Diagnose the internal fit | Prepared $Y$ before flooring and $PA$ | Record total KL as `internal_error`. |
| Estimate contributions | Original $X$ and $WH$ | Minimize squared error separately for each tumor. |
| Compare replicates | Original $X$ and the resulting $WH$ | Filter on the pre-restart sum of per-tumor KL errors, `screen_error`. The winner's sum is `total_error`. |
| Select a rank | Observations and predicted counts in held-out channels | Minimize mean Poisson deviance across tumors. |
| Match and refit | A profile or normalized tumor spectrum and a mixture of references | Minimize forward KL plus a penalty per active reference. |

After combining replicate profiles, Libretto performs NNLS again with the consensus profiles. Averaging the earlier exposure matrices would generally give a different result. These distinctions explain how a fit that has converged numerically can receive a poor reconstruction score, and how a fit that ran out of iterations can survive the filter.

## How Libretto chooses the number of signatures

[Discovery](src/libretto/discovery.py) tests ranks 1 through 20 by default, capped at the number of tumors, with 160 bootstrap draws at each rank. Rank $K$ counts **de novo profiles**. A discovered profile can match several catalog signatures, several profiles can point to the same reference and each tumor can use just part of the resulting panel.

### Which fits and profiles count?

For $K>1$, Libretto prepares each draw once and fits it from four starts by default. The highest objective at the final iterate wins. An exact tie goes to the earlier start. This comparison uses the fitted Cornet model, including its embedding prior. Two fits that score similarly there can give different NNLS reconstructions of the original counts.

At $K=1$ in discovery, [Libretto pools](src/libretto/discovery.py) each channel across the prepared, floored counts. It normalizes the pooled spectrum, applies the same floor to the probabilities and normalizes again for $W$. This takes zero optimization sweeps and skips all starts and restarts. An isolated `fit` still runs the iterative optimizer at any rank.

At rank $K$, let $e_r$ be the total original-scale KL error for the initial winner of replicate $r$, before restarts. The [median absolute deviation (MAD) filter](src/libretto/selection.py) computes the median $m$ and, with the default multiplier of 5, retains fits satisfying

$$
e_r-m\le 5\cdot\mathrm{median}_s |e_s-m|.
$$

This discards unusually poor reconstructions. At least half of the replicates survive. With a median absolute deviation of zero, all fits at or below the median remain. The code subtracts the median before comparing the two sides. A displayed, rounded cutoff may fail to reproduce a decision near equality. See [why the order matters](docs/numerics.md#conformance-checklist).

Use `filter_multiplier` to set a nonnegative multiplier. A run with only one replicate keeps it automatically.

### Why choose medoids twice?

A medoid is a real fitted decomposition. To measure the distance between two fits at the same rank, find the one-to-one pairing of profiles that minimizes the sum of cosine distances, then divide by $K$. This Hungarian matching removes arbitrary component order. The medoid of a group has the smallest total distance to the other fits in that group. The earliest replicate wins a tie.

**First, choose starting points for another attempt.** [Ward clustering](src/libretto/selection.py) groups whole decompositions after the error filter. Libretto follows the tree from the root towards finer groups. By default it scores splits giving two through four eligible groups (`max_medoids=4`) by their mean silhouette across included replicates, using the original matched distances. A silhouette measures separation from the nearest competing group on a scale from −1 to 1. Values near one indicate good separation. A group needs at least 10% of all survivors. The highest mean of at least 0.50 wins, with fewer groups preferred at a tie. If no split qualifies, Libretto uses the overall medoid.

Suppose 43 replicates survive. The tree peels off three distant singletons before splitting the remaining 40 into two groups of 20. Each singleton is below 10% of 43. Libretto skips those branches and continues to the two groups of 20. If their separation qualifies, both medoids are tried on **all 43 draws**, including the three outliers. See the [split rules](libretto-clean-room-specification.md#restart-medoids) for the case where neither child is large enough.

For each survivor, restart the optimizer on that replicate's own prepared counts from each medoid's profiles and embeddings. The original best start competes alongside these attempts. It wins an exact tie. All sources stay fixed during this stage. The filter runs once, so even a change in reconstruction error leaves the membership unchanged. Set `max_medoids=0` to skip this step or `max_medoids=1` to try just the overall medoid.

**Second, align the final winners.** Libretto chooses a fresh overall medoid across the winning decompositions. This anchor can differ from every restart source. Each winner contributes one profile per group via direct Hungarian matching to the anchor. Within each group Libretto computes an equally weighted arithmetic mean and normalizes it to unit sum. It preserves a singleton or an exactly repeated profile as supplied. The full set of survivors yields one consensus per rank.

**Order matters at ties.** In [one-to-one matching](src/libretto/selection.py), the anchor supplies the rows. Among assignments with exactly equal minimum cost, the earliest sequence of column indices wins in row order. The first retained fit determines the aligned group order. It need not be the anchor.

**Support counts profiles.** Every group has one profile from each retained fit. High support alone tells us little about the agreement among those profiles or the prevalence of a signature across tumors.

### Can an exact reconstruction be unstable?

Yes. Consider three retained fits at rank two. For simplicity, take their profile pairs to be $(x,y)$, $(x,z)$ and $(z,x)$, where $x=(1,0)$, $y=(0,1)$ and $z=(0.8,0.2)$. One-to-one matching groups the three copies of $x$ together. The other group contains $y$ and both copies of $z$. Its members can disagree even when the consensus reconstructs the tumors perfectly.

The consensus columns are $x$ and $(8,7)/15$. For example, these reconstruct tumors with counts $(8,2)$, $(7,3)$ and $(6,4)$ exactly. For a tumor $(a,b)$ the exposures are $a-8b/7$ and $15b/7$, both nonnegative in each case.

A **silhouette** compares a profile's mean distance to the other members of its own group, $d_{\mathrm{in}}$, with its smallest mean distance to another group, $d_{\mathrm{out}}$. The score is $(d_{\mathrm{out}}-d_{\mathrm{in}})/\max(d_{\mathrm{in}},d_{\mathrm{out}})$. A value near one means good separation. A negative value means another group is closer on average. An ordinary singleton group gets zero, as does a profile for which both distances are zero.

| How the same six profiles are summarized | Result |
|---|---:|
| Supports of the two groups | 3 and 3 |
| Group silhouettes | 1 and −0.533 |
| Mean across profiles or groups | 0.233 |

The [profile diagnostics](src/libretto/selection.py) show that the first group is well separated while the second group’s members are, on average, closer to another group. The pooled and unweighted means agree because every group receives one profile from each retained replicate. Inspect the weakest silhouette alongside the fraction retained. Neither changes the channel prediction score.

At rank one, or with only one retained fit, Libretto assigns silhouettes of one by convention. A single fit cannot establish repeatability. Libretto warns when any candidate in a multi-rank search has only one retained fit.

### Which rank predicts the other channels?

Libretto matches the **full consensus** at every rank. Then it asks which resulting panel best predicts the mutations in one half of the channels from the counts in the other half. All surviving replicates contribute together, with no subdivision into blocks. The stability diagnostics above remain available without excluding any rank.

**What changes between stages?** [Matching, prediction and refitting](src/libretto/_kl.py) share a solver for mixtures of catalog references. With several candidates, 30 expectation–maximization (EM) steps give starting weights for constrained Newton refinement. The solver sets starting weights below 0.01 to zero, but any allowed reference can re-enter. One candidate has weight one. The solver checks an objective gap of at most $10^{-8}$ nats per unit of target mass. This calculation is separate from both the Newton updates of Cornet’s embedding vectors and the least squares fit of $H$.

**Build a panel.** Let $C$ denote the catalog in this section. Normalize each column and match each consensus profile $p$ to a sparse mixture $Cw$ by minimizing

$$
D_{\rm KL}(p\Vert Cw)+\lambda\,\#\{j:w_j>0\},
\qquad w_j\ge 0,\quad \sum_j w_j=1.
$$

At the default matching penalty $\lambda=0.01$, adding one active reference has to save about 0.01 nats of KL per unit of target mass to justify its cost. The [solver](src/libretto/_kl.py) searches subsets with bounds on the achievable score. A reference can enter a mixture jointly with others even when adding it alone would help little.

For SBS96, a [single cleanup pass](libretto-clean-room-specification.md#sparse-kl-matching-and-refitting) removes weak, diffuse contributions and re-estimates the surviving mixture without a sparsity penalty. Cleanup defaults to on for 96 channels unless a different channel system is declared. If the remaining references cannot cover a profile, Libretto flags the unresolved match and leaves its column in `match.B` at zero. The union of positive references across profiles must be nonempty. The prediction step uses the catalog columns themselves. Their weights in a particular profile do not constrain the next fit.

**Prepare the prediction task.** Order the aligned counts and catalog together for scoring. For the complete SBS96 label set, use substitution class first, then left and right neighbors in A, C, G, T order. For other named channels, sort integers numerically before strings in lexicographic order. Unnamed channels retain their positions. At a fixed panel and channel seed, the same named channels are held out even if the input rows move. Discovery draws still use the original row order, so the learned panels themselves can change.

**Predict the other half.** Divide every catalog column by its sum over all channels, including columns already close to unit mass. For SBS96, randomly divide the 96 rows into two halves of 48. For each tumor estimate temporary nonnegative exposures on the first half only. Use the same reference profiles and those exposures to predict counts on the other half. For example, if a reference assigns 60% of its mass to the training channels, 60 training counts could imply 100 total mutations and 40 counts on the held-out channels. Using training fractions alone would lose that scale.

The [prediction code](src/libretto/_prediction.py) holds the panel fixed and sets $\lambda=0$. For a tumor with $t$ training counts, divide each reference $j$ by its training mass $s_j$ on those channels and fit the observed training fractions. If the fitted weight is $w_j$, the corresponding full exposure is $t w_j / s_j$. References with no training mass and specimens with no training counts receive zero exposure in that direction.

Libretto scores the predicted half by Poisson deviance, twice the generalized KL divergence of observed counts from predictions. It floors predicted counts at $10^{-9}$ for scoring. This floor applies only to held-out predictions. A positive training count in a channel unsupported by the entire panel makes the fit infeasible. Then it swaps halves. Each channel contributes one held-out prediction per partition. Libretto averages the paired losses over 100 partitions shared by all ranks (`channel_seed=0`), giving one loss per tumor and rank.

**Choose the minimum.** Sum the losses across tumors. The lowest total wins, with the smaller $K$ winning exact ties. There is no one-standard-error allowance. Two ranks yielding the same panel get exactly the same prediction score. Larger panels can predict worse when the extra profiles fit fluctuations in the training channels. Since discovery and matching used every channel, this tests prediction **conditional on a learned panel**. An independent validation cohort would answer a broader question.

**Estimate named exposures.** [Refitting](src/libretto/catalog.py) returns to every original channel of each tumor, restricts the catalog to the winning panel and solves the sparse KL problem with a default penalty of $\lambda=0.001$ on the normalized tumor spectrum. Multiplying `refit.fractions` by each tumor’s observed burden gives `refit.E` in full catalog order, with zeros outside the panel. Neither the training-half exposures nor the de novo NNLS coefficients enter this calculation. No background cleanup runs during refitting.

## How to compare two discoveries

Suppose two runs give similar reconstruction errors. To decide whether a biological conclusion holds up, compare the profiles and the contributions in the tumors of interest. Repeat across seeds to assess run-to-run variation, or vary one setting while keeping the seed and all other settings fixed to investigate that choice.

First match the columns of the two profile matrices by minimizing the total cosine distance over all one-to-one assignments. Apply the same permutation to the rows of the second exposure matrix. Otherwise, swapping two signature labels could produce a large apparent change in the exposures of every patient.

For the aligned matrices, the percentage change is $100\lVert H_2-H_1\rVert_F/\lVert H_1\rVert_F$. Squaring and adding the entries gives high-count tumors considerable influence. Inspect the individual changes as well. A rare signature shifting in just a few tumors may barely affect the percentage.

The following example uses two [discovery records](src/libretto/discovery.py) from the same four tumors. It checks their input fingerprints and axes, then uses Libretto's own tie-breaking [assignment solver](src/libretto/selection.py) to pair equally ranked solutions. Each record stores matrix labels separately from the numerical arrays.

```python
import numpy as np
import libretto as li
from scipy.spatial.distance import cdist

def compare_discoveries(first, second):
    if first.rank != second.rank:
        raise ValueError("Inspect possible splits or mergers before comparing exposures.")
    if (first.diagnostics.X_id != second.diagnostics.X_id
            or first.channels != second.channels
            or first.specimens != second.specimens
            or first.positions != second.positions):
        raise ValueError("Use the same counts, channel order and specimen order.")
    cost = cdist(first.W.T, second.W.T, metric="cosine")
    order = li.assignment(cost)
    matches = [(first.components[i], second.components[j], cost[i, j])
               for i, j in enumerate(order)]
    return matches, second.H[order] - first.H

X = li.Matrix([[8, 4, 3, 5], [2, 6, 7, 5]], cols=["A", "B", "C", "D"])
C = [[.8, .2], [.2, .8]]
options = dict(min_rank=2, max_rank=2, replicates=4, starts=1, max_medoids=0, max_iter=40)
first = li.discover(X, catalog=C, seed=1, **options)
second = li.discover(X, catalog=C, seed=2, **options)
matches, delta = compare_discoveries(first, second)
print(matches)
print(first.specimens, delta.round(3))
print(first.total_error, second.total_error)
```

The low cap makes this a demonstration of alignment. Both runs finish before the default minimum of 2,000 sweeps for convergence. In the reference environment, the first column matched the second column of the other run. The largest absolute change in a fitted contribution was about 0.28 mutations, even though both total reconstruction errors were below $10^{-25}$. In `delta` a positive entry means a higher estimate in the second analysis, in the original units and the first run's component order.

Check channel definitions and units as well as identity. The assignment algorithm always pairs the profiles when ranks agree, even when the closest available match is poor. Inspect the peaks that distinguish candidate matches. If two plausible assignments have nearly equal costs, a conclusion about a particular component can depend on the matching itself. If the ranks differ, examine whether a signature has split into two or several profiles have merged.

If exposures change substantially while reconstructed spectra barely move, check whether two [similar profiles](#two-different-reasons-for-ambiguity) exchange contributions in the same tumors. Their combined contribution may be more stable than either estimate alone.

## What determines runtime and memory?

### The cost of a larger model

A rank-six fit of 120 tumors that takes 4,560 sweeps visits $(120+6)\times4{,}560=574{,}560$ vector subproblems. Each visit may need several Newton steps. This is why a small improvement in a short inner loop can matter more than a large improvement in a calculation done once per cohort.

| Operation | Leading cost | What makes it grow |
|---|---|---|
| Predict counts, compute allocation totals and update profiles | $O(FKN)$ per sweep | More channels, tumors or signatures |
| Form the curvature matrix for one vector | $O(mD^2)$ per Newton step | A signature faces $m=N$ tumors. A tumor faces $m=K$ signatures. |
| Factor the curvature matrix | $O(D^3)$ per factorization and $O(D^2)$ storage | Increasing `embedding_dimension` makes each solve more expensive. Damping may require another factorization. |
| Compare $M_{\mathrm{pool}}$ retained profiles | $O(FM_{\mathrm{pool}}^2)$ distance work and $O(M_{\mathrm{pool}}^2)$ distance storage per population | More retained fits or higher rank means more profile pairs. |
| Compare $R_K$ surviving decompositions | $R_K(R_K-1)/2$ pairs of fits | Each comparison solves a one-to-one assignment of $K$ columns. |
| Score a distinct catalog panel | Up to $2 \times 100 \times N$ training fits per discovery pass | Each split uses both directions. Ranks with the same panel share the cached score. |

These costs refer to different levels of the calculation. Increasing $K$ also increases $D$ under the default settings. Doubling $D$ roughly quadruples storage for a curvature matrix and increases the work of its factorization about eightfold. The running time of a complete analysis also depends on the number of steps accepted, how many fits reach the sweep cap, the number of candidate ranks, and how many profiles survive filtering.

At rank 20, retaining all 160 default replicates gives 3,200 profiles and 5,118,400 unordered profile pairs. Medoid selection compares 12,720 pairs of whole fits. Libretto performs this calculation on the initial winners for restarts and again on the final winners for alignment.

**Stored results also matter.** Suppose a pass tests $L$ ranks whose sum is $S$, with $R_0$ replicates per rank. The consensus profiles and exposures occupy $8(F+N)S$ bytes in binary64. Per-tumor consensus errors and channel losses add $16LN$ bytes. At 96 channels, 10,000 tumors, ranks 1–20 and 40 replicates per rank, those arrays occupy about 19 MiB. Ordinary replicate diagnostics store scalar errors. Detailed fits also keep both error vectors, adding $16R_0LN$ bytes (about 122 MiB here).

During discovery Libretto holds the winning profiles and the embeddings needed to seed restarts. It can reproduce a bootstrap from its stream instead of storing one count matrix per replicate. Only the final profiles are needed for grouping. With `detail=True`, Libretto keeps each replicate’s winning fit, including winners excluded by filtering. Just the extra $P,A,W,H$ matrices add $16R_0(F+N)S$ bytes, about 1,294 MiB in this example. Peak memory also includes active fits, queued results, trees and, for a cleaned cohort, the initial discovery.

### What the optimizations preserve

The [historical performance measurements](docs/performance.md) describe single-start runs without medoid restarts on macOS arm64 with Python 3.12.2, NumPy 2.5.5, SciPy 1.18.1 and Numba 0.68.1. The [benchmark](benchmarks/benchmark.py) separates compilation from repeated calls. The [profiler](benchmarks/profile_discovery.py) times optimization, projection, matching, prediction and refitting.

| Choice | What stays the same | Measured effect or cost |
|---|---|---|
| Prepare bootstrap probabilities once per pass and reuse matrix and row buffers inside each fit | Replicates draw independently. Workers have private scratch space. | Reusing workspaces reduced Numba allocation events for 100 sweeps from 2,646 to 26 at 32 tumors and rank 2, 128 and rank 4, and 250 and rank 12. |
| [Accumulate curvature terms in pairs](src/libretto/optimizer.py#L265-L303) and combine Cholesky factorization with forward substitution | Contributions enter in observation order, including an odd last term. One solver covers every dimension and retains damping, backtracking and the relative objective test. | In the 128-tumor benchmark with 1,000 mutations per tumor and one worker, eight optimizations took 98.5 ms in total. |
| [Check exposure support in batches](docs/support.md) | Each tumor gets its own NNLS fit. Ambiguous signs still receive individual checks and exact refinement when necessary. | The eight replicate projections and the consensus projection took 8.9 ms in total. All 1,152 solves passed the batch checks. |

The timings for whole phases include all their operations. They cannot isolate the contribution of any one change. Allocation counts measure events, while peak memory also depends on the size and lifetime of each array.

**Compilation and replay.** Numba can reuse compiled kernels on disk. Editing a helper in another file can leave a cached caller stale. Libretto keeps compiled helpers and constants with their callers or passes values explicitly. The [cache test](tests/test_numba_cache.py) checks direct imported dependencies. Indirect dependencies can escape that check. Start with a fresh cache when comparing builds.

### Scheduling independent fits without changing the experiment

Libretto records an unsigned 64-bit discovery seed, either supplied by the caller or drawn uniformly when omitted. Zero is valid. Each pass starts from that same integer. The run records software versions and the generator and sampling conventions needed to interpret a replay. Removing a tumor can change the correspondence between draws and surviving columns, even with the same seed.

To reproduce a discovery with a different number of workers, each fit must receive the same random draws. The order in which workers finish must also leave grouping and rank selection unchanged.

- **Fits.** Each rank $K$ and zero-based replicate $r$ has its own PCG64 stream derived from the seed with spawn key $(0,K,r)$. Bootstrap sampling and the first initialization share that stream. Each additional start $s=1,2,\ldots$ uses $(2,K,r,s)$. Restart sources are fixed before any survivor is retried. Changing the order of channel draws can therefore change the starting factors. Supplying the same seed to two implementations cannot guarantee the same experiment.
- **Ranks.** With one worker, the calling thread runs fits in order. With multiple workers, [one thread pool](src/libretto/discovery.py) can run the current and following rank together. The coordinator consumes results and failures in rank and replicate order. Some later work can therefore start before an earlier failure is observed. Shutdown cancels queued tasks and waits for running tasks. Libretto limits BLAS to one thread during discovery.
- **Channel partitions.** A separate PCG64 generator starts at `channel_seed`. Each pass uses 100 successive permutations from this stream. Keeping the channel seed fixed when changing the discovery seed holds the channel splits constant.

The [scheduling tests](tests/test_scheduling.py) check agreement across worker counts, how far one rank can run ahead and the order of failures. Exact replay also depends on the numerical environment and on any supplied draws.

When planning a study, consider which time savings affect the conclusions you can draw. Narrowing the rank range can exclude a plausible solution. Fewer replicates give less evidence about recurrence. Lowering $D$ restricts the covariance model.

## From a profile to a biological claim

### A signature name is a hypothesis

A label such as `0` identifies a column in one solution. It has no inherent relationship to COSMIC SBS1. The [MuSiCal paper describes catalog matching and sparse refitting](https://pmc.ncbi.nlm.nih.gov/articles/PMC10937379/#Sec15). Matching asks whether a de novo profile resembles a known signature or a mixture of them. Refitting restricts the candidate profiles and estimates their contributions to each tumor. Changing which profiles are allowed to contribute can change estimated exposures and prevalence even when discovery is identical.

Libretto can do both operations directly. For a two-channel example, fix rank one and give each channel its own pure reference. Each tumor has 40 mutations.

```python
import libretto as li

X = li.Matrix([[30, 25, 15], [10, 15, 25]], rows=["a", "b"], cols=["S1", "S2", "S3"])
C = li.Matrix([[1, 0], [0, 1]], rows=["a", "b"], cols=["A", "B"])
run = li.discover(X, catalog=C, seed=17, max_rank=1, replicates=2)
print(run.rank, run.match.panel)
print(run.match.B)
print(run.refit.E)
print(run.selection.channel_deviance)

# Repeat both stages separately, preserving the channel names.
W = li.Matrix(run.W, rows=run.channels)
matched = li.match(W, C)
refitted = li.refit(X, C, panel=matched.panel)
```

The single learned profile needs both `A` and `B`. Multiplying its two matching weights by each tumor's single de novo exposure would force the same proportions on every tumor. Refitting the counts recovers the individual spectra, with 30, 25 and 15 counts for `A`. This perfect reconstruction follows from the chosen identity catalog. It adds no evidence that the tumors contain two distinct processes.

The same panel predicts held-out channels poorly. In each direction the only reference that could explain the held-out channel has no mass on the training channel. Its temporary exposure is therefore zero, even though its full-data refit is positive. Here the mean held-out deviance is about 1,823 per tumor despite perfect reconstruction on all channels.

The array `run.W` alone has no labels. Supplying `run.channels` lets `li.match` check that the learned profiles and catalog use the same channel names in the same order.

Record the catalog version, channel definitions, opportunity corrections, penalties and panel rules. Discovery uses `match_penalty` and `refit_penalty`. The standalone functions each take `penalty`. The workflow requires no simulation-based calibration.

The [SBS88 example in Figure 2i–l of the Cornet preprint](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=7) illustrates the value of evidence beyond cosine similarity. The authors found an SBS88-like profile in oral and oropharyngeal cancers. They examined the tumor with the greatest inferred activity and saw characteristic substitutions at the central T in ATA, ATT and TTT contexts. They also found single-T deletions in T runs, consistent with ID18. Those deletions came from a mutation class absent from the substitution matrix used to learn the profile.

[Experiments exposing human intestinal organoids to colibactin-producing bacteria](https://www.nature.com/articles/s41586-020-2080-8) give a biological basis for linking the two patterns. The evidence extends beyond a match to one learned vector. A profile match by itself cannot identify an organism or reconstruct an individual patient's exposure history.

### When a clinical association depends on a split

In the [bladder cancer analysis in Figure 5 of the preprint](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=11), the authors described two co-occurring components related to SBS92. One was enriched for T>C substitutions, the other for C>T substitutions. After accounting for age, sex and total mutation burden, they reported an association between the T>C-rich component, BLCA-SBS92a, and *ERCC2* mutation status. They did not observe a comparable association for BLCA-SBS92b.

Combining these components could dilute a relationship specific to one component. Conversely, when the same mutations can be assigned nearly equally well to either component, an apparent association can depend on the fitted split. In a comparable study, examine the following evidence together.

1. **Look at the patients driving the effect.** Inspect their original spectra, especially the channels that distinguish the two profiles. Check the residuals $X-WH$ at those channels and whether a small number of high-burden tumors dominate the result.
2. **Re-estimate the split.** Match profiles across seeds and defensible preparation settings. Compare the per-tumor change in each contribution and their sum. Include neighboring ranks where a split or merger is plausible.
3. **Repeat the downstream analysis.** With the cohort and adjustment variables held fixed, compare the association estimates for each component and the sum across the alternative fits. A reproducible association with the combined burden supports a narrower conclusion than evidence that one specific component carries the association.

### Where to find the evidence in a Libretto run

Let `run` be the result of `li.discover(X, catalog=C)`. For a cohort result, examine `result.initial` and, when available, `result.cleaned` separately. The field `result.final` points to the cleaned pass if it exists and otherwise to the initial pass. Find the record for candidate $k$ with `rank = next(r for r in run.ranks if r.rank == k)`.

| Question | [Evidence to examine](src/libretto/discovery.py) | Interpretation |
|---|---|---|
| Which tumors were included? | `run.positions`, `run.specimens`, `run.diagnostics.burdens`, `run.settings.bootstrap` | Original positions persist after screening. Compare burdens to the input counts before interpreting small fitted contributions. |
| Why did a tumor disappear? | `result.diagnostics.screen.evidence`, `result.proposed`, `result.removed`, `result.diagnostics.screen.outcome` | Inspect each component's tests and stopping reason. A proposal can leave the cohort unchanged if too few tumors would remain. |
| Is a contribution credible? | `run.W`, `run.H`, `run.sample_errors`, `run.warnings` | Compare the prediction with the observed spectrum channel by channel. Check the residuals, the total and warnings about convergence. |
| Does a weak profile recur? | `rank.supports`, `rank.silhouettes`, `rank.groups`, `rank.filter_evidence`, `rank.retained` | Pooled index `i` belongs to replicate `rank.retained[i // rank.rank]` and component `i % rank.rank`. Use silhouettes to assess agreement within the group. |
| How many fits converged? | `rank.converged`, `rank.retained_converged`, `rank.replicates` | The counts cover one winner per replicate and the retained subset, respectively. Rank one records zero sweeps. Individual records show iterations, errors, convergence and warnings. Full `rank.fits` require `detail=True`. |
| Did restarts change this fit? | `rank.restart_medoids` and `rank.replicates[i]` | Compare `start_objectives` and `restart_objectives`. A winning restart has a source ID in `restart_from`. Compare `screen_error` and `total_error` separately. |
| How did a catalog affect rank? | `rank.panel`, `rank.channel_loss`, `run.selection.channel_deviance`, `run.diagnostics.methods.prediction` | Each rank's per-tumor losses give the reported mean. Check how many ranks produced the same panel. |
| What contributed to a named exposure? | `run.match.raw_B`, `run.match.B`, `run.refit.fractions`, `run.refit.E` | Compare the profile mixtures before and after cleanup. Inspect the tumor's own sparsity and the allocation of its observed burden. |
| Why did searches select different ranks? | `run.diagnostics.X_id`, `run.diagnostics.producer`, `run.seed`, `run.settings`, `run.selection` | Compare the inputs and environment, then retained fits, consensus profiles, panel membership and channel losses. |

The [README](README.md#quick-start) includes a short catalog example from the checkout. Use an unused output directory.

```sh
libretto cohort --counts examples/counts.tsv --catalog examples/catalog.tsv \
    --settings examples/short.json --max-rank 2 \
    --seed 17 --workers 2 --output-dir analysis
```

`li.load("analysis")` restores the complete cohort record. In Python, `li.save(result, "another-directory")` writes the same [bundle format](docs/files.md). Keep the original counts, catalog, settings and any supplied draws. The record `run.diagnostics.supplied` lists declarations for those draws. Reproducing them requires the actual values. The experiment identifier in `run.diagnostics.history.experiment_id` links the passes of one cohort.

Use [`check = li.verify(X, discovery=run)`](src/libretto/verification.py) to check one discovery against its input. When checking one pass of a two-pass cohort, specify `pass_name="initial"` or `pass_name="cleaned"`. A value of `"full"` in `check.scope` means the original matrix was checked. A value of `"selected"` means the supplied counts identified only the cleaned population.

To check the entire cohort, use `checks = li.verify_cohort(X, discovery=result)` with the original count matrix. Inspect `checks.initial` and, when present, `checks.cleaned` for each pass’s scope and warnings. Verification checks recorded decisions and the identities of the counts, profiles and de novo exposures. Recomputing named exposures also requires the original catalog. A valid fingerprint cannot establish how the mutations were called.

For a publication, report how the cohort was defined, the mutation classes and callable territory, the distribution of observed burdens, preparation and scaling, ranks and replicates, convergence and retention, and the source of the exposures used downstream. Specify whether they were internal activities, contributions fitted to de novo signatures, or catalog refits. The distinction determines which quantity another group should try to reproduce.

## What the evidence establishes

The [optimizer tests](tests/test_optimizer.py) check individual sweeps and stopping decisions. The [medoid tests](tests/test_medoid.py) and [prediction tests](tests/test_prediction.py) check alignment and rank choices. The [discovery tests](tests/test_discovery.py) cover preparation and screening across the workflow. The [developer guide](docs/development.md) covers running the checks against a local checkout.

The [numerical checks](docs/numerics.md) explain where a small arithmetic discrepancy might change an interpretation. In particular, the [exposure tests](tests/test_exposure_signs.py) check which components have positive support and the [verification tests](tests/test_verification.py) check that records and observations agree.

These checks establish how Libretto behaves on specific inputs. Biological interpretation still depends on the individual tumors' spectra and on independent evidence.

### Primary methods papers

- Jin H, Gulhan DC, Geiger B, Ben-Isvy D, Geng D, Ljungström V and Park PJ. [*Accurate and sensitive mutational signature analysis with MuSiCal*](https://doi.org/10.1038/s41588-024-01659-0). *Nature Genetics* **56**, 541–552 (2024).
- Jin H, Geiger B, Glodzik D, Gulhan DC and Park PJ. [*Correlation-aware discovery of co-occurring mutational signatures in cancer*](https://doi.org/10.64898/2026.09.14.751548). *bioRxiv* preprint, version 1, 21 September 2026.
