# Libretto — de novo discovery and catalog exposures

**Mathematical and functional specification for independent implementation**

For a first analysis, see the [README](README.md). The [advanced guide](docs/advanced.md) covers analysis choices and the [developer guide](docs/development.md) covers the implementation and tests.

[Catalog workflow](#sparse-kl-matching-and-refitting) · [Cohort screening](#9-cohort-discovery) · [Diagnostics](#diagnostic-outputs) · [Two-pass example](#a-complete-two-pass-experiment)

A mutation spectrum records how often different types of mutation appear in one specimen. De novo discovery estimates the probability profiles of recurring mutational processes from many such spectra, together with the contribution of each process to each specimen.

Libretto includes an independent, from-scratch reimplementation of the [Cornet fitting algorithm](#scientific-context) to learn which processes tend to occur together. It uses medoid restarts and one-to-one profile alignment to obtain a consensus at each candidate rank. It matches each consensus to the catalog by sparse KL, selects the rank by channel prediction and refits named signatures on each specimen.

Three sets of contributions appear in this calculation. Cornet estimates latent contributions $A$ on prepared data. [Nonnegative least squares](#estimating-contributions-on-the-original-count-scale) (NNLS) projects the original counts onto the de novo profiles, yielding $H$ for reconstruction and cohort screening. The [catalog solver](#sparse-kl-matching-and-refitting) estimates named contributions on the selected panel. Its EM and Newton updates solve a different optimization problem from the [embedding updates](#4-embedding-optimization).

Sections 1–8 describe a single discovery experiment. Fixing the number of signatures gives an experiment at one rank with the same replicate fitting, filtering and consensus procedure. [Section 9](#9-cohort-discovery) describes optional cohort screening and a second experiment restricted to the surviving samples.

[Section 10](#10-numerical-and-implementation-considerations) describes optional computational shortcuts. [Section 11](#11-diagnostics-and-interpretation) explains the evidence behind each decision and how to interpret it. The [worked experiment](#a-complete-fixed-rank-experiment) uses supplied draws so its answers can be checked independently of the random number generator.

The equations and decision rules define the scientific method. Independent implementations preserve the sampling laws and, given identical draws, the numerical results and decisions away from ties. [Exact seeded replay](#reference-reproducibility) additionally depends on the generator, draw order, arithmetic conventions and numerical environment.

**Contents**

- [1. Inputs and settings](#1-inputs-and-settings) · [2. Model and initialization](#2-model-and-initialization) · [3. Fitting one replicate](#3-fitting-one-replicate) · [4. Embedding optimization](#4-embedding-optimization)
- [5. Exposures and filtering](#5-exposures-and-filtering) · [6. Consensus](#6-consensus) · [7. Rank selection](#7-rank-selection) · [8. Results and failure conditions](#8-results-and-failure-conditions)
- [9. Cohort discovery](#9-cohort-discovery) · [10. Numerical and implementation considerations](#10-numerical-and-implementation-considerations) · [11. Diagnostics and interpretation](#11-diagnostics-and-interpretation)
- [Effective settings](#effective-discovery-settings) · [Matrix identity](#matrix-identity) · [Two-pass verification](#a-complete-two-pass-experiment) · [Reference reproducibility](#reference-reproducibility)
- [One optimization sweep](#a-sweep-with-moving-embeddings) · [Exposure boundaries](#exposure-support-and-screening) · [Tied distances](#ties-in-grouping-and-alignment)

## 1. Inputs and settings

The input $X$ is an $F\times N$ matrix of mutation counts. Each row represents a channel, such as a substitution in a particular sequence context. Each column represents a sample. The matrix retains its two axes even for a single sample. Discovery also requires a [reference catalog](#sparse-kl-matching-and-refitting) in the same channel order. Each reference must have positive total mass. The references together must cover every channel because fitted profiles have a positive floor. Held-out prediction requires $F\geq2$.

Discovery requires a nonempty matrix with finite nonnegative entries and at least one positive entry. Fractional counts are admissible. Zero records an observed channel with no mutations. Missing or masked observations invalidate the input and are detected before any conversion can expose a hidden value or replace it with zero. A matrix with support for masking but no masked entries remains admissible.

The original counts remain unchanged. For each sample with integer counts, sum and retain its burden exactly, checking for overflow before any conversion for fitting. For example, $2^{53}$ and 1 are each exactly representable in binary64 but their sum rounds down by one in that precision. Resampling this column requires exactly $2^{53}+1$ trials. An unsupported trial count invalidates the experiment before any draws.

Fractional totals, probabilities, normalization and fitting use binary64 arithmetic. Individual integer counts must convert exactly. All totals used in a calculation must be finite. Bootstrapping and cohort screening each require a strictly positive observed total for every sample. Each rounded bootstrap trial count must be less than $2^{63}$ and at least one sample must have a positive trial count.

### Specimen identities and discovery settings

Channel and specimen identifiers are unique within their respective axes. Explicit identifiers are nonempty strings or integers, with their types and order preserved. Missing, boolean or duplicate labels invalidate the input before fitting. An unnamed axis acquires its original zero-based positions as identifiers once, before screening or subsetting. Discovery requires original specimen positions in strictly increasing order when supplied. Matrices, exposures, errors and diagnostics carry the same identities throughout. A component identifier is local to a particular fit or consensus. Reusing its label at another rank or in a second pass carries no implication of biological correspondence.

An experiment resolves the settings below once. Both single-pass and cohort discovery make their scientific defaults available and report the [effective settings](#effective-discovery-settings), including disabled options. A switch has two states and cannot substitute for a numeric setting. The number of workers is a positive integer, one by default. The same [seed rules](#reproducible-experiments) apply to a single fit and to either form of discovery.

A candidate rank $K$ is a proposed number of signatures. The experiment prepares $R$ independent draws at each rank. Restart sources may be shared across draws at the same rank. Variation across replicates provides evidence about the stability of the profiles.

| Setting | Default | Allowed choices |
|---|---|---|
| First and last candidate ranks | 1 and 20 | Positive integers. The upper bound is capped at $N$. The grid includes every integer between the effective bounds, including both endpoints. An empty grid is invalid. |
| Replicates $R$ per rank | 160 | Positive integer |
| Starts per replicate at $K>1$ | 4 | Positive integer |
| Maximum restart medoids | 4 | Nonnegative integer. Zero disables restarts. |
| Bootstrap counts | Yes | On or off |
| Normalize sample totals to one | No | On or off |
| Mean burden multiplier $c$ | 10 | Positive finite real number, or disable rescaling |
| Random seed | Fresh uniform 64-bit draw | Omitted or an integer from 0 through $2^{64}-1$, inclusive |
| Embedding dimension $D$ | $K$ at each rank | A fixed positive integer may instead apply to every rank |
| Maximum outer iterations | 20,000 | Positive integer |
| Minimum iterations before stopping | 2,000 | Nonnegative integer |
| Objective check interval | 10 | Positive integer |
| Relative change tolerance | $10^{-8}$ | Finite nonnegative number |
| MAD filter multiplier $h$ | 5 | Nonnegative finite real number |
| Channel split seed | 0 | Unsigned 64-bit integer, independent of discovery seed |
| Matching and refit penalties | 0.01 and 0.001 | Positive finite real numbers |
| Matching cleanup | Enabled for SBS96 | Automatic, off or explicitly on for SBS96 |

Sections 5–7 define the MAD filter, Hungarian alignment to the overall medoid and rank selection by minimum held-out channel deviance. Section 6 reports continuous diagnostics for profile agreement and replicate retention. Numerical safeguards in Sections 2–4 are fixed parts of the method.

Every input column contributes to $N$, including identical and proportional spectra. Neither the channel count $F$ nor the numerical rank of $X$ caps the search. For example, two nonzero proportional columns of integer counts give a matrix of rank one. The default search still tests $K=1$ and $K=2$.

### Reproducible experiments

Every seed supplied, generated or recorded by Libretto is an unsigned 64-bit integer in $[0,2^{64}-1]$. The full value enters the calculation, including when another experiment supplies the root seed. Zero is valid. Booleans, floating-point values and out-of-range integers are invalid. Validation precedes any conversion that might truncate or wrap a value.

In the absence of a supplied seed, the experiment draws one root seed uniformly from this range. The exact integer is retained for replay in either case. Both passes of a cohort experiment share it.

The root seed determines a distinct stream for each pair of rank and replicate index. Channel partitions use a separate seed. Reproducible mixing or stream splitting avoids the collisions that simple addition of indices can cause. Streams can be derived directly from the root and their indices. The seed range places no restriction on the size of a generator's internal state.

Within a replicate, the bootstrap follows sample order. Above rank one, the first profile initialization draws follow the bootstrap, then the signature embedding rows and finally the sample embedding rows. Each additional start has its own stream. The same bootstrap supplies every start and restart of this replicate. Each rank collects its replicates in index order and ranks are evaluated in increasing order. Scheduling remains flexible. In a fixed numerical environment, changing worker count or completion order leaves the seeded results unchanged, including replicate retention and rank selection.

These streams leave the caller's random state unchanged. The generator, sampling convention and versions accompany the results because an identical seed can yield different draws under different sampling algorithms.

### Preparing one replicate

The transformations below act in sequence. Resampling represents uncertainty at the observed burden, normalization changes the relative influence of specimens and common rescaling changes the overall weight of the counts relative to the embedding prior. Sample identities persist through all three steps.

1. **Resampling within samples.** For sample $n$ with total $t_n=\sum_f X_{fn}$, the replacement column follows a multinomial distribution with probabilities $X_{\cdot n}/t_n$. The trial count is the exact observed burden for integer counts. For fractional counts, round $t_n$ to the nearest integer with ties to even. Draws are independent across samples. Each draw sums exactly to its trial count and zero-probability channels remain empty. Disabling resampling retains the original columns.
2. **Normalization.** When enabled, each positive-total column is divided by its sum. Zero columns remain unchanged.
3. **Rescaling the mean burden.** The current matrix $B$ has mean column total $\bar t=N^{-1}\sum_{n,f}B_{fn}$. Rescaling requires a finite strictly positive $\bar t$ and gives $Y=B(cF/\bar t)$. This common multiplier preserves relative column totals. With 96 channels and default settings the mean fitted burden before flooring is 960. Disabling rescaling gives $Y=B$.

The transformed entries must be finite and nonnegative. Preparation fails when no positive mass remains, including when every bootstrap total rounds to zero. A fixed positive floor then gives

$$
\epsilon=2^{-23}\approx1.1920929\times10^{-7},\qquad
Z_{fn}=\max(Y_{fn},\epsilon),\qquad
T_n=\sum_f Z_{fn}.
$$

The optimizer uses $Z$ and its finite positive totals $T_n$. The internal error calculation uses $Y$, preserving the distinction between a true zero and the numerical floor. Final sample contributions are always estimated against $X$.

### Rank one and repeated starts

At $K=1$ discovery pools the floored counts, setting $P_{f1}=\max(\sum_n Z_{fn}/\sum_n T_n,\epsilon)$ and $A_{1n}=T_n$. Normalize $P$ to $W$ and project on $X$ as in Section 5. Record a completed direct solution with zero iterations, converged status and empty start and restart scores. Only a bootstrap draw may be supplied. Skip embedding estimation and restart selection. A standalone fit still runs the iterative optimizer at any positive rank.

At $K>1$ run Sections 2–4 once for each start on the same prepared matrix. Supplied initial profiles or embeddings apply to start zero. Keep the candidate with the highest final objective, retaining the earlier start at a tie. Record the objective of every start. The winner supplies the original-scale errors used for filtering in Section 5.

## 2. Model and initialization

### Count model

The following shapes specify the mathematical orientation throughout the document.

| Symbol | Dimensions | Meaning |
|---|---|---|
| $P$ | $F\times K$ | Fitted signature profiles, one per column |
| $A$ | $K\times N$ | Latent contributions on the transformed count scale |
| $U,V$ | $K\times D$, $N\times D$ | Signature and sample embeddings with rows $u_k^\top$ and $v_n^\top$ |
| $a,b$ | $K$, $N$ | Signature and sample offsets on the log scale |
| $\tau$ | Scalar | Shared variance per embedding coordinate |
| $W,H$ | $F\times K$, $K\times N$ | Normalized profiles and contributions on the original count scale |

The signature and sample embeddings occupy the same Euclidean space. A signature offset describes its baseline abundance and a sample offset adjusts for the sample's total burden. Their sum and the interaction between the two embeddings determine the log exposure, exposure and expected channel counts,

$$
\eta_{kn}=a_k+b_n+u_k^\top v_n,\qquad
A_{kn}=\exp(\eta_{kn}),\qquad
M_{fn}=\sum_k P_{fk} A_{kn}.
$$

The columns of $P$ represent channel distributions. Their unit sums are subject to a small numerical floor during fitting. Section 5 restores exact normalization for reporting.

Conditional on the factors, the counts are independent Poisson observations with means $M_{fn}$. The embedding vectors have independent centered Gaussian distributions with covariance $\tau I_D$. With $U$ fixed, the covariance of the interaction terms for signatures $k,j$ across random sample embeddings is $\tau u_k^\top u_j$. Thus the model can express both positive and negative association in log exposures.

Rotating all embeddings together leaves the inner products and Gaussian densities unchanged. The terms $a_k$ and $b_n$ also admit a common shift added to one set of offsets and subtracted from the other. These symmetries leave the predicted counts unchanged. The normalized profiles and original-count exposures provide a more direct basis for comparing fits than individual embedding coordinates or offset values.

The monitored objective combines the Poisson log likelihood and Gaussian log densities,

$$
\begin{aligned}
\mathcal L(P,A,U,V,\tau)
={}&\sum_{f,n}\left[Z_{fn}\log M_{fn}-M_{fn}-\log\Gamma(1+Z_{fn})\right]\\
&-\frac{(K+N)D}{2}\log(2\pi\tau)
-\frac{\lVert U\rVert_F^2+\lVert V\rVert_F^2}{2\tau}.
\end{aligned}
$$

Here $M=PA$, logarithms are natural, and the squared Frobenius norm sums all squared entries. The gamma term extends the count objective to fractional data. Even terms constant across iterations contribute to the absolute level of the objective used in the convergence criterion. There is no additional penalty on profiles or offsets.

### Initial profiles

In each ordinary start, draw $K$ independent profile columns from the symmetric Dirichlet distribution with all $F$ concentration parameters equal to one. This is the uniform distribution over channel proportions. Each profile must be finite, nonnegative and have a positive finite total. Divide each profile by its total, then floor each entry at $\epsilon$ without further normalization.

### Initial state

Draw the rows of $U$ and $V$ independently from the standard $D$-dimensional normal distribution. By default $D=K$ for each candidate rank. A positive fixed $D$ changes the size of both sets of vectors while leaving the number of profiles at $K$.

For controlled replay, supplied $P$, $U$ or $V$ replace the corresponding draws in an isolated fit or in start zero of a discovery replicate. Apply the same normalization and floor to supplied profiles. Each medoid restart uses the source fit's $W,U,V$ as its starting $P,U,V$.

In every case the initial offsets are $a=b=0$ in their respective dimensions and $\tau=1$. The log-exposure equation determines the initial $A$. Evaluate $\mathcal L$ at this state, before the first adjustment to sample totals in the first outer iteration.

## 3. Fitting one replicate

Each iteration adjusts sample totals, allocates mutations to signatures, updates signature abundance, estimates the embeddings and their variance, then updates the profiles. The distinction between newly computed and incoming quantities matters because several steps share the same allocation.

Superscript $+$ denotes a quantity calculated in the current iteration. Unmarked quantities are the incoming state. The operators $\odot$ and $\oslash$ denote entrywise multiplication and division. All other matrix products use ordinary linear algebra.

### Sample totals and allocation of counts

Let $G=UV^\top$. The sample offset enforces $\sum_k A^+_{kn}=T_n$. With $z_{kn}=a_k+G_{kn}$, $m_n=\max_k z_{kn}$ and $s_n=\sum_k\exp(z_{kn}-m_n)$, the stable expressions are

$$
b_n^+=\log T_n-m_n-\log s_n,\qquad
A_{kn}^+=T_n\frac{\exp(z_{kn}-m_n)}{s_n}.
$$

For integer counts, conditioning independent Poisson contributions on their sum gives a multinomial allocation. The expected number of mutations in channel $f$ of sample $n$ due to signature $k$ is

$$
Z_{fn}\frac{P_{fk}A^+_{kn}}{(PA^+)_{fn}}.
$$

The same proportional allocation applies to fractional counts. Summing over channels gives expected signature contributions $C$. These contributions and the later profile update share one matrix of ratios,

$$
J=Z\oslash(PA^+),\qquad C=A^+\odot(P^\top J).
$$

Every denominator in $J$ must be finite and strictly positive. A failed check invalidates the fit before allocation. This condition applies to the total predicted count in a channel and sample. An individual embedding rate in Section 4 may underflow to zero.

For each sample $\sum_k C_{kn}=T_n$ in exact arithmetic. The quantities $J,C,A^+$ remain fixed through the profile update.

### Signature abundance, embeddings and variance

The signature offset matches the total allocated to each signature across samples. Define $w_{kn}=b_n^++G_{kn}$ and $r_k=\max_n w_{kn}$. Then

$$
a_k^+=\log\left(\sum_n C_{kn}\right)-r_k-\log\left(\sum_n\exp(w_{kn}-r_k)\right).
$$

Both shifted exponential normalizations require finite positive sums. Each signature also needs a finite positive allocation total.

The two embedding passes in [Section 4](#4-embedding-optimization) use the updated offsets and the incoming $\tau$. Within a pass the opposite embeddings stay fixed. Each row starts at its incoming vector. The second pass uses the newly fitted signature embeddings.

| Pass | Row being fitted | Opposite rows | Fixed linear terms, one row per fit | Step limit per row |
|---|---|---|---|---|
| First | Signature $k$ | $V$ | $CV$ | 100 |
| Second | Sample $n$ | $U^+$ | $C^\top U^+$ | 3 |

After both passes, the variance maximizing the Gaussian part of the objective subject to the floor is

$$
\tau^+=\max\left(\epsilon,
\frac{\lVert U^+\rVert_F^2+\lVert V^+\rVert_F^2}{(K+N)D}\right).
$$

### Profile update and stopping

Summing the expected allocations over samples gives the new channel totals per signature. Their normalized values determine the profiles,

$$
Q=P\odot\left(J(A^+)^\top\right),\qquad
q_k=\sum_f Q_{fk},\qquad
P^+_{fk}=\max\left(\epsilon,\frac{Q_{fk}}{q_k}\right).
$$

For positive finite $q_k$, direct division or an equivalent evaluation preserves finite quotients even if $1/q_k$ would overflow. A nonpositive or nonfinite total instead gives the constant $\max(1/F,\epsilon)$ for that entire profile. The floored values stand even when their column sum exceeds one.

This recovery is exceptional because $q_k$ equals the positive allocation total for signature $k$ in exact arithmetic. Record a warning identifying the fit (pass, rank and replicate where applicable), component, first affected iteration and total number of recoveries for that component. The other failure and convergence rules still apply.

**Timing matters.** The iteration ends with $P^+,A^+,U^+,V^+,a^+,b^+,\tau^+$. The retained $A^+$ comes from the sample-total adjustment at the beginning of this iteration. That same matrix enters the objective and internal reconstruction. The new signature offsets and embeddings first affect the latent exposures in the next iteration.

Convergence checks occur at positive multiples of the configured interval. The first comparison uses the initial state as its baseline. A nonfinite initial or checked objective is a numerical failure. With successive checks $\mathcal L_0,\mathcal L_1$, the relative change is

$$
\frac{\lvert\mathcal L_1-\mathcal L_0\rvert}
{\max(\lvert\mathcal L_0\rvert,\epsilon)}.
$$

A fit converges at a check only when all three conditions hold.

- The completed iteration count is at least the minimum.
- Relative change is strictly less than the tolerance.
- Every embedding row in both passes of the most recent iteration converged.

Checks before the minimum still supply the baseline for the next check. Earlier row exhaustion does not veto a later successful check. A small decrease in the objective can satisfy the absolute-change criterion.

The iteration cap ends the fit even between checks. A scheduled check exactly at the cap can establish convergence. Between checks evaluate the final objective at the cap for comparing candidates, without a further convergence test. In the absence of convergence, the final iterate remains available with its status recorded. Zero tolerance or a minimum above the cap always gives an unconverged result.

## 4. Embedding optimization

### Row objective

With the opposite embeddings fixed, each row has its own optimization problem. Represent the fitted row by a column vector $x$ and the opposite embedding vectors by the rows $\ell_i^\top$ of $L$. Let $o$ be the offset of the fitted row, $o_i'$ the opposite offsets and $q$ the transpose of the corresponding linear-term row in Section 3. The log rates and rates are

$$
h_i=o+o_i'+\ell_i^\top x,\qquad \rho_i=\exp(h_i).
$$

For unit-sum profiles, the terms in the expected complete-count log likelihood that depend on log exposures are $\sum_{k,n}(C_{kn}\eta_{kn}-\exp(\eta_{kn}))$. Adding the Gaussian term and retaining the terms that vary with $x$ gives the row objective $f$, gradient $g$ and negative Hessian $B$,

$$
\begin{aligned}
f(x)&=q^\top x-\sum_i\rho_i-\frac{\lVert x\rVert_2^2}{2\tau},\\
g&=q-L^\top\rho-x/\tau,\\
B&=L^\top \mathrm{diag}(\rho)L+I_D/\tau.
\end{aligned}
$$

These expressions apply even when profile flooring has slightly increased the column sums. The positive diagonal term makes the row objective strictly concave. In finite precision, a large weighted Gram matrix can obscure this term.

### Safeguarded direction

The row tolerance is $\delta=10^{-5}D$. The current vector determines the log rates. An existing log rate above 700, a nonfinite rate or a nonfinite gradient norm $\lVert g\rVert_1$ is a numerical failure. An underflowed rate of zero is allowed. A zero gradient establishes convergence.

The damped Newton direction $p$ solves $(B+\lambda I_D)p=g$ by Cholesky factorization. A diagonal shift $\lambda$ can restore a usable ascent direction when finite precision compromises the solve.

- The first attempt is undamped. Every pivot before taking its square root must be finite and greater than $10^{-18}$. A direction is usable when $\lVert p\rVert_1$ is finite and the slope $s=g^\top p$ is finite and positive. A nonfinite slope disqualifies that direction.
- On the **undamped** solve, a slope that rounds to zero with $\lVert p\rVert_1\leq\delta$ may indicate underflow. A zero direction then establishes convergence. For a nonzero direction, convergence without moving is accepted only if the following scaled inner product is positive and the maximum predictor change is finite and small,

$$
\left(\frac{g}{\lVert g\rVert_\infty}\right)^\top
\left(\frac{p}{\lVert p\rVert_\infty}\right)>0,\qquad
\lVert Lp\rVert_\infty\leq\delta.
$$

- An unsuccessful factorization or direction leads to at most eight damped solves. The first shift is $\lambda=\max(1/\tau,10^{-12}\max_j B_{jj})$. Each failure increases it tenfold. Each shift applies to the original $B$.
- If all nine attempts fail, the fallback is $p=g/\lVert g\rVert_\infty$. An invalid direction, nonfinite slope or nonpositive slope at this point fails the fit.

### Step length and stopping

The line search starts at a full step and halves the length $\gamma$ after each rejection, allowing 80 trials in total. When adding $\gamma p$ changes no coordinate at working precision, $x$ remains in place and the row has converged. Otherwise let $d=Lp$ and $u_i=\gamma d_i$. Any $h_i+u_i>700$ disqualifies the trial.

The difference in objective values can be expressed in a form that preserves small gains,

$$
\begin{aligned}
\Delta&=\gamma s-\frac{\gamma^2\lVert p\rVert_2^2}{2\tau}-\sum_i E_i(u_i),\\
E_i(u)&=\rho_i\big(\exp(u)-1-u\big).
\end{aligned}
$$

Numerically equivalent evaluations are allowed. The following forms handle both cancellation and recovery from underflow.

| Shift | Stable evaluation of $E_i(u)$ |
|---|---|
| $u>1$ | $\exp(h_i+u)-\rho_i(1+u)$, so a zero stored rate can recover |
| $\lvert u\rvert<10^{-4}$ | $\rho_i u^2(1/2+u/6+u^2/24+u^3/120)$ |
| Otherwise | A cancellation-resistant evaluation of $\exp(u)-1$, followed by subtraction of $u$ and multiplication by $\rho_i$ |

The first finite gain satisfying $\Delta\geq10^{-4}\gamma s$ determines the accepted vector and updated rates. Exhausting all trials fails the fit. One accepted update counts as one step toward the limit of 100 per signature row or 3 per sample row, including updates along damped or fallback directions. Failed direction attempts and rejected trial lengths consume no row steps. Log rates can be incremented by $u_i$ provided that they are recomputed from the vector at least every ten inner steps to limit accumulated error.

A changed step establishes convergence only if

$$
\gamma\lVert p\rVert_1\leq\delta
\quad\text{and}\quad
\gamma\lVert Lp\rVert_\infty\leq\delta.
$$

The second condition protects against small steps that cause a large change in predicted rates. Test both conditions after every accepted update, including the final allowed step. A row reaching its step limit without convergence retains its current vector and is flagged as unconverged. The pass continues.

### Conditional adjustment of small coordinates

Every row, including one that exhausted its budget, undergoes a final check on tiny nonzero coordinates. A single proposal $y$ replaces each coordinate satisfying $0<\lvert x_j\rvert<\epsilon$ with $\epsilon\cdot\mathrm{sign}(x_j)$. Exact zeros and all other coordinates remain unchanged.

With $z=y-x$ and $u=Lz$, the gain is

$$
\Delta_c=z^\top\left(q-\frac{y+x}{2\tau}\right)
-\sum_i\left[\exp(h_i+u_i)-\rho_i\right].
$$

For $\lvert u_i\rvert<10^{-4}$, the bracket can be evaluated as $\rho_i u_i(1+u_i/2+u_i^2/6+u_i^3/24)$ or by an equivalent stable difference. Both small-shift polynomials in this section can be evaluated in nested form.

The entire proposal is accepted only when no trial log rate exceeds 700 and $\Delta_c$ is finite and nonnegative. Otherwise $x$ remains unchanged. This adjustment leaves the row's convergence decision unchanged.

## 5. Exposures and filtering

### Estimating contributions on the original count scale

Dividing each fitted column of $P$ by its sum produces the profile matrix $W$. The reportable exposures $H$ project each original sample independently onto these profiles by nonnegative least squares (NNLS),

$$
H_{\cdot n}\in\underset{h\geq0}{\mathrm{argmin}}
\lVert X_{\cdot n}-Wh\rVert_2^2.
$$

There is no intercept, penalty or constraint on the sum of the coefficients. The latent $A$ can have different units and represents an earlier point in the update sequence. Each replicate and each subsequent consensus therefore has its own direct fit of $H$, even when all data transformations are disabled.

**Numerical validity.** Each NNLS solve must succeed and produce $K$ finite, nonnegative coefficients and a finite, nonnegative reconstruction of length $F$. Implementations may establish these properties through documented solver guarantees, calculations already performed for the fit or explicit checks. A property already established for the current solve needs no separate check.

**Zeros and positive exposures.** A coefficient identified as constrained to zero has value exactly zero before any decision uses it. Every genuinely positive contribution counts. There is no minimum exposure. For instance, a positive numerical residue can turn an undefined [Gini coefficient](#test-one-removal-at-a-time) into a defined value and trigger a second discovery.

When numerical uncertainty about a coefficient's sign could change a decision, recheck the disputed fit, for example by testing a restricted solution against the [optimality conditions](#mathematical-consistency-checks) on the full basis. If the sign remains unresolved, identify the sample and component and withhold the affected decision. Detailed optimality checks are useful in verification and for suspect results. Routine fits need no second optimization or proof of uniqueness.

**Refinement and termination.** Refinement must terminate with a nonnegative solution satisfying the optimality conditions on all columns of the original NNLS problem, or report failure. A restricted optimum can still admit improvement by a column fixed at zero. If refinement cycles without progress, recover with a different step or solution method, or report the [failed solve](#failure-semantics). Revisiting the same set of columns can be legitimate if the fit has progressed. Do not accept an unresolved iterate or introduce an exposure cutoff to break a cycle. See the [required checks](#nnls-refinement-checks) and [optional boundary guidance](#feasible-steps-in-nnls-refinement).

**Equally optimal exposures.** All exact solutions give the same reconstructed counts. When the coefficients themselves are nonunique, use a deterministic solution for a fixed profile order and numerical environment. A solution whose positive coefficients correspond to linearly independent columns is preferable for screening, but several such solutions can exist. Record the order and solution convention and flag known alternatives that change a decision. Agreement on the reconstruction alone cannot guarantee identical removals.

### Reconstruction error

Although exposure fitting minimizes squared residuals, reconstruction quality is assessed by the generalized Kullback–Leibler divergence

$$
\mathcal D(X,M)=\sum_{f,n}d(X_{fn},M_{fn}),\qquad
d(x,y)=
\begin{cases}
x\log(x/y)-x+y,&x>0,\quad y>0,\\
y,&x=0,\\
+\infty,&x>0,\quad y=0.
\end{cases}
$$

The contribution of each entry is evaluated before summation. A sample error sums over a single column. The total error is the full sum without normalization or a square root. The internal diagnostic is $\mathcal D(Y,PA)$ with the pre-floor fitting data. The [MAD filter](#selecting-the-replicates-to-combine) uses $\mathcal D(X,WH)$ for each initial winner. This original-count error also describes each final winner and consensus. [Rank selection](#channel-minimum) compares the held-out Poisson deviances of named panels.

Every required sample and total error must be finite and nonnegative before filtering or reporting. Near equality, [evaluate the contribution stably](#keep-intermediate-results-in-range) to avoid cancellation. Re-evaluate suspect terms and preserve small positive errors. Persistent negative errors and nonfinite errors invalidate the fit, including infinite divergence when a positive observation has zero reconstruction.

### Selecting the replicates to combine

Filtering compares the original-count total errors $e_r$ of the initial winners at each rank, preserving their input order. Record this value as `screen_error` before restarts. The final `total_error` can differ. A sole replicate always survives. Reaching the iteration cap without convergence does not disqualify a replicate. Each median below is the middle ordered value for an odd number of observations and the arithmetic mean of the two middle values for an even number.

For the median absolute deviation (MAD) filter use the median $m=\mathrm{median}_r(e_r)$ and the unscaled deviation $d=\mathrm{median}_r\lvert e_r-m\rvert$. With finite nonnegative multiplier $h$ (default 5), retain precisely those replicates satisfying

$$
e_r-m\leq h d.
$$

Require a finite boundary $m+h d$. Compare the difference as written before rounding for display. At least half of the replicates survive. If $d=0$, every fit at or below the median survives.

### Restart medoids

For $K>1$ with restarts enabled, let $n$ denote all survivors of the filter. Each survivor $r$ supplies the entire matrix $W_r$ of normalized profiles. For each pair, find the optimal one-to-one assignment of columns and compute the mean cosine distance

$$
D_{rs}=\frac1K\min_{\pi}\sum_{j=1}^K
d_{\cos}(W_{r,\cdot j},W_{s,\cdot\pi(j)}).
$$

Here $\pi$ runs over permutations and Section 6 defines $d_{\cos}$. A group's medoid minimizes the sum of $D$ to all its members. Choose the earliest member at equality. Use the overall medoid if the limit is one or no eligible split qualifies.

**Tree.** Treat $D$ as squared dissimilarities. With $J=I-\mathbf 1\mathbf 1^\top/n$ and $G=-JDJ/2$, add $\max(0,-2\lambda_{\min}(G))$ to every off-diagonal entry of $D$ before taking square roots. This gives Euclidean distances for Ward linkage. The reference tree uses SciPy's `ward` on the condensed distances in replicate order. Silhouettes and medoid choices always use the original $D$.

**Cuts.** Begin with the entire tree active. Visit its merges in reverse order, considering only active groups. A child qualifies when $10\,\mathrm{size}\ge n$, with the same $n$ throughout.

- If both children qualify, replace the parent with both. Score this partition and stop when the number of active groups reaches the limit.
- If one qualifies, replace the parent with that child. Skip the small branch without consuming a split or scoring another partition at this group count.
- If neither qualifies, retain the parent as a terminal group.

Compute the mean silhouette across included replicates for each scored partition, giving every included replicate equal weight. Section 6 defines the individual silhouette including singleton and zero-distance cases. Choose the best mean at least 0.50, preferring fewer groups for equal scores. Within the resulting groups select one medoid each. Order groups by decreasing size, then by earliest member. These groups determine restart sources only. For example, a tree over 43 survivors can skip three isolated singleton branches before considering two groups of 20. All 43 survivors still participate in restarts and consensus.

**Competition.** Freeze the source fits before restarting any survivor. For every surviving replicate and every source, initialize $P,U,V$ with the source's $W,U,V$ and initialize the remaining state as in Section 2. Optimize on the recipient's prepared counts. Compare the original winner first, followed by each restart in source order, replacing the winner only on a strictly larger final objective. Retain the filter membership unchanged. Keep the winning profiles, errors and convergence status and record every restart objective and the winning source, if any.

## 6. Consensus

Let $R_K$ be the number retained at rank $K$. A consensus groups the $M_K=KR_K$ profile columns of the final retained winners into $K$ groups. Each consensus column is the arithmetic mean of the columns in its group, normalized to unit sum. For a singleton or exact repeats copy the already normalized column unchanged. Each group contains one profile from each retained fit, giving support $R_K$. Because the consensus profiles form a new basis, Section 5 supplies a fresh fit of exposures and reconstruction errors. Averaging replicate exposures would in general yield a different estimate.

Two special cases take priority over ordinary grouping and silhouette scoring.

| Condition | Consensus profiles | Support | Silhouettes |
|---|---|---|---|
| One retained replicate | Its normalized profiles | One each | All one |
| Several retained replicates at rank one | Normalized mean of their profiles | $R_K$ | One |

### Hungarian alignment to the overall medoid

The dissimilarity between profiles $x,y$ is their cosine distance

$$
d_{\cos}(x,y)=1-\frac{x^\top y}{\lVert x\rVert_2\lVert y\rVert_2}.
$$

Distances are nonnegative, with small negative roundoff corrected to zero. Resolve exact ties in total assignment costs deterministically for the given input order. Distinct costs remain distinct even when close.

Preserve component order through all decisions that depend on indices. A final permutation for presentation carries all associated results with it. Document the ordering and tie conventions. If they differ from the [reference conventions](#ties-in-grouping-and-alignment), agreement at ties requires separate verification.

Recompute the distances $D$ and medoid on all retained winners after competition. Align each winner directly to that medoid with the minimum total cosine assignment, using the identity on the medoid itself. Group by medoid column, then reorder groups to follow the first retained replicate. Every winner contributes one profile to each mean, regardless of its restart source. No replicate blocks enter the calculation.

### Silhouettes and stability

A silhouette measures how much closer a retained profile lies to its own group than to its nearest competing group. For profile $i$, let $a_i$ be the mean cosine distance to the other members of its own group. Let $b_i$ be the minimum over other groups of the mean distance from $i$ to that group's members. Define

$$
s_i=\frac{b_i-a_i}{\max(a_i,b_i)}.
$$

Ordinary singleton groups and cases with a zero denominator have silhouette zero. The two special cases above override these conventions. For each group $j$ of size $m_j$, let $S_j$ be the mean of its members' silhouettes.

| Quantity | Formula | Use |
|---|---|---|
| Pooled mean | $\sum_j m_j S_j/M_K$ | Reported overall silhouette |
| Mean across groups | $\sum_j S_j/K$ | Mean group silhouette |
| Weakest group | $\min_j S_j$ | Minimum group silhouette |
| Fraction retained | $R_K/R$ | Fraction passing the MAD filter |

The two means coincide mathematically because every group has the same support. Report all four diagnostics. The channel minimum selects K independently of these summaries.

## 7. Rank selection

Throughout rank selection, $K_{\min}$ and $K_{\max}$ are the effective bounds of the tested grid. In particular, $K_{\max}$ is the smaller of the requested maximum and the number of specimens in this pass. Score the matched panel at every rank. A single tested rank is selected and receives no search-boundary flag.

### Sparse KL matching and refitting

Let the catalog be a finite nonnegative matrix with one row per channel and one column per reference signature. Require the same channel order, labels and naming status as the target, compatible channel system declarations and positive column totals. Normalize each column to a probability distribution, yielding $C$. The reference order determines row order in all reported mixtures and exposures.

**One target.** For a unit-mass target $p$ and allowed references $\mathcal A$, minimize

$$
\sum_{f:p_f>0}p_f\log\frac{p_f}{(Cw)_f}
+\lambda\,\#\{j:w_j>0\},
\qquad \sum_j w_j=1,\quad w_j\ge 0,\quad w_j=0\text{ for }j\notin \mathcal A .
$$

Positive target mass requires positive prediction in every occupied channel. An infeasible fit fails. Normalize before dropping any zero target channels from the calculation. For a fixed candidate subset the negative log-likelihood is convex in the weights.

**Shared solver.** A single eligible reference has weight one. For multiple references, initialize with equal weights and perform 30 expectation–maximization (EM) updates $w_j \leftarrow w_j \sum_{f:p_f>0} C_{fj}p_f/(Cw)_f$. To seed the Newton solver, set weights below 0.01 to zero and renormalize. Reset to uniform weights if all vanish or the starting mixture misses an occupied channel. Use damped Newton steps on the active simplex face and allow any permitted reference to re-enter. The 0.01 threshold affects only initialization.

**Panel choice.** With $\lambda>0$, use branch and bound to compare subsets, reusing starting points within the search. For numerical ties between candidates prefer fewer active references, then the lexicographically earliest ordered tuple of their catalog positions. Record the unpenalized forward KL, penalized score, objective gap and count of distinct sets visited. With $\lambda=0$, solve once on the permitted panel. Some fitted weights may be zero. Both forms require a final objective gap of at most $10^{-8}$ nats per unit target mass.

**Checking the gap.** For a fixed set of allowed references, let $L(w)=\sum_{f:p_f>0}p_f\log(Cw)_f$ and $g_j=\sum_{f:p_f>0}p_f C_{fj}/(Cw)_f$. For any other feasible mixture $v$, Jensen's inequality gives

$$
L(v)-L(w)\ \le\ \log(v^\top g)\ \le\ \log\max_{j\in\mathcal A} g_j .
$$

This bounds the possible improvement in forward KL on that simplex. Include zero-weight references in the maximum. For a penalized search, branch on including or excluding a reference. An upper bound on the log score over all allowed references, less the smallest possible penalty in a branch, bounds the penalized log score anywhere in that branch. Prune a branch when its bound falls below the best feasible score. The final gap must account for the entire search. It bounds objective error, even when similar profiles permit very different weights.

| Stage | Eligible references | Penalty per active reference |
|---|---|---|
| Match a consensus profile | Full catalog | 0.01 by default |
| Recompute a match after cleanup removals | Surviving references for that profile | Zero |
| Predict held-out channels to select $K$ | Each rank's matched panel, restricted to references with training mass | Zero |
| Refit a specimen on all channels | Selected panel | 0.001 by default |

**Matching.** Apply this rule to each normalized consensus profile using the full catalog at $\lambda=0.01$ by default. For SBS96, apply the following cleanup once unless disabled. Automatic cleanup interprets 96 rows as SBS96 unless an alternative system is declared. Explicit SBS96 requires exactly 96 channels.

For every $0<w_j<1$, set $a_{fj}=w_jC_{fj}$. Remove reference $j$ if both conditions hold

$$
\sum_{f:a_{fj}>0.01}a_{fj}<0.15,
\qquad \frac{\max_f a_{fj}}{\max_f p_f}<0.25.
$$

Test all contributions simultaneously. After removals solve on the survivors once with zero penalty. If none remain or they fail to cover the positive channels, return a zero column and an unresolved-profile warning. Preserve the raw and final mixtures, removal identities and final KL when resolved. Form the panel in catalog order from all references positive in at least one final column. An empty panel fails.

**Refitting.** For the selected rank, use each original specimen spectrum divided by its observed burden as $p$, restricting $\mathcal A$ to the corresponding panel. Use $\lambda=0.001$ by default, without cleanup. Multiplying the fitted fractions by the observed burden gives named exposures. A zero-burden target has zero fractions and exposures with a warning. Standalone refitting permits a nonempty subset of catalog references or uses the full catalog if the panel is omitted. Preserve zero rows outside the panel.

### Channel minimum

Match the full consensus once per rank. For prediction alone, order the aligned counts and reference rows together. For a complete SBS96 label set, order first by substitution class (C>A, C>G, C>T, T>A, T>C, T>G), then by left neighbor and finally by right neighbor, both in A, C, G, T order. For all other named channel sets, sort integer labels numerically followed by string labels in lexicographic order. Unnamed channels retain their input order. Leave the discovery inputs and returned profile axes unchanged.

Divide every reference column by its positive finite sum across all $F$ channels, even when the sum is close to one. Initialize PCG64 once per pass with the channel seed and draw 100 successive uniform permutations of these channel indices. Score each distinct panel of $m$ references using the same 100 permutations. For each permutation, split after $\lceil F/2\rceil$ channels. Use each half as training set $T$ with the other half $V$ held out. Retain each catalog profile's relative mass across both halves.

Keep the panel in catalog order. Let $s_j=\sum_{f\in T} C_{fj}$ and $t_n=\sum_{f\in T}X_{fn}$. Exclude references with $s_j=0$ in this direction. If $t_n=0$, return zero exposures. Otherwise use the same KL solver as matching and refitting with zero penalty, training columns $B_{fj}=C_{fj}/s_j$ and target $p_f=X_{fn}/t_n$ on $T$. A positive training count with no supporting reference makes the fit infeasible. Convert fitted fractions to full-scale exposures by

$$
h_{jn} = t_n w_{jn}/s_j
$$

for retained references and zero for the others. The rescaling restores the relative mass of both halves. If a training half consists of a single channel, every retained conditional profile is identical. Uniform initialization then gives equal training fractions. Set $\delta=10^{-9}$ for the held-out score only.

Predict $y_{fn}=\max((Ch)_{fn},\delta)$ for $f\in V$. For each specimen, sum the Poisson deviance $2\sum_{f\in V}[X_{fn}\log(X_{fn}/y_{fn})-X_{fn}+y_{fn}]$ across both directions and average over the 100 partitions. Zero observations contribute $2y_{fn}$. Clamp any negative roundoff in the final loss to zero. These are conditional predictions because discovery and panel selection used all channels.

Choose the rank with the smallest sum of specimen losses, breaking an exact tie by smaller rank. Report the mean per specimen for each rank. Use the winning panel for the separate full-count refit above. The number of named references may differ from $K$.

The final solution is the previously computed consensus for the chosen rank, without another round of optimization. For a multi-rank grid, flag a selection at either the upper bound or a lower bound greater than one. For an upper-bound selection, also indicate whether the specimen count prevents extending the grid. For example, selecting rank 8 from the default grid with eight specimens marks the upper boundary even though this pass cannot test rank 9.

## 8. Results and failure conditions

### Required results

The main result is the consensus at the selected rank. Each completed pass retains that solution and the [evidence for its selection](#evidence-behind-each-decision). Other ranks and individual fits explain how strongly the data support that choice. The table distinguishes the numerical detail that can be inspected during an analysis from the smaller record needed for routine use.

| Level | Information to make available |
|---|---|
| Selected solution | Rank, channel-by-signature matrix $W$, signature-by-sample matrix $H$, supports, group and pooled silhouettes, total error and sample errors |
| Each candidate rank | Its consensus and the same diagnostics, retained replicate indices and counts, and retained fraction |
| Rank selection | Tested ranks, per-rank panels and specimen losses, mean deviance by rank, number of partitions and the selection decision |
| Catalog estimates | Selected raw and cleaned mixtures, named exposures and fractions |
| Each replicate | Rank and replicate identity, internal error, initial and final original-scale error totals, iterations completed, convergence status and warnings. Detailed inspection also gives per-specimen errors, internal $P,A$ and reportable $W,H$. |

When only the selected solution and decision evidence are needed, an implementation can release intermediate arrays after their last use. For example, a replicate's original-count error vector can be released after computing the total. Keep the profiles needed for consensus and silhouette scoring until those calculations finish. Detailed inspection can retain arrays on request. No duplicate copy of the selected rank or separate file per replicate is necessary.

The columns of $W$ and rows of $H$ describe the same components in the same order. The columns of $H$ and the sample errors follow the original specimens retained in that pass. Channel and specimen identities persist through every replicate. A component label has meaning within its own fit, rank and pass. Comparing components between solutions requires profile alignment.

A single pass covers all input specimens. When [cohort screening](#9-cohort-discovery) leads to another pass, each result identifies its own population and role. The [diagnostics](#diagnostic-outputs) preserve the effective seed and enough information to relate the numerical results to those populations after storage or transfer.

### Standalone fitting

An isolated replicate describes a fit at a specified rank to an already prepared $Y$. This is useful for separating variation due to optimization from variation due to resampling. The fit proceeds directly to flooring and initialization. It runs a single iterative start, even at rank one, using the same initialization, embedding dimension and stopping rules as a Cornet start in discovery. There is no additional resampling, normalization or burden scaling.

The exposure calculation uses $Y$ unless a separate matrix $X$ of the same shape is supplied. Both matrices contain finite, nonnegative real observations with no missing or masked entries. The fitting matrix needs positive mass. A separate exposure target can be entirely zero. Labels, original positions and channel systems must agree wherever both matrices specify them. Where only one matrix supplies labels, those labels identify corresponding positions in both. The floor that produces $Z$ from $Y$ leaves the exposure target unchanged.

An isolated fit can have more components than specimens. The specimen-count ceiling still applies to a discovery experiment even when it tests only one rank.

### Failure semantics

A successful experiment accounts for every requested sample, channel, candidate rank and scheduled fit. Invalid settings, incompatible dimensions, invalid counts and undefined sampling probabilities prevent the experiment from starting. During a run, the distinction between a stopped calculation and an unusable result matters most for convergence.

| Event | Interpretation and consequence |
|---|---|
| Row iteration limit | The current estimate can be refined in a later outer iteration. |
| Outer iteration limit | An unconverged candidate can win its replicate. Record each final winner's convergence status, including winners of filtered-out replicates. |
| Profile recovery | The constant replacement in [Section 3](#profile-update-and-stopping) permits the fit to continue. Keep the recovery warning for a winning fit even if it later converges. |
| Unresolved numerical sign | If a required decision still depends on a disputed sign after rechecking, report the affected sample and component. The dependent analysis cannot be reported as complete. |
| Failed replicate | Initialization failure, invalid required rates, nonfinite objective values, an unusable direction or exhaustion of all line-search trials ends discovery. The report identifies the rank, replicate and cause. |
| Failed projection or alignment | The experiment fails if a required least-squares solve or one-to-one assignment fails. |
| Failed catalog analysis | An infeasible match or training fit, empty panel, uncertified KL solution, nonfinite prediction or channel loss, or failed refit ends discovery. No tested rank may be silently omitted. |

### Mathematical consistency checks

The allocations in Section 3 conserve counts in two directions. Up to rounding, for each sample $n$ and each signature $k$,

$$
\sum_k A^+_{kn}=\sum_k C_{kn}=T_n,\qquad
\sum_f Q_{fk}=\sum_n C_{kn}.
$$

The second identity counts the same mutations by channel on the left and by sample on the right. Check it on the weighted channel counts $Q$ **before** profile normalization and flooring, when the update has a valid total. Normalize using the column sum of $Q$ as specified in Section 3. The two summation orders can round differently.

For example, suppose the matrices just after the sample-total adjustment are

$$
Z=\begin{pmatrix}
5/2&9/2\\
3/2&2\\
8&3/2
\end{pmatrix},\qquad
P=\frac14\begin{pmatrix}
2&1\\
1&1\\
1&2
\end{pmatrix},\qquad
A^+=\begin{pmatrix}
8&4\\
4&4
\end{pmatrix}.
$$

The expected allocations, weighted channel counts and updated profiles are

$$
C=\begin{pmatrix}
7&9/2\\
5&7/2
\end{pmatrix},\qquad
Q=\begin{pmatrix}
5&2\\
2&3/2\\
9/2&5
\end{pmatrix},\qquad
P^+=\begin{pmatrix}
10/23&4/17\\
4/23&3/17\\
9/23&10/17
\end{pmatrix}.
$$

Both identities hold with sample totals $(12,8)$ and signature totals $(11.5,8.5)$.

Every reported column of $W$ is nonnegative and sums to one up to rounding. At rank $K$ each support equals $R_K$ and the supports sum to $K R_K$.

For a reported exposure vector $h$ and original sample $x$, the least-squares optimality conditions are

$$
h\geq0,\qquad g=W^\top(Wh-x)\geq0,\qquad h\odot g=0
$$

to appropriate numerical accuracy. Use these conditions to verify test solutions and investigate questionable fits. Where coefficients are unique, also check their zero pattern. With linearly dependent profiles, reconstructions and optimality can agree while the [screening decision](#exposure-support-and-screening) differs. A separate proof of uniqueness for every projection is unnecessary.

### NNLS refinement checks

**Required projection.** For this isolated exposure fit, the columns of $W$ are profiles A, B, C and D in order. Use the original count vector $x$.

$$
W=\frac{1}{256}
\begin{pmatrix}
22&21&26&13\\
19&25&1&26\\
16&10&29&3\\
199&200&200&214
\end{pmatrix},
\qquad x=(21,26,12,197)^\top.
$$

The columns are linearly independent. The unique solution and the gradient of $\tfrac12\lVert Wh-x\rVert_2^2$ at that solution are

$$
h=\frac{(56626944,694803200,0,0)^\top}{2973923},
\qquad
W^\top(Wh-x)=\frac{(0,0,3541045,6012109)^\top}{95165536}.
$$

The solve must succeed with positive exposures for A and B and exact zeros for C and D. Check the nonzero values and optimality to numerical accuracy. The fractions give reference values without requiring rational arithmetic.

**Exercise refinement.** An ordinary solve can find the optimum immediately and bypass refinement. If refinement accepts an initial support, also start it from A alone at its single-column optimum $h=(5164928/20351,0,0,0)^\top$, with all four columns available. It must recover the same solution. This check requires no public option for specifying a starting point.

For example, admitting the omitted column with the most negative gradient and dropping all nonpositive trial coefficients at once can cycle through the sets $A\to AD\to ABD\to B\to BC\to ABC\to A$, even in exact arithmetic. On the trial with A, B and D, both A and D have negative trial values. D reaches zero first. Keeping A and B and solving again gives the optimum. Other solution paths are valid.

**Simultaneous boundary hits.** For implementations using [first-boundary steps](#feasible-steps-in-nnls-refinement), test the step from $h=(2,4,4,0)^\top$ toward $u=(-1,-2,-1,1)^\top$ separately. A and B reach zero together at $\alpha=2/3$. C would reach zero at $4/5$. The boundary vector is $(0,0,2/3,2/3)^\top$, so both C and D remain positive for the next solve.

### A sweep with moving embeddings

This isolated fit exercises both embedding passes and the order of updates. Use $F=N=K=2$, $D=1$, $Y=Z$ and the following supplied initial state. The rows of $Z$ and $P$ are channels. Start with zero offsets and $\tau=1$. Set the iteration cap and check interval to one.

$$
Z=\begin{pmatrix}
1&9\\
8&1
\end{pmatrix},\quad
P=\begin{pmatrix}
7/8&1/4\\
1/8&3/4
\end{pmatrix},\quad
U=\begin{pmatrix}
1.5\\
0.5
\end{pmatrix},\quad
V=\begin{pmatrix}
0.25\\
-2
\end{pmatrix}.
$$

The initial objective is $-51.929127347033$. The sample totals are $(9,10)$. The first rows of $A^+$ and $C$ are $(5.059588507972,1.192029220221)$ and $(2.228223363878,2.914871056117)$ respectively. Subtract each from the totals for its second row. The updated offsets in sample and signature order are

$$
b^+=(1.246285157457,3.175657081951),\qquad
a^+=(-0.195185341209,0.083379323297).
$$

For the first signature, the first direction is $-1.129114730184$. The full step loses 0.367093964968 in row objective. The half step gains 2.159672878024 and takes the coordinate to 0.935442634908. All subsequent accepted updates use full steps. Use the [stable gain](#step-length-and-stopping) near convergence since direct subtraction of rounded row objectives can obscure the last improvement.

| Row | Accepted updates | Final coordinate | Row converged |
|---|---:|---:|---|
| First signature | 5 | 0.862270591868 | Yes |
| Second signature | 4 | 0.648181373696 | Yes |
| First sample | 3 | 0.271555856595 | Yes, on the final allowed update |
| Second sample | 3 | −1.792572224396 | No |

The variance becomes 1.112676857434. The first row of $P^+$ is $(0.721510946395,0.453867643199)$ and the second contains the complements. The checked objective uses the retained $A^+$ and equals $-20.579130232958$. Recomputing exposures from the new embeddings too early would give about $-19.39417$. The fit reaches its cap unconverged. An absolute tolerance of $10^{-10}$ suffices for the displayed numerical checkpoints apart from the illustrative incorrect objective. The step counts and convergence decisions are exact checks.

## 9. Cohort discovery

A component concentrated in a few specimens can influence which processes become distinguishable in the rest of a cohort. Repeating discovery without those specimens can reveal shared processes, but can also remove the carriers of a genuine rare process. The initial result and the evidence for each removal therefore remain part of the analysis.

There are three ways to examine the data.

| Analysis | Population and interpretation |
|---|---|
| Single-pass discovery | Every supplied column contributes to one [discovery result](#required-results). No specimen is screened. |
| Concentration screen alone | Original counts and corresponding exposures identify proposed removals and their responsible components. The input population remains intact. |
| Cohort discovery | An initial discovery and one screen determine whether a second, cleaned discovery is possible. The last completed pass supplies the final estimate. |

Eligibility, biological exclusions and minimum mutation burdens are study-design decisions. Cohort discovery accepts any positive number of eligible specimens in a reproducible order. Before the initial fit, the settings, identifiers and counts must be valid and every specimen must have a finite, strictly positive total. The ratios below need this condition even with bootstrapping disabled. A single pass without screening retains the conditions in Section 1. Only checks that depend on which specimens survive, such as the second rank range, wait for the screen.

### Compute a relative exposure for each sample

The screen uses de novo NNLS exposures. Named catalog exposures play no role in screening. It relates the counts $X$ to the original-scale exposures $H$ of the selected [consensus](#estimating-contributions-on-the-original-count-scale). The exposure matrix has $K\geq1$ components and the same $N$ specimens in the same order. It contains finite nonnegative values with no missing or masked observations. Specimen and component identifiers are unique on their respective axes.

When the screen is applied separately, specimen labels must agree exactly if both matrices are named. Original positions must also agree when both matrices supply them. Labels from one matrix identify the corresponding positions on an unnamed axis of the other. If neither specimen axis has labels, the original zero-based positions serve as identities throughout. The rows of $H$ identify components by their labels or, if unnamed, by their zero-based positions.

Let $t_n$ be the finite, positive observed burden of specimen $n$. The relative exposure $y_{kn}$ of initial component $k$ is

$$
t_n=\sum_{f=1}^F X_{fn},\qquad y_{kn}=\frac{H_{kn}}{t_n}.
$$

The denominator is the number of observed mutations. A least-squares fit can have a different total, so normalizing the fitted coefficients to sum to one would change the screen. The latent activities also refer to a different stage of the fit. Ratios enter the screen without clipping or a minimum exposure, including all zeros. A nonfinite ratio invalidates the calculation.

### Test one removal at a time

Each component starts with the full cohort. A stable ascending ordering of its ratios preserves the input order among ties. For a remaining prefix $y_1\leq\cdots\leq y_m$, the population Gini coefficient is

$$
G_m=\frac{\sum_{i=1}^{m}(2i-m-1)y_i}{m\sum_{i=1}^{m}y_i}.
$$

Ranks start at one and there is no finite-sample correction. The coefficient is undefined when the sum is zero.

The initial concentration gate opens only for a defined $G_N>0.65$. It is applied once. The limit for that component is $L=\mathrm{round}(0.2N)$ removals, using the original specimen count with nearest-integer rounding and ties to even. A zero limit prevents any removal.

At prefix length $m$, the proposed removal is the last specimen in the ordering, hence the latest in input order among equal maxima. Recomputing the ranks and denominator on the shorter prefix gives $G_{m-1}$. The removal succeeds exactly when the shorter Gini is defined and

$$
G_m-G_{m-1}>0.05.
$$

After an accepted removal the shorter prefix becomes the basis of the next comparison, even if its Gini has fallen below 0.65. The first unsuccessful comparison ends that component's screen. There is no attempt to skip a specimen or remove several at once. In particular, the last positive carrier stays because the next Gini would be undefined.

The union of the component-specific proposals follows original specimen order. Each flagged specimen retains all its responsible components in initial profile order. A flag in one component has no effect on any other component's analysis, so the union can exceed the per-component limit.

**Numerical boundaries.** Both comparisons use unrounded binary64 values with no tolerance. A decrease of exactly 0.05 in real arithmetic can round to either side of the cutoff. The [reference calculation](#reference-reproducibility) fixes the arithmetic for the boundary examples below. Nonfinite intermediate values invalidate the screen.

### Run a second discovery only when possible

The initial pass uses the entire supplied cohort. One screen of its consensus exposures produces a set $D$ of proposed removals. Three outcomes are possible.

| Result of screening | Population and final estimate |
|---|---|
| No proposals | All specimens remain. The initial estimate is final. |
| Proposals leave fewer than two specimens | All specimens remain. The diagnostics preserve the rejected proposals and the initial estimate is final. |
| Proposals leave at least two specimens | All proposed specimens are removed together. A fresh discovery on the surviving original columns supplies the final estimate. |

In the third case the cleaned pass restarts the random streams with the same effective seed, even if originally generated. It uses the same requested settings and worker allocation. Repeat all transformations, fits, filtering, consensus, matching, channel prediction, rank selection and named refitting on the surviving population. The default upper bound becomes $\min(20,N-\lvert D\rvert)$. A requested minimum above the new ceiling is an error. The cleaned solution undergoes no further screening. A failure identifies the affected pass and ends the experiment, including when the initial fit succeeded.

The final estimate belongs to one of these passes. Each pass retains its own rank, $W$, $H$, specimen identities and [evidence for selection](#evidence-behind-each-decision). Actual removals name the responsible **initial** components. The same label in the cleaned fit can describe a different spectrum. When no second pass occurs there are no actual removals.

**Identity example.** Four unnamed specimens have equal burdens of 512 and initial exposures $(1,500,1,1)$ for one component. Removing the second specimen leaves original positions $(0,2,3)$ in the cleaned counts, exposures and sample errors. Renumbering them $(0,1,2)$ would silently reintroduce the removed specimen when selecting the original counts. With names Z, B, A and Y the survivors are Z, A and Y, even if A and Y have identical spectra.

### Worked screen and verification

Consider eight samples of equal observed burden 512. One row of $H$ is $(2,2,2,2,2,6,6,90)$. A common divisor cancels in the Gini. Both tables below use one-based sample numbers.

| Samples retained | Gini | Decrease | Decision |
|---|---:|---:|---|
| 1–8 | 0.723214 | — | Pass the initial gate. The limit is two. |
| 1–7 | 0.259740 | 0.463474 | Flag sample 8. |
| 1–6 | 0.208333 | 0.051407 | Flag sample 7, the later tied maximum. Stop at the limit. |

The following checks use supplied exposures at equal burdens of 512 unless specified. Fixing exposures isolates boundary decisions from variation during optimization.

| Input or condition | Expected result |
|---|---|
| $(3,3,3,3,68)$, then change 68 to 69 | The first Gini equals 0.65 and flags nobody. The second flags sample 5. |
| $(0,0,11,154)$ | The decrease is exactly 0.05 in real arithmetic. The reference calculation gives a decrease just below 0.05. Keep all four. |
| The same exposures at equal burdens of 1,000 | The reciprocal product gives a decrease of about 0.050000000000000044. Flag sample 4. The different decision reflects rounding at equality. |
| $(9,1,1,81,1,1,27,243,1,1,1,3,1,1,1,3,9,1,3,3,1)$ | The limit cuts through a tie. Flag one-based samples 4, 7, 8 and 17, in original order. |
| All zeros, or only one positive exposure | No flags. The first Gini or the proposed next Gini is undefined. |
| Eight ones followed by two values of 100 | The first deletion fails. Removing both together is forbidden. |
| Five exposures of 0.5, burdens $(1024,65536,65536,65536,65536)$ | Flag sample 1 despite the small absolute and relative exposures. |
| Two rows $(3,1,1,1,512,3,1,1,1)$ and $(1,3,3,1,512,1,1,1,1)$, burdens 1024 | Sample 3 is flagged by component 2, sample 5 by both and sample 6 by component 1. The cleaned matrix keeps samples 1, 2, 4, 7, 8 and 9. |
| Two rows $(500,1,1)$ and $(1,1,500)$ among three trainers | The screen proposes samples 1 and 3. The cohort result keeps all three and reports no actual removals. |

For a fixed seed, each completed pass should agree with a separate single-pass analysis of its own count matrix, including across worker counts. Additional checks cover a single specimen, zero totals, mismatched labels, nonfinite exposures and a failed cleaned fit. Fixing a rank in a single-pass analysis never invokes screening.

### Exposure support and screening

**A true zero and a small positive.** Use supplied consensus columns $(7/8+d,1/8-d)$ and $(1/8,7/8)$. The first three specimens each have counts $(896,128)$ and the fourth has $(128,896)$. The second component contributes a fraction $d/(3/4+d)$ to each of the first three specimens and one to the fourth.

- At $d=0$, the first three coefficients of this component are zero. Its Gini is 0.75. Removing the fourth specimen would leave an undefined Gini, so all four stay.
- At $d=2^{-41}$, the three fractions are approximately $6.06\times10^{-13}$ each. The Gini falls from about 0.75 to zero when the fourth specimen is removed. Only this component flags it. Cohort discovery proceeds to a second pass.

These are distinct, uniquely solved projections. Neither counting a numerical residue as positive nor discarding all small coefficients preserves both decisions.

**Several exact explanations.** Use three profiles $(7,1)/8$, $(1,7)/8$ and $(4,4)/8$. The first three specimens each have counts $(152,872)$ and the fourth has $(872,152)$. Both rows below describe exact reconstructions with linearly independent positive columns for each specimen.

| Exposures in each of specimens 1–3 | Exposures in specimen 4 | Screen |
|---|---|---|
| $(32,992,0)$ | $(992,32,0)$ | Component 1 falls from a Gini of about 0.662 to zero. Remove specimen 4. |
| $(0,960,64)$ | $(960,0,64)$ | Its starting Gini is 0.75 and the shorter Gini is undefined. All four stay. |

Test the screen on each supplied exposure matrix. An end-to-end comparison also needs to identify which optimal decomposition the solver used. The reconstructed counts alone cannot establish the same decision.

**Attribution.** [Jin et al., Methods, Preprocessing](https://www.nature.com/articles/s41588-024-01659-0) motivates relative exposures, the concentration gate and the Gini decrease test. This specification fixes the per-component cap, tie order, undefined-Gini stop, minimum of two survivors, single cleaned pass and behavior when proposals cannot be applied. These rules fully determine the screen.

## 10. Numerical and implementation considerations

The techniques in this section are optional. Their usefulness depends on the number of specimens, the ranks under study and the available numerical methods. The scientific decisions, failure conditions and [required results](#required-results) apply whichever techniques are used.

**Summation.** Exact integer burdens can be computed once when preparing the input. Accurate summation is useful for occasional floating-point totals, dot products and successive prefixes of short sequences. Repeated matrix products and reductions in the gradient and curvature calculations can remain vectorized in binary64. A useful test of more costly accumulation is whether it improves decisions on representative data. For example, rounding at a [Gini boundary](#worked-screen-and-verification) can trigger a second discovery. The [reference arithmetic](#gini-boundary-arithmetic) addresses that calculation specifically.

### Feasible steps in NNLS refinement

An active-set method can admit a column that improves the fit and solve unconstrained least squares on the enlarged set. Several coefficients of the trial solution $u$ can be negative. Each would reach zero at a potentially different point along the segment from the last feasible solution $h$ to $u$.

One option when any $u_j<0$ is to take the largest feasible step along that segment,

$$
\alpha=\min_{j:\,u_j<0}\frac{h_j}{h_j-u_j},
\qquad h_{\mathrm{next}}=h+\alpha(u-h).
$$

Use the same column order for both vectors, with zero for a newly admitted column in $h$. Set all coefficients reaching zero together at the first boundary to zero and solve again on the remaining columns. A later optimality check can readmit a column. A coefficient still positive at the boundary can remain in the fit even if its trial value was negative. A zero-length step calls for a change in the working set or another way to make progress. Other NNLS methods can satisfy the same [projection checks](#nnls-refinement-checks).

### Reuse the sampling distributions

Every bootstrap replicate draws from the same original specimen columns. Each specimen's unrounded total, rounded trial count, positive-channel positions and probabilities can therefore be calculated once. Storing only positive entries requires space proportional to their number plus $N$. Replicates share the distributions and have separate draws.

Some multinomial samplers assign the probability left after the first categories to the last category. Putting the largest probability last reduces the effect of rounding on a small residual. One deterministic order starts with the positive channels in input order and swaps the first largest count with the last positive count. Mapping the draws back restores the original channel order. With a single positive channel the entire rounded total goes there. Zero trials give a zero column.

For example, $(0,4,2,4,0,1.5)^\top$ gives 12 trials from a total of 11.5. The reordered channels are $(6,3,4,2)$ using one-based indices. Their probabilities are $(3,4,8,8)/23$. A draw of $(2,1,5,4)$ gives $(0,4,1,5,0,2)^\top$ in the original order. Changing category order or consuming extra random values can change subsequent initialization even when the sampling distribution is preserved.

### Keep intermediate results in range

- **Burden rescaling.** If the sum of finite sample totals overflows, divide them by their largest value, take the mean, then multiply by that largest value. If the common multiplier $cF/\bar t$ would overflow or underflow, try $(B/\bar t)(cF)$ and check the result.
- **Division.** Direct division avoids a potentially unrepresentable reciprocal. For $a=2^{-1074}$, the smallest positive binary64 value, $a/a=1$ even though $1/a$ overflows. Normalizing $(a,a)^\top$ should give $(1/2,1/2)^\top$. Even at ordinary scales multiplication by a rounded reciprocal can change the last bit of a profile and affect a tied filter decision.
- **Least squares.** For a nonzero specimen $x$, solving for $x/\max_f x_f$ and scaling the estimates back by $\max_f x_f$ before scoring preserves the nonnegative constraint. A zero target admits the zero exposure vector.
- **Reconstruction error.** For positive $x$ close to $y$, the terms in $x\log(x/y)-x+y$ nearly cancel. With $u=(x-y)/y$ and $\lvert u\rvert<10^{-4}$, a useful approximation is

$$
d(x,y)\approx (x-y)u\left(\frac12-\frac{u}{6}+\frac{u^2}{12}-\frac{u^3}{20}\right).
$$

For extreme ratios, $\log x-\log y$ can remain finite when $x/y$ overflows or rounds to zero. Keep the zero-count cases in Section 5 separate. The threshold for using a series expansion is a numerical choice independent of the sufficient-gain condition in Section 4.

**Cancellation check.** For observed counts $(176,848)$ and fitted values $(175.99999999999994,848.0000000000001)$, the sample error is about $1.68\times10^{-29}$. Direct subtraction can yield a negative number. A negative result invalidates the fit before filtering. Do not replace every small positive error by zero.

### Reduce work within a fit

The ratio matrix $J$ serves both $C$ and $Q$. Reusing it avoids an $F\times K\times N$ array of allocations. The ratios can replace the predicted counts once their denominators have been checked. They remain necessary until the profile update, after which the same storage can hold $P^+A^+$ for an objective check.

The elementwise product with $P$ and the column totals of $Q$ can be accumulated together. Normalization and flooring then take a second traversal. The equivalent transposed product $A^+J^\top$ may suit a different data layout provided the channel and component identities are preserved.

For an embedding row with $m$ opposite vectors, the gradient sum $\sum_i\rho_i\ell_i$ and a single triangle of $\sum_i\rho_i\ell_i\ell_i^\top$ depend on the same weights and vectors. Sharing this work saves repeated calculations. Grouping adjacent contributions can preserve summation order by evaluating $(s+a)+b$ for a running sum $s$. An unpaired vector still contributes once, including when $m=1$. The Gaussian terms enter once per derivative evaluation. Each row retains its own direction and stopping decision.

Curvature formation takes $O(mD^2)$ operations. Dense Cholesky factorization takes $O(D^3)$ operations and $O(D^2)$ storage. The product $Lp$ is common to every step length along a direction. The relevant dimension for storage and the row tolerance is the embedding dimension $D$, which can differ from $K$.

The [profile update](#profile-update-and-stopping) already identifies exceptional recoveries. Recording the first affected iteration and incrementing a count for each affected component lets the fit produce its warning summary without writing a record on every sweep. Similarly, the [exposure checks](#estimating-contributions-on-the-original-count-scale) can use solver guarantees and the reconstruction already needed for scoring. Extra work can focus on doubtful signs that affect a decision.

### Memory and diagnostic evidence

Storing separate binary64 copies of $P,A,W,H$ for every replicate at rank $K$ takes $16RK(F+N)$ bytes. At 96 channels, 1,000 specimens and 40 replicates per rank, these arrays alone occupy about 140 MiB across ranks 1–20. Their useful lifetimes differ.

| Replicate arrays | When routine discovery can release them |
|---|---|
| Initial winning embeddings $U,V$ | After choosing restart sources. Freeze the source arrays through all restarts. |
| Internal profiles $P$ and activities $A$ | After computing the internal errors and deriving $W$ from $P$ |
| Original-count exposures $H$ | Once the reconstruction errors and any necessary numerical checks are complete |
| Reportable profiles $W$ | After filtering for rejected fits, and after consensus and silhouette scoring for retained fits |

Detailed inspection can extend these lifetimes. The selected consensus $W,H$ and the [evidence behind each decision](#evidence-behind-each-decision) remain available for each completed pass. The [identity of the original matrix](#matrix-identity) can be established once on input and shared across fits while the data and axes remain unchanged. A cleaned pass can link its own matrix identity and survivor positions to that original record.

### Schedule independent calculations reproducibly

Replicate fits can overlap across ranks because each has its own stream. Collect results by rank and replicate index. Compute each rank's initial winners and freeze the medoid sources before starting its restarts.

Within a pass, all ranks use the same channel partitions. Two ranks with the same panel therefore give identical prediction losses. Store one score vector per distinct panel for the duration of that pass. A new pass must score the panels on its own specimen population.

**Sensitivity across seeds.** Each additional root seed in a [sensitivity analysis](#comparing-independent-estimates) repeats discovery, including any second pass warranted by that run. A study can assess variability on representative cohorts separately from routine execution. Comparing rank, aligned profiles and removals alongside convergence helps distinguish variation between runs from incomplete fitting.

## 11. Diagnostics and interpretation

### Diagnostic outputs

A discovery result should let a reader answer three questions. Which specimens and settings produced the estimate? Why was this rank selected? How much evidence supports each component? A compact diagnostic record accompanies the numerical results and remains interpretable when the two are stored separately.

The record identifies the analysis, completion status, implementation and build, numerical library versions, exposure solver and its convention for choosing a solution. For a stochastic analysis it also gives the effective seed and origin, sampling and stream conventions, and worker count. Identify any supplied draws used in a verification experiment since the seed alone cannot reproduce them. Preserve warnings with their causes and the affected pass, rank, replicate, component or specimen. Include profile recoveries and any known alternative exposure solutions that change a decision. A failed analysis identifies the point of failure and its cause.

Record the producing package version and the methods specific to each operation. For example, a standalone screen reports Gini screening. A discovery with ranks one and two reports pooling, Cornet fitting and NNLS projection. In each pass, `diagnostics.methods` identifies the objective for matching and refitting (`match` and `refit` are `sparse_kl`), the solver for training channel mixtures (`prediction` is `em_newton`) and the rank decision (`selection` is `channel_minimum`).

Each fact needs one authoritative representation. A diagnostic can refer to the corresponding numerical result. Saved results become complete only when all required parts are available together. A single writer can prepare the result privately and publish it atomically so interruption and retry never expose mixed or partial results as complete.

| Analysis | Information that identifies the experiment |
|---|---|
| Isolated fit | Prepared matrix and exposure target, rank, seed, supplied draw names, optimization settings, fitted profiles and exposures, errors, iteration count and convergence |
| Standalone matching | Profile and catalog identities, penalty, cleanup setting, raw and final mixtures, removal identities, unresolved profiles and resulting panel |
| Standalone refitting | Specimen and catalog identities, allowed panel, penalty, burdens, fitted fractions and expected mutation counts |
| Single-pass discovery | One initial pass over the entire supplied population, its settings, results and rank-selection evidence |
| Concentration screen alone | Identities of the count and exposure matrices, screening thresholds and proposed removals with their evidence. A standalone screen has no random seed and removes no specimens. |
| Cohort discovery | Original population, shared settings and seed, initial result, screening history and any cleaned result. The last completed pass of a successful experiment is final. |

### Effective discovery settings

The implementation makes its scientific defaults available independently of running a fit. The defaults describe a new experiment. Reproducing a completed experiment requires the actual choices, including settings that were disabled. An omitted historical value cannot be inferred from the defaults of a later release.

| Decision | Information retained |
|---|---|
| Search and preparation | Requested rank bounds, replicate count, whether counts were resampled, whether totals were normalized, and the burden multiplier or the fact that scaling was disabled |
| Optimization | Starts, maximum medoids, automatic or fixed embedding dimension, iteration cap, minimum iteration count, check interval and convergence tolerance |
| Replicate filtering | MAD multiplier |
| Consensus and stability | Component order, assignment tie convention, group silhouette and retained fraction conventions |
| Catalog and prediction | Channel seed, number of partitions, matching and refit penalties, cleanup decision and catalog identity |
| Population | Ordered channel and specimen identities, which axes were originally unnamed, and the original positions contributing to each pass |

Each pass has its own tested ranks, actual embedding dimensions and component identities. For a pass of $n$ specimens the tested ranks run from the requested minimum through the smaller of the requested maximum and $n$, inclusive. The selected rank belongs to that grid. Automatic dimension follows each tested rank, whereas a specified dimension stays constant. These distinctions allow an experiment to be repeated on a different number of specimens without confusing requested settings with the values realized on one pass.

### Evidence behind each decision

The following evidence accompanies each pass, even when the analysis has only one specimen, rank or replicate. Numerical decisions use the full-precision values. Ordering follows the original specimens and the ranks, replicates and components to which each value belongs.

| Scope | Required evidence |
|---|---|
| Pass | Matrix dimensions and identities, original specimen positions in increasing order, ordered burdens, selected rank, total and sample errors, convergence and numerical warnings |
| Each rank | Actual dimension, consensus error, supports, individual group silhouettes, pooled and unweighted mean silhouettes, minimum silhouette, retained fraction, matched panel and channel loss per specimen |
| Replicates | Pre-restart errors, start and restart objectives, source medoid IDs, winning sources, number of iterations, convergence flag, internal and original-count errors, retained index list and MAD filter evidence. Count convergence among all final winners and separately among retained winners. |
| Selection | Tested ranks, mean channel deviance by rank, selected rank and the [boundary decision](#channel-minimum), including any specimen limit. A fixed rank has no boundary warning. |
| Cohort screen | The gate, required decrease, removal fraction and rounded limit, numerical reduction convention, initial Gini, each proposed position and resulting Gini by component, the reason testing stopped and the actual removals. Undefined values remain distinct from zero. |

A reader can distinguish no proposals from proposals rejected because fewer than two specimens would remain. In either case the analysis contains only the initial pass. When cleaning takes place, the removals equal the proposals and the cleaned positions are their exact complement. Each removed specimen is associated once with all responsible initial components in profile order.

### Matrix identity

A matrix is identified by its shape, the ordered identities on both axes and the values at their intersections. For a pass with $n$ specimens, $F$ channels and selected rank $K$, the following relationships must survive storage and retrieval.

| Matrix | Rows | Columns |
|---|---|---|
| Original counts $X$, $F\times n$ | Original channels | Original specimen identities at the positions included in the pass |
| Consensus profiles $W$, $F\times K$ | Same channels in the same order | Components of this pass |
| Original-scale exposures $H$, $K\times n$ | Same components in the same order | Same specimens as $X$ in the same order |

The diagnostics provide a way to verify each matrix against the actual data. Libretto fingerprints the shape, axis naming flags, ordered labels and binary64 values in row-major order. It records original positions and channel system separately. A file name, shape or set of column totals alone cannot establish identity. Verification concerns the logical values before any new transformation, including implicit zeros. A change in text layout or in the sign of zero is immaterial.

For a screened cohort, keep the identity of the entire original count matrix with the initial pass. A cleaned pass identifies its own matrix and the original positions of its columns. A reference to the initial record binds the two without copying the original counts. A cleaned subset by itself cannot verify the values of removed columns.

An integer identifier and a string containing the same digits remain distinct. Labels retain their spelling, type and order. Missing explicit labels cannot be inferred from expected positions. Swapping two named specimens changes the ordered identities even when their spectra coincide. For unnamed identical columns, the original positions are the limit of what the data can establish.

### Diagnostic verification

Within a pass, ranks that give the same panel share the entire vector of per-specimen prediction losses. A screen's proposals follow from its component traces. A standalone screen never removes specimens. File checksums, agreement between fields and the identity of supplied matrices are separate checks. Validating the numerical attribution of named signatures requires the original catalog and observations.

Integer counts, burdens, positions and seeds survive storage exactly. Real values retain sufficient precision to recover their original binary64 values, including at selection boundaries. For machine-readable text, use the shortest representation that round-trips through the intended reader. Round only for display. Decimal digits read directly as an integer preserve seeds above $2^{53}$ that could otherwise change in floating point.

A useful round-trip experiment uses a two-pass cohort with mixed integer and string identifiers, a nondefault burden multiplier, a fixed embedding dimension and seed $2^{64}-1$. The recovered settings, original positions, per-rank retention, selected components, removals and matrix identities agree with the original analysis. A changed count, a renamed specimen or a permutation of columns with their labels fails the corresponding identity check.

Further checks cover seeds $0$ and $2^{63}+1$, and replay of an automatically generated seed. Zero is an explicit seed. Negative integers, $2^{64}$, booleans and floating-point arguments are invalid. Changing the worker count in a fixed numerical environment can change execution metadata but leaves the scientific decisions unchanged. Check decisions at filter and screening thresholds after reload. Test that an interrupted publication cannot be read as a completed analysis and that a retry yields one consistent result.

### Distinguish sampling depth from fitting scale

The original total determines how many mutations are drawn. The transformed total determines how much weight the counts carry during fitting. Rescaling after the draw cannot restore information lost during resampling.

| Situation worth flagging | Consequence |
|---|---|
| Some positive sample totals round to zero trials | Every replicate has an empty resampled column for each such sample. Only the floor contributes to that column of $Z$. Its original counts still enter the final exposure fit. If every total rounds to zero, preparation fails. |
| Every sample rounds to one trial and at least one has multiple positive channels | The input may contain proportions. Each resampled spectrum occupies just one channel. A genuine one-mutation sample already occupies one channel. |
| Burden rescaling is disabled and either normalization is enabled or every observed burden is at most one | Small counts give the Gaussian prior greater weight relative to the count likelihood. At still smaller scales, different entries below $\epsilon$ become identical during fitting. |

For example, both $(0.8,0.2)^\top$ and $(80,20)^\top$ give the same sampling probabilities. The first produces one draw and the second produces 100. Supplying original counts and requesting normalization **after** resampling preserves the original number of trials. If only proportions are available, disabling resampling preserves the supplied mixture but cannot recover the original mutation burden or its sampling uncertainty. Exposures fitted to proportions are in proportion units.

### Report the evidence behind each consensus

At each rank, the number of converged fits among all $R$ replicates and among the $R_K$ retained replicates answer different questions. For example, if 18 of 20 fits converge but only 10 of 12 retained fits converge, both fits that reached the iteration cap contributed to the consensus. A selected consensus that includes such fits carries a warning. They remain eligible under Section 5.

An automatic search also flags ranks with only one retained fit. The silhouette of one is assigned by convention and provides no evidence of agreement across independent fits. A fixed-rank run makes no comparison with other ranks.

Convergence measures changes in the objective, coordinates and predictors. When different parameter values produce nearly the same predicted counts, small accepted steps can occur far from the optimum. Similar profiles may also permit quite different allocations of mutations between signatures. To assess this uncertainty, repeat discovery with independent seeds, compare selected ranks, match profiles by cosine distance and examine the corresponding exposures sample by sample. Inspect reconstructions alongside exposures, particularly when the least-squares solution is nonunique. Neither convergence nor stability establishes a biological origin for a signature.

### A complete fixed-rank experiment

Consider original count columns $(6,2)^\top$ and $(2,6)^\top$. The experiment fixes rank 1 and uses three replicates with catalog columns $(0.8,0.2)^\top$ and $(0.2,0.8)^\top$. The following bootstrap columns replace random draws for this calculation.

| Replicate index | Bootstrap columns | First entry of $W$ | Original-count total error |
|---|---|---:|---:|
| 0 | $(6,2)^\top$, $(2,6)^\top$ | 0.5 | 2.092992575058 |
| 1 | $(6,2)^\top$, $(4,4)^\top$ | 0.625 | 2.764105078379 |
| 2 | $(7,1)^\top$, $(7,1)^\top$ | 0.875 | 11.299413987606 |

Rescaling multiplies each draw by 2.5. Each direct solution has $A=(20,20)$ and a profile equal to the pooled channel fractions. All three return zero iterations. The median plus five median absolute deviations is about 6.119667595. Replicates 0 and 1 survive. Their consensus has support 2, silhouette 1 and $W=(9,7)^\top/16$. Projecting the original columns by NNLS gives $H=(544,480)/65$ and total error $2.252203763794$. The displayed errors have an absolute tolerance of $10^{-10}$.

Matching gives weights $(29,19)^\top/48$ on the two catalog columns. Both references enter the panel. With one training channel, each reference gets half the training counts. The predicted count in the other channel is the training count multiplied by $(0.2/0.8+0.8/0.2)/2=2.125$. For the first specimen the two directions predict 12.75 counts against 2 observed and 4.25 against 6 observed. The only candidate rank has mean channel deviance about $14.729$.

The sparse KL refit uses both channels together and gives named exposure columns $(22,2)^\top/3$ and $(2,22)^\top/3$. Each sums to the observed burden of eight.

### A complete two-pass experiment

The four columns are $x,y,x,x$ in that order, where $x=(3,1)^\top$ and $y=(1,3)^\top$. Both passes test ranks 1 and 2 with two replicates each, a minimum of two iterations, a cap of three and a check every iteration. Set one start and zero restart medoids. Supply three catalog columns, $(0.435,0.565)^\top$, $x/4$ and $y/4$, in that order. Both replicates of a rank use the same supplied bootstrap. Only rank two uses supplied initial profiles and zero starting embeddings.

- **Initial pass.** Every bootstrap column is $(2,2)^\top$. Pooling gives rank one $(1,1)^\top/2$. Rank two starts at $(49,15)^\top/64$ and $(15,49)^\top/64$.
- **Cleaned pass.** Every bootstrap column is $x$ and both supplied rank-two profiles equal $x/4$.

Every transformed burden is 20. The four pooled solutions use zero iterations. The four rank-two fits converge on iteration 2 with unchanged starting profiles and variance $\epsilon$. Both replicates survive at every rank. Initially rank one matches the first reference. Rank two matches the second and third. The mean channel deviances are about 5.72140 and 5.64118 respectively, so rank two wins. The named refit assigns all four counts of each tumor to its exact reference. The screen instead uses the de novo NNLS exposures. In the component order of the starting profiles, these are $(66,2)^\top/17$ for $x$ and $(2,66)^\top/17$ for $y$.

The second component's Gini falls from $2/3$ to zero on removal of original position 1. Both ranks are tested again. The cleaned rank-two profiles are identical. Both ranks match only the second reference and have zero channel loss. Rank one wins the tie. The survivors have original positions $(0,2,3)$, profile $x/4$, exposures $(4,4,4)$ and zero final error to within $10^{-10}$. The two pass identities can be verified separately. No additional Gini screen occurs.

### Comparing independent estimates

**Fixed inputs.** Hold the original counts, catalog, supplied resamples, starting profiles, embeddings and channel partitions fixed. The [one-sweep example](#a-sweep-with-moving-embeddings) isolates numerical differences before convergence or grouping can amplify them. Compare continuous estimates with tolerances justified by their scales, then check discrete decisions separately.

Component order matters within an update. For unordered final solutions, minimum total cosine distance aligns profile columns. Apply the same permutation to exposure rows, supports and group scores. Keep channels, specimens and replicates in their original order. For nonunique exposures compare [reconstruction and optimality](#mathematical-consistency-checks) and report any different screening outcomes.

**Seeded replay.** Hold the generator, stream assignment, sampling order and numerical environment fixed. Compare the retained replicates, memberships, silhouettes, retained fraction, chosen rank, screening decisions and any second discovery across worker counts. Tied merges or nonunique exposure estimates can limit a replay claim.

**Independent sampling.** Check distributions over prespecified repetitions. For example, for a column with probabilities $p$ and $n$ trials, the mean and covariance of resampled counts should agree with $np$ and $n(\mathrm{diag}(p)-pp^\top)$ within Monte Carlo uncertainty. A study can assess sensitivity by repeating discovery on the same original data over several root seeds and reporting rank frequencies, aligned profile variation and removal frequencies together with convergence and any search limits. An iteration cap may contribute to variation. These repetitions are separate from a single discovery.

### Scientific context

[Jin, Geiger and colleagues](https://doi.org/10.64898/2026.09.14.751548) developed the Cornet model and fitting algorithm described in Sections 2–4. [Sonata](https://github.com/parklab/Sonata) is their implementation. The [MuSiCal paper](https://www.nature.com/articles/s41588-024-01659-0) describes the background for cohort screening. The equations, conventions and examples here define Libretto’s experiment independently.

## Reference reproducibility

The mathematical calculation on fixed draws and the sampling distributions are part of the method. Reproducing a particular sequence from its seed is a separate, more restrictive comparison. The conventions below describe one reference experiment. They do not require any particular programming language or numerical library.

### Random streams and draw order

The reference uses PCG64 with the seed mixing and distribution samplers of NumPy 2.5.5. The root is the recorded unsigned 64-bit integer. The SeedSequence convention combines it with a spawn key $(0,K,r)$ for zero-based replicate $r$ of rank $K$. The first start continues the replicate stream. Additional starts $s=1,2,\ldots$ use $(2,K,r,s)$. Restarts reuse the original count draw and consume no new initializations. Channel permutations use their separate seed directly. A second cohort pass restarts the streams from the same root.

1. When resampling is enabled, specimens are visited in input order. The positive channels start in input order with the first maximum exchanged with the last positive channel, as in [the sampling example](#reuse-the-sampling-distributions). A single occupied channel receives all trials without consuming a draw. The sampled counts are restored to the original channel order.
2. Each ordinary iterative start draws one Dirichlet vector per component in component order. Rank-one discovery skips profile and embedding draws.
3. Standard normal embedding draws visit signature rows followed by specimen rows, in dimension order within each row.

For controlled replay, each supplied matrix replaces its draw without consuming random numbers. Exact replay also depends on the sampling algorithms, ties in clustering, the numerical environment and the order of floating-point reductions. Where these differ, the supplied experiments separate a change in random draws from a change in the calculation.

### Ties in grouping and alignment

Number pooled columns in replicate order and then component order. Among assignments of exactly minimum total cost, take the lexicographically first tuple of assigned column indices in row order. The medoid supplies the rows. Order aligned groups by the first retained fit’s columns, even if the anchor is a different fit.

If each row’s first minimum-cost column is distinct, these choices attain the sum of the row minima. Every optimum must therefore attain every row minimum, so the choice is also lexicographically first. A column collision requires solving the assignment problem.

**A tie with distinct pairwise distances.** Divide each of these ordered columns by 16.

| A | B | C | D |
|---|---|---|---|
| $(1,2,3,5,5)$ | $(1,3,3,3,6)$ | $(4,2,2,2,6)$ | $(6,3,3,1,3)$ |

The cosine distances in order AB, AC, AD, BC, BD, CD are $(3,10,23,6,19,8)/64$. Aligning the fit (A, B) to (C, D) gives total cost $29/64$ for either assignment. Reference replay pairs A with C and B with D.

### Gini boundary arithmetic

For the [screening examples](#worked-screen-and-verification), use the stably sorted prefix. Form the numerator $u$ by rounding each weighted product to binary64 before summing. For the denominator $v=m(\sum_i y_i)$, sum the ratios first and multiply once by the prefix length. Both sums proceed from first to last in binary64. For $v\geq2^{-1022}$ the reference evaluates $(1/v)u$. For $0<v<2^{-1022}$ it evaluates $u/v$ directly to avoid reciprocal overflow. A zero denominator leaves the Gini undefined.

The reciprocal product and direct division can disagree in the last bit. The two examples with exposures $(0,0,11,154)$ use the reference arithmetic to distinguish those cases. Other documented reductions can agree mathematically while making a different decision at equality. No additional tolerance enters the scientific threshold.
