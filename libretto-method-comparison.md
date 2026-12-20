# How Cornet and Libretto differ

[How Libretto works](how-libretto-works.md) · [Timing a single fit](#timing-a-single-fit) · [PCAWG comparison](#discovery-on-nine-pcawg-cohorts) · [Sources and versions](#sources-and-versions)

**Sonata and Libretto fit the same correlation-aware model and update its parameters in the same order.** Their numerical solvers, stopping rules and random draws can affect both runtime and the estimates they return. Even when the workflows select the same number of signatures, the profiles and exposures can differ.

Hu Jin, Benedikt Geiger and colleagues developed [Cornet](https://doi.org/10.64898/2026.09.14.751548). [Sonata](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L16-L61) implements a single fit. [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L747-L763) calls Sonata for each replicate, then filters the fits, combines their profiles and selects the number of signatures.

Libretto includes an independent, from-scratch reimplementation of the [Cornet fitting algorithm](README.md#original-methods). Its new catalog workflow adds medoid restarts, one-to-one alignment of profiles, rank selection by channel prediction and sparse KL matching and refitting. This report compares MuSiCal’s `DenovoSig(method="cornet")` with Libretto’s `discover()`, including the options available when no catalog is supplied.

**Scope of the measurements.** The [PCAWG comparison](#discovery-on-nine-pcawg-cohorts) used the earlier single-start workflow, an iterative rank-one fit, no medoid restarts, hierarchical consensus and consistency selection. The numerical results below describe that experiment. Libretto now pools counts directly at rank one, tries several starts at higher ranks and can select a rank from matched catalog panels.

| Question | Cornet via MuSiCal and Sonata | Libretto |
|---|---|---|
| [Where does the solver run?](#where-python-enters-the-fitting-loop) | Python loops over vectors. Each vector gets a SciPy optimizer call with compiled numerical routines. | One call per iterative fit runs all fitting iterations in compiled code. |
| [How is a Newton direction found?](#how-the-numerical-solvers-differ) | Builds the curvature matrix and uses conjugate gradient, which can stop at an approximate direction. | Accumulates one triangle of the same matrix and solves directly by Cholesky factorization. |
| [How is the step length chosen?](#how-the-solvers-choose-a-step-length) | SciPy's Wolfe line search checks both the improvement and the slope at the trial point. | Armijo backtracking starts with the full step and halves it until the improvement is sufficient. |
| [When is the signature baseline updated?](#why-the-update-order-matters) | Before fitting either set of vectors. Algorithm 1 in the preprint adjusts it later. | Same order as Sonata. |
| [How often are all signature–tumor interactions computed?](#which-matrix-products-repeat-during-a-sweep) | Three times per sweep for offsets and activities. | Once per sweep for those same operations. |
| [When can a fit stop early?](#what-counts-as-convergence) | Once the minimum iteration count and objective-change test are satisfied. | Also requires both vector passes to have converged in the latest iteration. |
| [Does the same seed give the same fit across packages?](#why-matching-seeds-can-give-different-fits) | Not necessarily. MuSiCal seeds NumPy's global generator for each replicate and passes a separate seed to Sonata. | Uses a dedicated generator per replicate for resampling and initialization. |
| [What do the reported exposures mean?](#which-estimates-are-returned) | MuSiCal refits contributions to the original counts after Sonata fits the latent activities. | Refits the same counts and checks which coefficients are positive. Detailed fits also preserve the latent model. |
| [How is rank selected?](#how-the-workflows-combine-fits-and-choose-a-rank) | Evaluates the clustering of retained profiles at each candidate group count. | Without a catalog, defaults to the same decision rule. With a catalog, minimizes channel prediction deviance for matched panels. |
| [How long did one fit take?](#timing-a-single-fit) | Median 442 ms for 100 sweeps at rank four on a synthetic 96 × 17 matrix. | Median 3.2 ms after warm-up on the same matrix. |
| [How closely did the results agree?](#discovery-on-nine-pcawg-cohorts) | Provides the reference ranks, profiles and exposures for nine PCAWG cohorts. | Same selected rank in five cohorts with independent draws and seven with shared draws and common postprocessing. |

## Where Python enters the fitting loop

A signature vector $u_k$ describes how a mutational signature tends to co-occur with others. A tumor vector $v_n$ describes which combinations are favored in one tumor. These vectors form the rows of the matrices $U$ and $V$. Fitting each vector is a small optimization problem. One complete iteration, or **sweep**, updates every signature vector and then every tumor vector.

**In Sonata, Python controls the loop over tumors.** The precise sequence is visible in three places.

1. [`SignatureNMF.fit`](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/signature_nmf.py#L258-L285) runs the outer iteration in Python. Each sweep calls [`Cornet._update_parameters`](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L276-L288).
2. [`update_sample_embeddings`](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L234-L260) loops over tumors in Python. For each tumor it passes that tumor's current vector and allocated counts to `update_embedding`. The [signature pass](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L207-L232) has the same structure.
3. [`update_embedding`](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L339-L395) sets up the objective, gradient and Hessian functions and calls [`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-newtoncg.html) with `method="Newton-CG"`. When SciPy returns, Sonata takes the fitted vector, adjusts very small coordinates and writes the vector back before proceeding to the next tumor.

So **where does execution return to Python?** During one solve, SciPy's [Python Newton-CG loop](https://github.com/scipy/scipy/blob/v1.18.0/scipy/optimize/_optimize.py#L2106-L2185) requests numerical evaluations. Sonata's Python functions call Numba-compiled routines for the [objective](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L176-L230), [gradient](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L233-L281) and [Hessian](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L284-L336). Each routine returns its result to Python. The outer tumor loop itself is already in Python. The number of evaluations within one optimizer call depends on the steps taken.

**In Libretto, Python calls the fitting loop once per start or restart.** [`run_fit`](src/libretto/optimizer.py#L600-L641) prepares the starting values and calls the Numba-compiled solver. The [sweep loop](src/libretto/optimizer.py#L446-L519), both [vector passes](src/libretto/optimizer.py#L306-L385), the Newton steps and the line search all run within that call. On completion, Python has the fitted profiles, activities, vectors, offsets, variance and convergence diagnostics. [Scoring and exposure refitting](src/libretto/optimizer.py#L555-L597) follow separately.

### Why the number of calls matters

Consider six signatures and 1,000 tumors. [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/cornet.py#L99-L101), [Sonata](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L58-L61) and [Libretto](src/libretto/optimizer.py#L618-L622) all set the vector dimension equal to the number of signatures by default. Here $D=6$. Both passes cover the same 6,000 signature–tumor pairs, but divide the work differently.

| Pass | Vectors updated | Other vectors used in each update | Size of each Newton system |
|---|---:|---:|---|
| Signatures | 6 | 1,000 tumors | $6 \times 6$ |
| Tumors | 1,000 | 6 signatures | $6 \times 6$ |

Over 2,000 sweeps, Sonata makes **2,012,000 calls to SciPy's optimizer** for this fit, $(6+1{,}000)\times 2{,}000$. Two million of those calls update tumor vectors, each against just six signature vectors. Libretto performs the same number of vector updates inside one compiled fit. Even a small fixed cost for setting up an optimizer, passing arguments and returning results accumulates over millions of updates.

Libretto [allocates working arrays once per fit](src/libretto/optimizer.py#L446-L465) and shares the same space between the two passes. Its row solver reads the embedding dimension at runtime. Changing the dimension alone requires no additional compilation. The number of calls explains why overhead matters, but cannot predict a speed ratio by itself.

**What can the compiler cache safely?** Libretto keeps each compiled kernel and the Libretto helpers and constants it calls in the same source file. Numba can then see a change to a helper when checking the source of its caller. An [automated test](tests/test_numba_cache.py) checks these dependencies. The cache holds compiled code. Each fit still constructs its own numerical state. Use a [fresh cache](docs/performance.md) when changing compilers or environments.

## How the numerical solvers differ

The [Cornet supplement](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=28) reports using Newton conjugate gradient and allows other optimizers. [Sonata supplies SciPy with the full Hessian](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L375-L392), the matrix of second derivatives. Libretto uses the same derivatives but builds only the half of the symmetric matrix needed for a direct solve.

### What happens in one Newton step

Let the rows of $L$ be the $m$ vectors held fixed while updating one vector of dimension $D$. For a tumor update, these are the signature vectors. Let $\rho$ contain the current expected activities and $\tau$ be the shared vector variance. Both solvers seek an ascent direction $p$ given the gradient $g$ and negative Hessian $B$ of the [conditional problem](how-libretto-works.md#why-newtons-method-is-practical-here).

$$
Bp=g,\qquad B=L^\top \mathrm{diag}(\rho)L+I_D/\tau.
$$

The Gaussian model contributes $I_D/\tau$. For positive variance this makes the matrix positive definite in exact arithmetic, even when two signature vectors are nearly identical.

**Sonata** [precomputes an outer product for each fixed vector](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L217-L260) once per pass. Its [Hessian routine](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L324-L336) takes a weighted sum of these matrices using the current rates. For six coordinates, it fills 36 entries. SciPy then [multiplies the assembled matrix by trial directions](https://github.com/scipy/scipy/blob/v1.18.0/scipy/optimize/_optimize.py#L2122-L2138) to refine the Newton direction. Each conjugate-gradient product works on the small matrix already in memory, so it can proceed without revisiting the cohort.

**Libretto** [accumulates the gradient and curvature together](src/libretto/optimizer.py#L307-L345). It processes two consecutive contributions at a time in their original order and handles an odd last contribution separately. At dimension six it fills $6 \times 7 / 2 = 21$ distinct entries. A [Cholesky factorization and two triangular solves](src/libretto/optimizer.py#L195-L236) give the direction. Libretto solves each forward equation as soon as the corresponding factor row is ready. If the factorization or direction is unreliable, Libretto [adds diagonal damping and retries](src/libretto/optimizer.py#L195-L259), with a scaled gradient as a fallback.

**The directions can differ before either line search starts.** SciPy's Newton-CG is an inexact Newton method. It [can stop the inner solve early](https://github.com/scipy/scipy/blob/v1.18.0/scipy/optimize/_optimize.py#L2112-L2128) when the residual $r=g-Bp$ satisfies

$$
\lVert r\rVert_1 \le \min\bigl(0.5,\sqrt{\lVert g\rVert_1}\bigr)\lVert g\rVert_1.
$$

For example, take $B=\mathrm{diag}(2,5)$ and $g=(1,1)$. The first conjugate-gradient step gives $p=(2/7,2/7)$. Its residual has absolute values summing to $6/7$, below the threshold of 1, so SciPy stops the inner solve. The undamped direct solve gives $(1/2,1/5)$. Changing the step length alone cannot turn one direction into the other.

Both spend $O(mD^2)$ work assembling the curvature for a vector. Sonata can reuse the outer products, at the cost of storing $mD^2$ values. Libretto forms the weighted contributions as it goes. Once the matrix is assembled, a dense conjugate-gradient product costs $O(D^2)$ and may repeat several times. Direct factorization costs $O(D^3)$. Small dimensions make a direct solve attractive. The balance changes with dimension and with the number of products required.

### Which calculations can be reused?

The gradient for signature $k$ has a part fixed by the provisional counts $C_{kn}$ allocated to that signature in tumor $n$. The remaining terms depend on the current signature vector $u_k$ and its predicted rates $\rho_{kn}$. The tumor vectors $v_n$ stay fixed during this pass.

$$
g_k =
\underbrace{\sum_n C_{kn}v_n}_{\text{fixed throughout the pass}}
-\underbrace{\left(\sum_n \rho_{kn}v_n+u_k/\tau\right)}_{\text{changes with the signature vector}}.
$$

**Both implementations reuse the fixed term.** [Sonata computes it once for each vector](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L363) before invoking SciPy. [Libretto computes it for the whole pass](src/libretto/optimizer.py#L493-L504) with one matrix multiplication, $CV$. It then uses $C^\top U$ for the tumor pass with the updated signature vectors.

### How the solvers choose a step length

Even if both solvers choose the same direction $p$, they can move different distances along it. For a tumor or signature vector $x$, the line search chooses a step length $\gamma$ for the update $x+\gamma p$. Let $f(x)$ be the conditional objective being maximized and $g$ its gradient at $x$.

**Sonata uses SciPy's [Wolfe line search](https://github.com/scipy/scipy/blob/v1.18.0/scipy/optimize/_optimize.py#L2168-L2185).** A step can improve the objective enough to pass the first test but still be too short if the objective is rising steeply at the trial point. Checking that slope requires a gradient at the trial point. Sonata's separate objective, gradient and Hessian routines each recompute dot products and rates when called.

**Libretto uses [Armijo backtracking](src/libretto/optimizer.py#L345-L383) within a safeguarded Newton method.** It tries the full step first ($\gamma=1$), then halves the step length after each rejection. It accepts the first trial with a finite gain that satisfies the Armijo sufficient increase condition

$$
f(x+\gamma p)-f(x) \geq 10^{-4}\gamma g^\top p.
$$

The left side is the actual gain. The slope at the starting point predicts a gain of $\gamma g^\top p$ for this step. Libretto requires at least **0.01% of that predicted gain**. It needs no new gradient to test a trial step.

Libretto reuses the [log rates and rates stored during differentiation](src/libretto/optimizer.py#L321-L375). It computes each change in log activity, $\gamma L_i p$, as it evaluates that trial. An accepted full step needs one pass and no extra array of predictions. Each retry repeats the dot products. For small changes $u$, a [short series](src/libretto/optimizer.py#L262-L268) evaluates $e^u-1-u$. Computing the gain directly preserves precision near convergence, when subtracting two nearly equal objective values can obscure a small improvement.

Libretto rejects a trial if any proposed log rate exceeds 700. If a step is so small that every coordinate rounds back to its current value, Libretto treats that vector as converged. If it rejects all [80 trials](src/libretto/optimizer.py#L345-L383), including the full step, it raises an error.

## Why the update order matters

The [preprint](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=29) places the baseline adjustment later in the sweep. Lines 9–13 of Algorithm 1 update the signature and tumor vectors, then their shared variance, then the signature baselines and tumor offsets. [Sonata](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L262-L288) and [Libretto](src/libretto/optimizer.py#L466-L513) follow the same sequence as each other.

| Stage of a sweep | Cornet preprint, Algorithm 1 | Sonata and Libretto |
|---|---|---|
| Before allocating counts | Use tumor offsets initialized at line 6 or updated at the end of the previous sweep. | Adjust tumor offsets and calculate the latent activities. |
| After allocating counts | Fit both sets of vectors with the existing signature baselines. | Adjust the signature baselines, then fit both sets of vectors. |
| After the vector updates | Update the variance, both sets of offsets and the profiles. | Update the variance and the profiles. |

**Reading Algorithm 1.** The preprint stores vectors in columns. This report stores them in rows and uses the notation of [How Libretto works](how-libretto-works.md#how-cornet-models-co-occurrence).

| Quantity | This report | Algorithm 1 |
|---|---|---|
| Signature and tumor vectors | $u_k$, $v_n$ | $\ell_k$, $u_d$ |
| Signature baseline and tumor offset | $a_k$, $b_n$ | $\alpha_k$, $\beta_d$ |
| Shared variance | $\tau$ | $\sigma^2$ |
| Vector dimension | $D$ | $m$ |
| Counts allocated to signature $k$ in one tumor | $C_{kn}$ | $\sum_v x_{vd}\phi_{vkd}$ |

In Algorithm 1, $D$ counts tumors. In the Newton system above, $m$ counts the vectors held fixed for one solve.

### Why adjust the baseline first?

In the [shared model](how-libretto-works.md#how-cornet-models-co-occurrence), the expected activity of signature $k$ in tumor $n$ is

$$
\log A_{kn}=a_k+b_n+u_k^\top v_n.
$$

The baseline $a_k$ controls a signature's overall abundance. The tumor offset $b_n$ accounts for mutation burden. The interaction $u_k^\top v_n$ allows a particular signature to be unusually active in particular tumors.

Suppose the model expects 100 mutations from a signature across the cohort and the new allocation gives it 120. A baseline adjustment can account for the entire increase in the **total** by multiplying every rate for that signature by 1.2. The vector update then sees which tumors received more or fewer mutations than that common adjustment predicts.

Let $S_k=\sum_n C_{kn}$ be the allocated total and $R_k=\sum_n A_{kn}$ the expected total just before the correction. With the other parameters and allocations fixed, adding $d$ to the baseline changes the [objective for this allocation](https://www.biorxiv.org/content/10.64898/2026.09.14.751548v1.full.pdf#page=28) by

$$
\Delta_k(d)=S_k d-R_k(e^d-1).
$$

The derivative is $S_k-R_k e^d$, so the optimum is $d=\log(S_k/R_k)$. The residuals now sum to zero across tumors. Sonata and Libretto make this correction using the incoming vectors. As the vectors move, the expected total can move away from the target again. The preprint makes the same correction using the newly fitted vectors.

### Does the order save work within a sweep?

**There is no general saving.** Adjusting the baseline first can move the conditional optimum closer to the current vector or farther away. Consider the [two-channel profiles](how-libretto-works.md#a-worked-example-with-two-channels) $(0.75,0.25)$ and $(0.25,0.75)$. The model initially expects five mutations from each signature in each tumor. Each tumor has ten mutations, so adjusting the tumor offsets leaves those rates at five. Both signature vectors start at zero. The tumor vectors have one coordinate each, zero and one respectively. Only the second tumor then contributes to the first signature's initial gradient, by its allocated count minus its expected count.

| Tumor spectra | Allocated to signature 1 | Initial gradient in Algorithm 1 | Initial gradient in both implementations |
|---|---|---|---|
| $(7,3)$ and $(7,3)$ | 6 and 6 | $6-5=1$ | $6-6=0$ |
| $(9,1)$ and $(5,5)$ | 7 and 5 | $5-5=0$ | $5-6=-1$ |

Both cases have the same pooled mutation spectrum and the same baseline correction. In the first, raising both rates from five to six resolves the discrepancy. In the second, the same adjustment raises the second tumor's rate even though five was already correct. A zero gradient in exact arithmetic means that vector already maximizes its conditional objective.

The order can change how many steps a solve needs without changing the size of the Newton system. **Update order cannot explain a speed difference between Sonata and Libretto.** Both adjust the baseline first and hold it fixed throughout the vector solve.

## Which matrix products repeat during a sweep?

Both programs adjust each tumor's total at the start of a sweep. They differ in **how often they compute the same quantities** before the vectors change.

Let $T_n$ be the tumor's total count after the numerical floor, $G=UV^\top$ the matrix of signature–tumor interactions and $s_{kn}=a_k+G_{kn}$. The offset and activities share the same exponential weights.

$$
b_n=\log T_n-\log\sum_j e^{s_{jn}},
\qquad
A_{kn}=T_n\frac{e^{s_{kn}}}{\sum_j e^{s_{jn}}}.
$$

| Calculation in an ordinary sweep | Sonata | Libretto |
|---|---|---|
| Form $G$ before fitting the vectors | Three products, one each for [tumor offsets](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L164-L173), [activities](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L11-L25) and [signature baselines](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L127-L132). | [One product](src/libretto/optimizer.py#L447-L497) shared across all three updates. |
| Calculate the offset and activities | Computes exponentials for the offset, then evaluates the adjusted rates separately. | [Rescales the same weights in place](src/libretto/optimizer.py#L469-L485). |
| Divide observed by predicted counts | Forms the ratio for [allocation](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L29-L52) and again for the [profile update](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_nmf.py#L202-L217). | [Keeps the ratios](src/libretto/optimizer.py#L412-L445) until the profile update has used them. |

The ratio can be reused because the two operations use the same profiles and the same stored activities. At six signatures and 1,000 tumors, sharing $G$ saves two calculations of 6,000 dot products apiece in every sweep. These counts exclude the separate calculations inside the vector solver.

There is also a numerical difference. Sonata exponentiates the unshifted scores in the offset sums. Libretto subtracts the largest score before exponentiating and accounts for that shift in the log offset. With scores of 1,000 and 999, the ratio of the two weights is perfectly well defined even though their individual exponentials overflow ordinary double precision. The shifted calculation uses scores of zero and $-1$. [Libretto makes a similar adjustment for the signature baselines](src/libretto/optimizer.py#L486-L497). This example illustrates the offset calculation alone. The [initial objective](src/libretto/optimizer.py#L451-L461) still requires finite unshifted rates.

Both implementations keep the activities from the beginning of a sweep for its profile update and objective check. By the time they check the objective, they have updated the signature baselines, vectors, variance and profiles. Those stored activities can therefore differ from the rates implied by the final vectors and offsets.

One more calculation stays constant for an entire fit. The Poisson log likelihood contains a log-factorial term determined solely by the prepared counts after flooring at $2^{-23}$. [Sonata evaluates it at each objective check](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_nmf.py#L138-L161). [Libretto computes it once](src/libretto/optimizer.py#L455-L463) and [reuses it at each check](src/libretto/optimizer.py#L504-L511). Keeping the term matters because the relative stopping test depends on the absolute value of the objective.

## What counts as convergence?

**A nearly unchanged objective can stop Sonata while Libretto continues.** This can matter for a weak signature whose contribution is still shifting in a handful of tumors. Those shifts may make little difference to an objective summed over the whole cohort.

### When one vector stops

Both [Sonata](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L244-L260) and [Libretto](src/libretto/optimizer.py#L498-L501) allow up to **three Newton iterations per tumor per sweep**. For a signature, [Sonata](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L217-L232) leaves the limit to SciPy. [SciPy 1.18.0](https://github.com/scipy/scipy/blob/v1.18.0/scipy/optimize/_optimize.py#L2090-L2095) allows $200D$ by default, or 1,200 at dimension six. Libretto allows 100. These are ceilings. A vector can finish much earlier.

Both solvers test whether the sum of absolute coordinate changes is at most $10^{-5}D$. Sonata uses [SciPy's default tolerance](https://github.com/scipy/scipy/blob/v1.18.0/scipy/optimize/_optimize.py#L2001-L2004), which Newton-CG [multiplies by the dimension](https://github.com/scipy/scipy/blob/v1.18.0/scipy/optimize/_optimize.py#L2090-L2095). For a changed, accepted step, [Libretto also requires](src/libretto/optimizer.py#L345-L385) the largest absolute change in any affected log activity to be at most $10^{-5}D$. A small move in a signature vector can have a large effect in a tumor whose vector has a large coordinate.

After a solve, [Sonata](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L385-L395) raises the magnitude of every nonzero coordinate smaller than $2^{-23}$ to that threshold, preserving its sign. [Libretto](src/libretto/optimizer.py#L271-L298) evaluates the proposed changes together and accepts them only if the conditional objective does not decrease. Both preserve exact zeros.

### When the whole fit stops

[MuSiCal's Cornet stopping settings](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L39-L48) and [Libretto's defaults](src/libretto/settings.py) match. Both check the objective every ten sweeps, allow early stopping from sweep 2,000, use a relative tolerance of $10^{-8}$ and cap fitting at 20,000 sweeps. [Calling Sonata directly](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L30-L39) uses different defaults, including a 500-sweep minimum, a 10,000-sweep cap and tolerance $10^{-7}$.

- **Sonata** [takes the vector returned by SciPy](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/_utils_cornet.py#L385-L395) and [checks the relative change in the full objective](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/signature_nmf.py#L261-L285) at each scheduled check. It divides by the magnitude of the previous objective. Once the minimum iteration count is reached, a small enough change suffices even if some SciPy calls ended without declaring success.
- **Libretto** [bounds the denominator below](src/libretto/optimizer.py#L504-L515) by $2^{-23}$ and requires every signature and tumor update in the latest sweep to have converged. If one tumor uses all three steps without satisfying the test, the fit continues unless it has reached the cap.

**Iteration counts can also mean different things.** The [MuSiCal wrapper](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/cornet.py#L153-L155) estimates the count by multiplying the number of recorded checks by the check interval. It labels a fit converged if that estimate is below the cap. With checks every ten sweeps and a custom cap of 2,005, a fit that exhausts the cap would be reported as 2,000 and converged. Conversely, a fit that first satisfies the test exactly at the default cap is labeled unconverged.

Libretto records the actual sweep count. It can report convergence at the cap only if a [scheduled check](src/libretto/optimizer.py#L504-L515) falls there and passes. A fit that exhausts the same 2,005-sweep cap with checks every ten sweeps returns `iterations=2005` and `converged=False`. Its last convergence check was at sweep 2,000. Libretto also evaluates the objective at sweep 2,005 to compare final fits, without testing convergence again.

Both workflows can retain capped fits in a consensus. [MuSiCal's `DenovoSig`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L832-L838) keeps the replicate matrices and discards the wrapper's iteration counts and convergence flags. The discovery result alone cannot identify which fits reached the cap. [Libretto reports and warns](src/libretto/discovery.py) about retained unconverged fits at every rank and identifies the selected consensus. A convergence flag describes the program's stopping rule. It cannot establish that the data distinguish two similar signatures.

## Why matching seeds can give different fits

[MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L518-L549) defaults to 20 replicates per candidate number of signatures, or rank. [Libretto](src/libretto/settings.py) defaults to 160 replicates with four starts per draw above rank one and up to four medoid restarts per survivor. To compare single-start searches, equalize `n_replicates` in MuSiCal and `replicates` in Libretto and set `starts=1, max_medoids=0`. Rank one in Libretto discovery still uses the pooled counts directly. Both resample mutations within each tumor using its rounded total as the number of draws. With positive integer counts, this preserves relative tumor burdens. Fractional totals of 0.4 and 1.6, for example, give zero and two draws. By default, both workflows rescale the sampled counts to a mean burden of ten times the channel count, or 960 for 96 channels, before flooring.

Three differences explain why matching integer seeds across packages can still give different starting problems.

1. **Different random streams.** [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L625-L663) seeds NumPy's global generator from the seed, rank and replicate index. After preparing the counts it [draws a separate integer seed for Sonata](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L747-L760). [Libretto](src/libretto/discovery.py) uses PCG64 with a [SeedSequence](src/libretto/discovery.py) keyed by `(0, rank, replicate)`. The same generator supplies resampling and the first initialization. Additional starts use `(2, rank, replicate, start)`. Replicate and start indices begin at zero.
2. **Different ways of drawing the bootstrap.** [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/utils.py#L258-L285) constructs the full channel probabilities on each replicate. [Libretto](src/libretto/optimizer.py#L28-L43) prepares them once, drops channels with zero probability and swaps the first maximum with the last positive channel, where the multinomial sampler assigns the remaining probability. [A tumor with a single occupied channel](src/libretto/optimizer.py#L69-L84) needs no random draw. Both target the same multinomial distribution for ordinary counts. They consume random numbers differently.
3. **Different draws before the vectors are initialized.** In random iterative fits, both discovery workflows start profiles uniformly on the probability simplex and vectors from independent standard normals. [Sonata's random initializer](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/initialization/methods.py#L89-L109) also draws provisional exposures. [Cornet discards those exposures](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/initialization/initialize.py#L343-L382) before drawing the vectors. Libretto [draws the profiles](src/libretto/optimizer.py#L113-L120) and then [the vectors](src/libretto/optimizer.py#L618-L622) directly. Standalone Sonata defaults to a singular-vector initialization, which MuSiCal overrides.

In a cohort with two similar mutation profiles, one resampled spectrum or starting mixture may favor a different split between them. Matching the seed alone cannot isolate the effect of the Newton solver. The [PCAWG control](#how-much-did-the-random-draws-matter) gave both solvers identical prepared counts, initial profiles and embedding vectors.

For that comparison, `li.fit(Y, k, X=X, draws={"P": P, "U": U, "V": V}, seed=42)` takes a prepared channel-by-tumor matrix `Y`, the original counts `X`, starting profile columns `P` and starting vectors in the rows of `U` and `V`. The [single-fit interface](src/libretto/discovery.py) skips bootstrapping and burden scaling. Passing `X` as `Y` without preprocessing would change the experiment.

## Which estimates are returned?

**Both discovery workflows refit the exposures on the original count scale.** The distinction between a fitted latent activity and a reported contribution applies to both. It is especially important when comparing a standalone Sonata fit with an analysis run through MuSiCal.

| Result | What it measures |
|---|---|
| [Sonata's `exposures`](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/signature_nmf.py#L101-L114) | Immediately after fitting, this matrix contains latent activities on the fitting scale, with tumors in rows. The fitted model also holds the offsets, vectors and variance. |
| [MuSiCal's Cornet wrapper](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/cornet.py#L136-L158) | `_H` contains the transposed latent activities. `H` contains a nonnegative least squares refit of the original counts against normalized profiles, with signatures in rows. The wrapper keeps the Sonata model only with `keep_model=True`. |
| [MuSiCal's `DenovoSig`](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L832-L838) | For rank `k` and replicate `r`, `_H_raw_all[k][r]` holds latent activities and `H_raw_all[k][r]` holds refitted contributions. The discovery result omits the wrapper's iteration count and convergence flag. |
| [Libretto's `fit()` and detailed replicates](src/libretto/discovery.py) | `A` contains the latent activities and `H` contains the refitted contributions, both with signatures in rows. Each iterative fit includes `U`, `V`, `a`, `b`, `tau` and the last sweep’s `row_steps` and `row_converged`. |
| [Libretto’s `discover()`](src/libretto/discovery.py) | Each rank keeps the consensus `W` and `H`. Its `replicates` give the iteration count, convergence, internal error, original-scale total and per-tumor errors, and warnings. With `detail=True`, `fits` also holds each replicate's winning fit. Pooled rank one has no embedding solve. |
| [Libretto with a catalog](src/libretto/catalog.py) | `match.B` describes each de novo profile as a mixture of references. `refit.E` gives counts allocated to references on the selected panel. These come from sparse KL fitting on the observed tumor spectra. |

**To compare latent activities**, save `model.exposures.T.copy()` immediately after Sonata's `fit()`. The first read of [`model.reconstruction_error`](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/signature_nmf.py#L139-L148) on a fresh fit [recomputes and replaces the exposures](https://github.com/parklab/Sonata/blob/50b72dce5ae536812b20e6ef1a173396c94c7862/src/sonata/models/cornet.py#L64-L82) using the final offsets and vectors. These values can differ from the activities stored at the start of the last sweep. MuSiCal's wrapper captures the earlier values, as does Libretto's `A`.

**To inspect the learned co-occurrence structure**, use Sonata directly or call MuSiCal's Cornet wrapper with `keep_model=True`. [`DenovoSig` uses the wrapper's default](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L747-L760) and discards the fitted model. For a cohort with at least two specimens, run `result = li.discover(X, min_rank=2, detail=True, seed=42)` and inspect `result.fits[0]` for the first replicate at the selected rank or `result.ranks[0].fits[0]` for the first rank tested. These are individual fits. Correlations between refitted contributions cannot recover the interaction covariance in the latent model.

[MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L132-L155) and [Libretto](src/libretto/selection.py) repeat the least squares fit after forming each consensus because the combined profiles can differ from any one replicate's profiles. A zero in Libretto's refitted exposures `H`, [written to `exposures.tsv` by the CLI](docs/files.md), means the refit can omit that profile in that tumor. A positive latent activity can coexist with that zero.

**Numerical differences can matter near a tie.** [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/nnls.py#L6-L15) passes the original count vector directly to SciPy's nonnegative least squares solver. [Libretto](src/libretto/optimizer.py#L555-L597) uses unscaled counts for ordinary inputs. It rescales extreme targets by a power of two when the absolute binary exponent returned by `frexp` for their maximum exceeds 256. For one profile the projection has a closed form. With several profiles, [Libretto's batch check](src/libretto/numerics.py) verifies the fitted coefficients across tumors using a common profile matrix. Libretto checks uncertain cases individually and can use exact arithmetic to settle a sign.

A tiny positive contribution and zero may reconstruct nearly identical counts. They can still change the cohort after [screening for outliers](docs/support.md). In a [four-tumor test](tests/test_exposure_signs.py), the second profile has contributions $(0,0,0,1024)$. Removing the last tumor leaves zero total exposure and an undefined Gini coefficient, so the screen stops. Three equal positive rounding errors would instead give a Gini of zero for the remaining tumors and could trigger removal. This is why Libretto checks support even when the residual is small. These checks occur during refitting and leave the relative objective tolerance in the Newton loop unchanged.

For the generalized Kullback–Leibler error used in filtering, [MuSiCal evaluates the expression directly](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/utils.py#L210-L224). [Libretto uses a series near equality](src/libretto/optimizer.py#L523-L552) to avoid losing small differences by subtraction.

## How the workflows combine fits and choose a rank

[MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L864-L895) and [Libretto](src/libretto/selection.py) filter on the original count scale by default. They compare the observed counts $X$ with the reconstruction $WH$, where $W$ holds normalized profiles and $H$ holds refitted contributions. Both retain replicates whose total generalized Kullback–Leibler error is at most five median absolute deviations above the median, regardless of convergence. MuSiCal pools the retained profiles, groups them by average linkage using cosine distance and averages each group.

### Additional decisions in Libretto

At ranks above one, each bootstrap enters filtering with the best final Cornet objective among its starts. After filtering, Libretto clusters the surviving **whole decompositions** using Ward linkage on distances from optimal one-to-one profile matches. It skips branches under 10% of all survivors when looking for well-separated groups. A split needs mean silhouette at least 0.50. Without a qualifying split it uses one overall medoid. Every survivor competes again from each selected medoid, with its original winner eligible. The filter runs once. [How Libretto works](how-libretto-works.md#why-choose-medoids-twice) gives an example with three outliers.

With a reference catalog, Libretto then aligns each winner to one overall medoid recomputed after restarts. Every survivor has equal weight in each profile mean. It matches that full consensus by sparse forward KL, takes the union of positive references and measures how well each panel predicts held-out channels. The minimum total Poisson deviance across tumors selects the rank. This uses 20 paired channel splits, a single consensus at every rank and no one-standard-error tolerance. The gap statistic and stability cutoffs have no vote in this decision.

The [catalog workflow](how-libretto-works.md#which-rank-predicts-the-other-channels) uses a fixed penalty per positive reference, 0.01 for matching and 0.001 for refitting the original counts. It can therefore return a different number of named references from the chosen de novo rank. These decisions are Libretto extensions. The historical comparisons below measured de novo estimates only.

### Consensus and rank selection without a catalog

With counts alone Libretto defaults to average linkage and the consistency rule.

Libretto [copies the profile unchanged](src/libretto/selection.py) if a group has one member or all its columns are identical. For other groups, it normalizes the average to sum to one. Avoiding even a redundant normalization can preserve an exact zero in the subsequent exposure refit.

The default selection rule asks whether the profiles recur stably and whether the pooled profiles support the proposed number of groups. [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L391-L419) and [Libretto](src/libretto/selection.py) prefer the largest rank satisfying both criteria. If no rank satisfies both, they try the largest consistent rank, then the largest stable rank, then the smallest rank tested.

- **Stable** means that the unweighted mean of group silhouettes is at least 0.7, the weakest group reaches 0.2 and at least 20% of replicates survived filtering. With only one retained fit both workflows assign unit silhouettes by convention. [Libretto warns](src/libretto/discovery.py) that this gives no evidence of agreement between fits in a rank search.
- **Consistent** means that the gap statistic for the pool favors as many groups as the candidate rank. This test can favor more groups than the highest rank fitted.

**Tied merges can change the selected rank.** To obtain $k$ groups from $M$ profiles, [Libretto](src/libretto/selection.py) takes the first $M-k$ merges in linkage order. It compares average pairwise distances using binary64 sums, with an [exact comparison](docs/linkage.md) of the stored distances when rounding could reverse the order. For an exact tie it chooses the lexicographically first pair of smallest original column indices. Pool order is replicate first, component second. [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L132-L155) asks SciPy's `fcluster` for at most $k$ groups. If ties yield too few, it uses `cut_tree`. At a tied height, these procedures can choose different merges. This affects the consensus profiles, their stability scores and the [dispersion used for rank selection](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/cluster.py#L148-L164).

A synthetic comparison illustrates the consequence. Starting with the same retained profiles and reference populations, MuSiCal selects three and Libretto selects four. Permuting only the order of the profiles in the first 19 rank-four fits makes both select three.

<details>
<summary>How the tie changed the result</summary>

The example uses five three-channel profiles. Each column below sums to one after division by 32.

| Channel | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| 1 | 13 | 18 | 1 | 1 | 1 |
| 2 | 18 | 7 | 30 | 13 | 1 |
| 3 | 1 | 7 | 1 | 18 | 30 |

At rank three, all 20 retained fits contain B, C and E in that order. At rank four, the first 19 contain **D, A, B, C**, and the last contains A, B, E, C. To isolate grouping, use the same 50 reference populations per rank, drawn from Libretto’s reference stream with seed 42 in ascending rank order.

At the cut for four groups, the distances A–C and D–E are equal. MuSiCal with SciPy 1.18.1 joins A with C, leaving groups of 40, 20, 19 and 1. The singleton’s silhouette is zero, below the default minimum of 0.2. Libretto joins D with E because D occurs first. All four groups have 20 members and the minimum silhouette is 0.964. The gap statistic favors three groups in MuSiCal and four in Libretto. At rank three both find three stable groups.

Now put **A, B, C, D** in each of the first 19 fits. In Libretto, A has the smallest index in the tie, so it joins C. Both workflows now leave E as a singleton and select rank three. These results illustrate why reproducible tie rules still require a defined input order.

</details>

For the optional [one-to-one matching methods](src/libretto/selection.py), Libretto aligns each fit to the first retained fit (`consensus="first"`) or propagates matches along a minimum spanning tree (`"mst"`). If the first minimum in every row of the cost matrix uses a different column, those choices already give the first optimal assignment. Otherwise the [assignment solver](src/libretto/selection.py) applies the Hungarian algorithm with an exact tie rule. The `medoid` alternative matches directly to the overall medoid of the final winners.

### Reference populations and the gap statistic

A reference population is a randomly generated collection of profiles used to estimate how tightly profiles might cluster by chance. In a consistency search over multiple ranks, both programs use 50 reference populations per rank above one for the [unlogged gap statistic](how-libretto-works.md#does-the-pooled-set-itself-suggest-this-rank). At rank one, [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L351-L359) and [Libretto](src/libretto/selection.py) assign one group without drawing references.

- [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/cluster.py#L114-L133) generates all populations up front. It [cuts each population's tree at each candidate group count](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/cluster.py#L148-L216), computes within-group distances and also calculates silhouettes and a log-gap curve. Its [default group count](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/cluster.py#L233-L235) uses the unlogged curve.
- [Libretto](src/libretto/selection.py) visits each merge once. If two groups of sizes $p$ and $q$ merge at average distance $h$, the new cross-group distances sum to $pqh$. Adding that contribution gives the information needed to update the dispersion without revisiting all pairs. Libretto [generates populations as needed](src/libretto/selection.py) and can evaluate several concurrently.

[MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L900-L925) and [Libretto](src/libretto/selection.py) use different random streams for these populations. Libretto also subtracts the observed dispersion from each reference curve before averaging, whereas MuSiCal averages the reference curves first. For a given partition the algebra agrees. Rounding and different reference draws can matter at a borderline group count.

For each group count $g$, Libretto draws on a single set of 50 reference trees. Each profile coordinate is uniform between that channel’s minimum and maximum over the observed pool. A [separate stream](src/libretto/discovery.py) keyed by `(1,)` supplies the draws across ranks. Libretto tries up to the smaller of the pool size and the highest tested rank plus five. It takes the first $g$ satisfying

$$
\operatorname{gap}(g) \ge \operatorname{gap}(g+1) - s(g+1),
$$

where $s$ is the population standard deviation of the reference differences multiplied by $\sqrt{1+1/50}$. If no count passes, it takes the highest count evaluated.

For a **fixed rank** of six, for example, [MuSiCal still calculates the group count](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L346-L375) before returning six. Libretto skips the reference populations and [reports a fixed selection](src/libretto/selection.py). Both return the requested rank, but MuSiCal supplies an additional diagnostic.

### One optional filter needs a different setting

In this MuSiCal revision, [`filter_thresh` defaults to 5](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L536-L540) for the median-deviation filter. [The same argument](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L874-L880) becomes a probability cutoff if `filter_method="error_distribution"` is selected. With multiple replicates, the [distribution filter](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L61-L82) requires both test probabilities to exceed that cutoff. Leaving it at 5 therefore excludes every fit. When `postprocess()` [tries to read the first remaining fit](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L105-L106), it raises an `IndexError`. To match Libretto's `filter="distribution"` with its separate default `filter_alpha=0.05`, set `filter_thresh=0.05` explicitly in MuSiCal. The ordinary median-deviation filter is unaffected.

### When screening can change the cohort

[MuSiCal’s screening function](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/preprocessing.py#L19-L119) and [Libretto’s `screen(X, H)`](src/libretto/screening.py) divide each contribution by the tumor’s observed burden. They check components with Gini strictly above 0.65. Starting with the highest fraction, they propose a tumor only if excluding it reduces the Gini by more than 0.05. The limit is 20% of the cohort rounded to the nearest integer per component.

MuSiCal returns subsets and the indices to keep. Libretto records each candidate and the reason it stopped, testing the later input column first for equal fractions. It uses ascending cumulative sums for the Gini reductions, while MuSiCal uses NumPy sums. Very close to a strict threshold the order of addition can matter.

Neither `DenovoSig.fit()` nor `li.discover()` performs this screening. [`li.discover_cohort()`](src/libretto/discovery.py) combines proposals across signatures and repeats discovery once if there are proposals and at least two tumors would remain. It restarts the random streams on the smaller matrix. Compare the initial pass to an unscreened run.

To save a single pass from the command line, use `libretto discover --counts X.tsv --output-dir run` with a new output directory. The [saved analysis](docs/files.md) includes `profiles.tsv`, `exposures.tsv`, `arrays.npz` and `diagnostics.json`. The `cohort` command prefixes the estimate tables by pass. In Python, `li.verify(X, discovery=result)` checks a single discovery against the original data.

### How replicate fits run

Both workflows default to one worker. [MuSiCal](https://github.com/parklab/MuSiCal/blob/2b0c246972376911893b65868c1b756671ef3436/musical/denovo.py#L765-L783) creates a process pool for each rank, even with one worker, then closes it once all replicates finish. With `workers=1`, [Libretto](src/libretto/discovery.py) runs the fits sequentially in the calling thread. Libretto's [`fit()`](src/libretto/discovery.py) and [`discover()`](src/libretto/discovery.py) request one thread from supported BLAS libraries regardless of worker count.

With multiple workers, [Libretto](src/libretto/discovery.py) shares a thread pool across ranks. Its compiled solver releases the Python interpreter lock, so independent fits can run concurrently. Idle workers can begin the next rank while the last fits of the current rank finish. Results still enter filtering in rank and replicate order.

This overlap can reduce idle time when some fits take many more sweeps than others. Starting the next rank early preserves the random draws because each random start depends only on the seed, rank, replicate and start index. Restart sources are chosen only after the initial winners at that rank are known.

[Reference evaluation](docs/performance.md) uses the same workers for built-in distances with at least 100 pooled profiles. The coordinator processes references itself while the next rank is still fitting. Once those jobs finish, it queues at most twice the worker count in references. Smaller pools, supplied references and custom metrics run serially. Results enter the gap calculation in draw order.

## Timing a single fit

How much of the difference is visible when both fits perform the same number of sweeps? This small example times the full single-fit calls, including exposure refitting. It excludes discovery, bootstrapping and compilation on first use.

The comparison needs [MuSiCal and Sonata](#sources-and-versions) in addition to Libretto. Libretto itself runs independently of both packages.

```python
from statistics import median
from time import perf_counter

import libretto as li
import musical
import numpy as np
from threadpoolctl import threadpool_limits

Y = np.random.default_rng(1).poisson(10, size=(96, 17)).astype(float)

def original(n):
    return musical.Cornet(Y, 4, X_raw=Y, seed=42, min_iter=n, max_iter=n).fit()

def independent(n):
    return li.fit(Y, 4, X=Y, seed=42, min_iter=n, max_iter=n)

times = {original: [], independent: []}
with threadpool_limits(limits=1):
    for fit in times:
        fit(10)
    for i in range(5):
        order = (original, independent) if i % 2 == 0 else (independent, original)
        for fit in order:
            start = perf_counter()
            fit(100)
            times[fit].append(perf_counter() - start)

for fit, seconds in times.items():
    print(fit.__name__, median(seconds))
```

| Warm rank-four fit, 100 sweeps | Median | Range over five runs |
|---|---:|---:|
| MuSiCal’s Cornet wrapper with Sonata | 442 ms | 428–460 ms |
| Libretto | 3.2 ms | 2.9–3.4 ms |

The ratio of the two medians was about 138 to 1 on this machine. Both reported 100 iterations. The input and sweep count were fixed, while the initial parameters and the work inside each sweep could differ. A short run can warn about the iteration limit. Use the [ordinary stopping settings](#when-the-whole-fit-stops) for scientific comparisons. The [performance notes](docs/performance.md) discuss warm-up and scaling.

## Discovery on nine PCAWG cohorts

**The workflows chose the same rank in five of nine cohorts.** In four of those five, both chose six, the highest rank tested. With the same resampled counts, starting values and MuSiCal postprocessing, agreement rose to **seven of nine**, six at that ceiling.

The benchmark used observed SBS96 counts from Hartwig's reanalysis of the TCGA subset of PCAWG. Of 777 specimens, 759 remained after excluding 10 classified as MMRD and eight as POLE. The benchmark included all diagnosis groups with 15 to 25 eligible tumors. The nine qualifying groups ranged from 15 to 23 tumors and contained 147 distinct specimens. The 23 bladder carcinomas include all 22 urothelial carcinomas, so these two cohorts overlap.

Both workflows tested **ranks 1–6 with five bootstrap replicates per rank** at seed 42, giving 30 fits per cohort. They used the default burden scaling, [stopping settings](#when-the-whole-fit-stops), filtering, hierarchical consensus and consistency rule. The benchmark used fewer replicates than either current default (20 for the MuSiCal revision studied here and 160 for Libretto). A [follow-up comparison](#how-does-changing-methods-compare-with-changing-seeds) extended the search to rank eight across five seeds.

### Selected ranks and fixed-rank agreement

Using the earlier defaults, we ran the equivalent of `li.discover(X, max_rank=6, replicates=5, seed=42, detail=True)` (shown here with the current import name) against archived results from MuSiCal’s `DenovoSig(method="cornet", max_n_components=6, n_replicates=5, seed=42)` with Sonata. The original runs dispatched MuSiCal’s fits serially in the warmed process. We checked input hashes, matched the raw original profiles and exposures against the archived replicates and verified the new discoveries against their counts. The control column gives Libretto’s rank [with shared resamples and starts](#how-much-did-the-random-draws-matter).

| Cohort | Tumors | Original rank | Libretto rank | Control rank | Weakest profile cosine at a shared selected rank |
|---|---:|---:|---:|---:|---:|
| Endometrial endometrioid carcinoma | 15 | 6 | 6 | 6 | 0.940 |
| Oropharyngeal SCC | 15 | 6 | 6 | 6 | 0.987 |
| SCC of the cervix | 16 | 6 | 6 | 6 | 0.904 |
| Dedifferentiated liposarcoma | 17 | 6 | 5 | 5 | — |
| Endometrial serous carcinoma | 19 | 6 | 4 | 6 | — |
| IDH-mutant diffuse glioma | 21 | 4 | 6 | 6 | — |
| Oral SCC | 21 | 6 | 6 | 6 | 0.995 |
| Urothelial carcinoma of the bladder | 22 | 5 | 5 | 5 | 0.914 |
| Bladder carcinoma | 23 | 6 | 5 | 6 | — |

The last column compares the two independent discoveries only where they selected the same rank. A dash marks a rank disagreement. For example, both selected five for urothelial carcinoma, but even after matching the profiles one pair had cosine similarity only 0.914.

The cohorts overlap, the search is deliberately small and a shared ceiling can inflate agreement. These nine count matrices are research inputs outside the package. The [single-fit timing](#timing-a-single-fit) uses synthetic data that can be regenerated independently.

A separate Libretto performance comparison measured the same nine-cohort grid at seed 42 with default compact output, Python 3.12.2 and one BLAS thread. Median elapsed time for all nine discoveries after warm-up was **18.67 s with one worker** and **5.62 s with four workers** across three runs each. The original workflow ran under different conditions, so these totals describe Libretto’s own scaling.

### How much did the random draws matter?

The two discoveries used their [own random streams](#why-matching-seeds-can-give-different-fits). Two additional comparisons help separate the effects of fitting and postprocessing.

- **Same fits, different postprocessing.** Passing Libretto's seed-42 replicate results through MuSiCal's postprocessing preserved all nine of Libretto's rank choices.
- **Shared resamples and starting values.** Libretto fitted MuSiCal's bootstrap samples using Sonata's initial profiles and embedding vectors. MuSiCal filtered both sets of fits, formed each consensus and selected the ranks. Even with the same postprocessing seed, the gap reference populations can differ if filtering retains different numbers of profiles. We checked the archived input for every fit by SHA-256 before replaying the 270 fits.

At each rank from two through six, consensus profiles were paired one-to-one to minimize total cosine distance. This gave 45 comparisons across nine cohorts. A comparison cleared the profile threshold only if **every** matched pair exceeded 0.95 cosine similarity. For each comparison, the percentage difference in reconstructed counts was the Frobenius norm of the difference divided by the norm of the original reconstruction, multiplied by 100.

| Agreement with the original workflow | Libretto with independent draws | Same fits, MuSiCal postprocessing | Shared resamples and starts, MuSiCal postprocessing |
|---|---:|---:|---:|
| Same selected rank | 5/9 | 5/9 | 7/9 |
| Both chose six | 4/9 | 4/9 | 6/9 |
| All pairs above 0.95 among cohorts agreeing on rank | 2/5 | 2/5 | 7/7 |
| All pairs above 0.95 across the 45 comparisons | 36/45 | 36/45 | 44/45 |
| Median reconstruction difference across the 45 comparisons | 2.26% | 2.26% | 0.0024% |

Among the five cohorts where the two independent discoveries chose the same rank, only oral and oropharyngeal squamous cell carcinoma (SCC) cleared the profile threshold at that rank. The last two rows include ranks neither workflow selected.

In the control with shared resamples and starts, **IDH-mutant diffuse glioma at rank six** was the only comparison to miss the profile threshold. Its weakest pair had cosine similarity 0.864 and its reconstructions differed by 8.24%. Reconstruction differences exceeded 1% in six of the 45 comparisons. For bladder carcinoma at rank six, even the weakest cosine was 0.9957, yet the reconstructions differed by 6.20% and the refitted exposures by 11.52%. The exposure comparison used the same relative norm after aligning signature rows.

The large change in median reconstruction difference shows how much random inputs matter in this experiment. Even after those inputs match, different solvers can lead to different allocations of mutations between similar signatures.

### Why rank agreement needs care

- **Search ceiling.** Four of the five agreements with independent draws were at the boundary. A [wider search](#how-does-changing-methods-compare-with-changing-seeds) tests whether agreement persists when higher ranks are available.
- **Individual cohorts.** With shared resamples, starts and MuSiCal postprocessing, the two rank disagreements were dedifferentiated liposarcoma and IDH-mutant diffuse glioma. A high cosine at one rank says little about whether that rank wins against its neighbors.
- **Iteration limit.** The MuSiCal wrapper reported convergence for all 270 fits and Libretto for 269. The one capped Libretto fit was at rank six in urothelial carcinoma, the only cohort where the two independent discoveries agreed below the search ceiling. In a separate run with the cap raised from 20,000 to 60,000 sweeps, it converged at 31,940. The selected rank changed from five to six. The table retains the original limit.

## What the agreement establishes

**On average, changing workflows affected profiles and exposures about as much as changing seeds within one workflow.** Exact rank agreement was much less frequent.

**Why similar results are expected.** Both workflows optimize the same Poisson likelihood with the same Gaussian model for the embedding vectors. Under the [settings used in these comparisons](#why-matching-seeds-can-give-different-fits), they resample each tumor from the same multinomial distribution, draw each starting profile from a uniform Dirichlet distribution and initialize the vectors with independent standard normal coordinates. Both workflows [refit exposures](#which-estimates-are-returned) to the original counts by nonnegative least squares. Different random draws, numerical updates and stopping decisions can still lead to different fits.

### How does changing methods compare with changing seeds?

We expanded the search to ranks one through eight on the same nine cohorts at seeds 42–46. Each run used five bootstrap replicates at each rank. For the original workflow we repeated MuSiCal’s postprocessing on the corresponding archived replicate profiles and exposures. We ran Libretto again from the count matrices with four workers and verified the results. Each run contributed its own selected solution. For each cohort we compared all ten seed pairs within each workflow and all 20 different-seed pairs across workflows.

| Measure | Within original (90 pairs) | Within Libretto (90 pairs) | Across workflows (180 pairs) | Across minus mean within (95% interval) |
|---|---:|---:|---:|---:|
| Exact rank agreement | 33.3% | 34.4% | 38.9% | +5.0 pp (−2.2 to +11.0) |
| Profile similarity | 0.857 | 0.850 | 0.854 | +0.0004 (−0.0208 to +0.0204) |
| Tumor exposure distance | 11.1% | 12.1% | 11.4% | −0.2 pp (−1.6 to +1.2) |

Profile similarity sums the cosines from optimal one-to-one matching and divides by the larger rank, giving unmatched signatures zero credit. Exposure distance measures the fraction of each tumor's normalized exposure that would have to move between signatures to make the estimates agree, averaged over tumors. It includes unmatched contributions. The 95% intervals use 2,000 paired bootstrap resamples of eight cohort blocks, keeping the overlapping bladder groups together. We ordered the blocks by decreasing cohort size, placing endometrial endometrioid carcinoma before oropharyngeal SCC in the 15-tumor tie. The 21-tumor groups appear in table order. We sampled with `np.random.default_rng(251214).integers(0, 8, (2000, 8))`, counted both cohorts each time the bladder block was sampled and took the 2.5th and 97.5th percentiles of the paired differences. Differences marked pp are in percentage points.

Comparing different tumors in the same cohort raised mean exposure distance from 11.4% to 40.3% across workflows. This control averaged all mismatched tumor pairs after fixing each profile alignment. The 180 cross-workflow comparisons reuse 90 runs and include overlapping cohorts. With only eight blocks, the intervals give a rough indication of uncertainty.

These data support similar average recovery of profiles and exposure patterns under the tested conditions. A formal equivalence claim would require prespecified limits on acceptable differences and intervals contained within those limits.

### What does a more accurate Newton solve establish?

A historical analysis using a predecessor of Libretto (revision `631bb8a`) traced eight shared-input fits whose weakest profile match fell below 0.99 and two close matches. At each sampled signature or tumor update, it compared the first [Newton direction](#what-happens-in-one-newton-step) from each solver at the same Sonata state. It evaluated both directions against the same gradient and curvature matrix using the relative residual $\lVert Bp-g\rVert_2/\lVert g\rVert_2$.

**In that historical analysis the direct Cholesky solve gave a smaller residual in all 5,049 sampled updates.** The median was $1.79\times10^{-16}$ for the predecessor’s solver and 0.0551 for SciPy's inexact Newton-CG. Even in the first sweep, the 203 tumor updates had median residuals of $1.40\times10^{-15}$ and 0.233, respectively. These measurements describe how precisely each direction satisfies the Newton equation before the line search.

**A smaller residual for one Newton direction cannot guarantee more accurate final signatures.** The overall objective is nonconvex and the approaches can reach different solutions. In the earlier synthetic study, both workflows recovered the generating rank in seven of eight datasets. In one dataset with two similar signatures, both selected the correct rank of four, yet both had mean tumor exposure distances above 22% from the known mixtures. The historical direction and synthetic recovery measurements have not been repeated for the implementation described here.

## Sources and versions

The descriptions of the algorithms and their control flow use the following source revisions.

- [MuSiCal `2b0c246`](https://github.com/parklab/MuSiCal/commit/2b0c246972376911893b65868c1b756671ef3436) for discovery, the Cornet wrapper and rank selection.
- [Sonata `50b72dc`](https://github.com/parklab/Sonata/commit/50b72dce5ae536812b20e6ef1a173396c94c7862) for the Cornet fit. The SciPy details refer to [SciPy 1.18.0](https://github.com/scipy/scipy/blob/v1.18.0/scipy/optimize/_optimize.py#L2001-L2185). Other versions can change optimizer defaults.
- Project revision `848a1b024d71c426b7f92f8fa459653534a1a864` for the synthetic timing, tied-profile comparison and PCAWG replays. These measurements predate the rename to Libretto and the new catalog workflow. For the current implementation see the [specification](libretto-clean-room-specification.md) and [numerical tests](docs/numerics.md).

The archived original fits used MuSiCal `2b0c246` and Sonata 0.1.0. The six cited Sonata files in the benchmark installation matched revision `50b72dc` byte for byte. The cited Newton-CG defaults and stopping tests also agree between SciPy 1.18.0 and 1.18.1.

The single-fit timing, tied-profile example and PCAWG replays ran on macOS arm64 with Accelerate, Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 and Numba 0.68.1. The Python, pandas and Numba versions exceed Sonata's declared limits. The timing describes this environment and input size. For normal Libretto installation follow the [README](README.md#quick-start).

Jin H et al. [*Accurate and sensitive mutational signature analysis with MuSiCal*](https://doi.org/10.1038/s41588-024-01659-0). *Nature Genetics* **56**, 541–552 (2024).

Jin H, Geiger B, Glodzik D, Gulhan DC and Park PJ. [*Correlation-aware discovery of co-occurring mutational signatures in cancer*](https://doi.org/10.64898/2026.09.14.751548). *bioRxiv* preprint, version 1, 21 September 2026.
