# Conjugate gradient fit (`method="cg(rank)"`)

## Idea

Exact Gaussian process likelihood evaluation costs O(n³) (Cholesky
factorization of the n×n covariance matrix R). The Vecchia and Nystrom
methods replace R by a cheaper matrix. The CG method keeps R and
replaces the *factorization*: R is only ever multiplied by vectors, O(n²)
per product, and each term of the likelihood is obtained from such products:

| Needed | Exact | CG |
|---|---|---|
| R⁻¹y, R⁻¹F (β, σ²) | Cholesky, triangular solves | conjugate gradient (CG), up to a tolerance |
| log\|R\| | diagonal of the Cholesky factor | Lanczos quadrature on 30 random probes: an *estimate* |
| tr(R⁻¹ ∂R/∂θ) (gradient) | R⁻¹ | CG on the same probes: an *estimate* |

A Nystrom factorization of rank `rank` is used as well, but only as a
*preconditioner*: it changes the number of iterations and the precision of
the estimates, not the model. `rank` is not a number of iterations.

libKriging exposes it as a fit method of the log-likelihood objective,
`method="cg"` (rank min(n, 200)) or `method="cg(rank)"`, in C++
and every binding. `method()` then returns the same string.

```r
k <- Kriging(y, X, "matern5_2", method = "cg")   # or "cg(400)"
```

The benefit is not automatic. On CPU, for n = 500 to 2000, an evaluation is
*slower* than the exact one (see [Choosing the rank](#choosing-the-rank)): the
method is meant for n where the O(n³) time or the O(n²) memory of the
Cholesky factor is the obstacle, and for GPUs. This is the strategy of
GPyTorch (Gardner et al. 2018).

## Illustration

![cg](images/cg_overview.png)

Every point stays coupled to all the others: the covariance is that of the
exact method, up to a nugget of 1e-10, where Vecchia and Nystrom show an error
(panel (c) of [Scalability.md](Scalability.md#visual-comparison)). The
approximation lies in the log-determinant and in the gradient.

(a) input space: which points a given x_i is coupled to; the landmarks only
define the preconditioner P = LLᵀ; (b) the correlation matrix R, used only
through products; (c) what remains of R once P is divided out, on which CG and
Lanczos run. Toy sizes (n = 160), not the defaults; all the figures of this
page are regenerated with `python3 docs/math/cg_figures.py`.

## One evaluation of the likelihood

Before the optimization, once: draw the 30 probes z (random ±1 vectors, fixed
seed) and choose the landmarks. Then, for each θ asked by BFGS:

1. **Preconditioner**: P = UUᵀ + δI = LLᵀ from the landmarks, and log|P|. O(n·rank²)
2. **Solves**: one batched CG for all the right-hand sides, F, y and, if the
   gradient is wanted, the probes. O(n²) per iteration and right-hand side.
3. **β and σ²** by generalized least squares, the formulas of the exact fit
   (a fixed σ² keeps the given value).
4. **log|R|** = log|P| + Lanczos quadrature, 60 steps on each probe.
5. **Gradient**: products of ∂R/∂θ_k with the probes.

The next sections take the steps in turn.

## Preconditioned conjugate gradient

CG solves Rx = b by successive approximations, with one product R·p per
iteration. The number of iterations grows with the spread of the eigenvalues
of R, which is extreme for a smooth kernel and a long range: 3e9 below.

The preconditioner is a cheap approximation P = LLᵀ of R whose effect is
divided out. CG then runs on

  R̃ = L⁻¹ R L⁻ᵀ,  R̃ (Lᵀx) = L⁻¹b

which has the same solution x. If P were equal to R, R̃ would be the identity
and one iteration would be enough.

![preconditioner](images/cg_preconditioner.png)

The leading eigenvalues, those captured by the landmarks, are brought to about
1, and the spread falls from 3e9 to 5e4 at rank 48. The error on yᵀR⁻¹y
reaches 1e-3 in 45 iterations instead of 218 at rank 16; without
preconditioner it is not reached within the budget of 2n iterations.

- **Form of P**: P = UUᵀ + δI, with U the Nystrom factor of
  [Nystrom.md](Nystrom.md) (U = R_ns·L_ss⁻ᵀ) and δ the *mean* residual
  variance, floored at the nugget below. A pointwise residual, as in `nystrom(k)`, is
  nearly 0 at the landmarks: rounding then makes R̃ not positive definite and
  CG diverges.
- **Landmarks**: chosen once, by greedy pivoted Cholesky on a reference kernel
  scaled to the extent of the data. U and δ follow θ, the landmarks do not:
  choosing them again at each θ would make the objective discontinuous.
- **Stopping**: relative residual of the preconditioned system below 1e-4,
  raised to its rounding floor when that is larger, or 2n iterations. The
  tolerance is loose on purpose: the error of log|R| dominates
  ([measurements](../dev/CGPerformance.md#fixed-settings)). A solve
  that ends on the budget is counted in one warning per fit or prediction
  (`LinearAlgebra::set_cg_warning(false)` silences it) and is reported by
  `cg_converged()` / `cg_n_unconverged()`. The remedy is
  a higher rank.
- **Nugget**: the objective is that of R + J·I, with J the
  [jitter](../dev/CholJitter.md) of the exact method (1e-9 for `gauss`,
  1e-10 for `matern5_2`, `LinearAlgebra::set_chol_jitter`), at least
  `num_nugget` = 1e-10; the fitted model and its predictions use `num_nugget`.
  R alone can fail to be positive definite in floating point; the exact method
  adds the same nugget when its Cholesky factorization fails.

## Log-determinant

CG gives solutions, not log|R|. With log|P| known exactly, the rest is a trace,
estimated with random probes z of independent ±1 entries (Hutchinson 1990):

  log|R| = log|P| + tr(log R̃),  tr(log R̃) = E[zᵀ log(R̃) z]

For one probe, zᵀ log(R̃) z is the sum of log λ over the eigenvalues λ of R̃,
weighted by the share of z along each eigenvector. Lanczos steps, one product
each, replace the n eigenvalues by a few nodes and weights, a Gauss quadrature
(Ubaru et al. 2017).

![logdet](images/cg_logdet.png)

(a) The nodes fit the large eigenvalues first and lump the small ones together
at too large a value (shown on R itself, without preconditioner).
(b) Consequently log|R| is overestimated when the steps are too few, and
the log-likelihood underestimated. The preconditioner reduces this bias, since
R̃ has fewer small eigenvalues to resolve. The scatter between probes is
hardly visible at this scale: the error is a bias, that more probes would not
reduce.

At n = 1000 and rank 200, 20 steps left an error of up to 39 on the
log-likelihood at the estimated θ, 60 steps up to 12: hence the 60 steps used.

## Gradient

As for the exact objective, β̂ and σ̂² contribute no derivative of their own
(envelope theorem). With x = R⁻¹(y − Fβ̂):

  ∂ll/∂θ_k = −½ ( tr(R⁻¹ ∂R/∂θ_k) − xᵀ (∂R/∂θ_k) x / σ̂² )

The second term comes from the CG solution. The trace is estimated with the
probes, but *where* they are drawn matters:

- plain: tr(R⁻¹∂R) = E[ zᵀ R⁻¹ ∂R z ];
- preconditioned (used): tr(R⁻¹∂R) = E[ (L⁻ᵀR̃⁻¹z)ᵀ ∂R (L⁻ᵀz) ].

![gradient](images/cg_gradient.png)

Both have the right mean, but R⁻¹∂R is far from symmetric and the scatter of
the plain estimate grows with cond(R), until it exceeds the trace itself, even
with exact solves. In the coordinates of the preconditioner it *decreases*
with θ. At n = 1000, d = 2, θ = 2, the standard error for 30 probes is 9000 for a
trace of −465 in the plain form, and 8 in the other. The preconditioner is therefore
a condition for a usable gradient, not only an acceleration: rank 0 only suits
well-conditioned matrices.

The value and the gradient are two separate estimates: the gradient is not the
exact derivative of the computed objective, and a finite difference only
matches it approximately.

## Fixed probes

![objective](images/cg_objective.png)

The same probes serve at every θ. The error is then a smooth function of θ,
mostly a shift, and the maximum hardly moves. Probes redrawn at each evaluation
would give a noisy objective with spurious local maxima, on which the line
search of BFGS can fail.

## Choosing the rank

![rank](images/cg_rank.png)

The rank is the only parameter to choose. It sets the bias of the
log-likelihood, and a higher one also saves time as long as the iterations
saved outweigh the O(n·rank²) cost of P: at n = 500, rank 400 is slower than 200.

- The default, min(n, 200), suits n up to about 1000: over 8 complete fits
  (n = 500 and 1000, d = 2 to 20), the exact log-likelihood at the estimated θ
  stays within 0.5 of the exact optimum.
- The rank needed grows with n: from n = 2000, `"cg(400)"` is better.
- `"cg(0)"` disables the preconditioner.
- Even at rank 400, an evaluation takes about 6 to 12 times as long as an exact one
  at these sizes.

The other settings are fixed; their effect was measured before fixing them
([bench/cg/README.md](../../bench/cg/README.md)):

| Setting | Value |
|---|---|
| probes | 30 |
| Lanczos steps per probe | 60 |
| CG iterations, at most | 2n |
| CG tolerance | 1e-4 (fit), 1e-8 (predict) |

## Cost and memory

An evaluation costs O(n²·(iterations + 60)) for each right-hand side, 30 of
them being the probes, plus O(n·rank²); the exact one costs O(n³). On CPU, for
the separable kernels (`gauss`, `exp`, `matern3_2`, `matern5_2`), R and the d
matrices ∂R/∂θ_k are stored during the evaluation if they fit in 6 GiB
(`LinearAlgebra::set_cg_dense_max_mb`), which makes the products much
faster but takes more memory than the exact method. Beyond, or with `0`, the
entries of R are recomputed at each product and the memory is O(n·(rank + 30·60)).

## Prediction, update, save

- **predict**: `predict(…, method="cg")` solves with the same
  preconditioned CG, to 1e-8. The mean needs one solve, the standard deviation
  one *per prediction point*: slow for many points. It is also available after
  an exact fit. See [PredictCG.md](PredictCG.md).
- **No exact factorization is kept**, as for Vecchia and Nystrom: `predict` /
  `simulate` with method `"exact"` (the default) raise an error.
  `logLikelihood(method="cg")` gives the fitted objective,
  `logLikelihood()` recomputes the exact one in O(n³).
- **update** keeps the landmarks, redraws the probes at the new size, and
  starts from the current θ (`refit=true`) or keeps it (`refit=false`).
- **`optim="none"`** also commits a CG fit, at the given θ.
- **save / load** store the method; probes and landmarks are rebuilt
  identically at load (fixed seed).

## Usage

```r
library(rlibkriging)

set.seed(1)
n <- 1000
X <- matrix(runif(2 * n), ncol = 2)
y <- sin(3 * X[, 1]) * cos(3 * X[, 2]) + rnorm(n, sd = 0.05)

k <- Kriging(y, X, "matern5_2", method = "cg")          # rank min(n, 200)
k2 <- Kriging(y, X, "matern5_2", method = "cg(400)")    # rank 400

Xnew <- matrix(runif(2 * 10), ncol = 2)
pred <- predict(k, Xnew, return_stdev = TRUE, method = "cg")  # explicit method
k$method()  # "cg"
```

## GPU

The CG solves, SLQ Lanczos steps and trace-gradient matvecs of this method
(fit and predict) run on the GPU when libKriging was built with a GPU
backend and a device is found at run time. The default build and the
published binary packages are CPU only; the `-gpu` variants (`pip install
pylibkriging-gpu`, or `tools/install-gpu.sh` from the
`libKriging-gpu_<version>_src` release archive) compile on the user's
machine with every backend found there (CUDA, HIP, SYCL, Metal). The same
`Gpu` settings in every binding (R: `gpu_<name>`):

```r
gpu_active_backend()   # "cuda", "hip", ..., or "none" (CPU)
gpu_set_enabled(FALSE) # force the CPU path
```

See [AllCMakeOptions.md](../dev/AllCMakeOptions.md#gpu-backends) for the
build options and the settings, and
[CGPerformance.md](../dev/CGPerformance.md) for the execution paths
and their measured speed-ups. Metal computes in single precision, below the nugget
1e-10: it only serves the fit with rank 0, else the CPU is used.

## Current limitations

- Objective `"LL"` without noise model only: `"LOO"`, `"LMP"`, a nugget or
  known noise variances raise an error at `fit`.
- `simulate` / `update_simulate` are not available.
- No automatic rank selection based on a target accuracy: the log-likelihood
  can be far off without a warning when the rank is too low for n. Compare two
  ranks to check.
- The standard deviation of `predict` needs one solve per point.

## See also

[Scalability.md](Scalability.md) for how this compares to `vecchia(m)` and
`nystrom(k)`, and how to pick between them.
[PredictCG.md](PredictCG.md) for the predictor,
[MBCGLogDet.md](MBCGLogDet.md) for an alternative log-determinant that was not
retained, [CGPerformance.md](../dev/CGPerformance.md) for the CPU
and GPU execution paths, and
[libKriging_vs_GPyTorch.ipynb](../comparisons/libKriging_vs_GPyTorch.ipynb).

## References

- Hestenes, M. R., & Stiefel, E. (1952). *Methods of conjugate gradients
  for solving linear systems*. Journal of Research of the National
  Bureau of Standards, 49(6), 409-436.
- Ubaru, S., Chen, J., & Saad, Y. (2017). *Fast estimation of tr(f(A))
  via stochastic Lanczos quadrature*. SIAM Journal on Matrix Analysis
  and Applications, 38(4), 1075-1099.
- Hutchinson, M. F. (1990). *A stochastic estimator of the trace of the
  influence matrix for Laplacian smoothing splines*. Communications in
  Statistics - Simulation and Computation, 19(2), 433-450.
- Gardner, J., Pleiss, G., Weinberger, K. Q., Bindel, D., & Wilson, A. G.
  (2018). *GPyTorch: Blackbox matrix-matrix Gaussian process inference
  with GPU acceleration*. Advances in Neural Information Processing
  Systems, 31.
