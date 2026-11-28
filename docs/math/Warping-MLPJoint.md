# Input warping — `mlp_joint(h1:h2,d_out,act)` (a.k.a. `MLPKriging`)

## Idea

Where every other warp in this family is applied independently, one
input column at a time, `mlp_joint` feeds the *entire* input vector
through a single MLP jointly — letting the network learn interactions
between input dimensions before the GP kernel ever sees them. This is
deep kernel learning / "Manifold GP" (Calandra et al., 2016): the
network learns a feature map Φ: ℝ^d → ℝ^{d_out} such that a plain
stationary kernel on Φ(x) captures cross-variable, non-stationary
structure a per-variable warp cannot. `MLPKriging` is a thin facade
that always uses exactly this warp — `WarpKriging(y, X,
["mlp_joint(...)"], kernel)` and `MLPKriging(y, X, hidden_dims=...,
d_out=..., ...)` are the same model.

```r
mk <- MLPKriging(y, X, hidden_dims = c(16, 8), d_out = 2, activation = "selu", kernel = "gauss")
```

When used, the warping spec must be exactly one `mlp_joint(…)` entry —
it replaces all per-variable warps, since it consumes every input
dimension at once.

## Mathematical description

Model:

  y(x) = f(Φ(x))ᵀβ + ζ(x),    Φ(x) = MLP(x; W) ∈ ℝ^{d_out}
  Cov[ζ(x), ζ(x′)] = σ² · k_base(Φ(x), Φ(x′) ; θ)

For hidden layer sizes (h₁, h₂, …) and output dimension `d_out`
(default `mlp_joint` ⟹ `mlp_joint(h1:h2)` with `d_out=2`,
`activation=selu`):

  H₀ = x  (full input row, d_in-dimensional)
  Hₗ = act(Hₗ₋₁ Wₗ + bₗ)   for hidden layers,   Φ(x) = H_L = H_{L−1} W_L + b_L

identical dense-layer structure to `mlp` (§ [Warping-MLP.md](Warping-MLP.md)),
but operating on the full row vector `x ∈ ℝ^d` instead of a scalar
column, so `W₁` has shape `d_in × h₁` rather than `1 × h₁`. The
analytical input Jacobian `∂Φ/∂x` (d_out × d_in) is available for
downstream use (e.g. predictive-derivative queries) via the same
backprop machinery.

All parameters — network weights W, kernel range θ, profiled (σ², β) —
are optimised jointly by maximising the marginal log-likelihood; θ, σ²
and β are concentrated out analytically at each network-weight
iterate, exactly as in plain `Kriging`.

`(θ, σ², β) as functions of W` recovers a standard GP regression on the
learned features, so the interesting degrees of freedom are entirely in
W; unlike `mlp`'s per-column use as *one factor* among several warps,
here the network has to reconstruct any needed input scaling itself
(there is no separate per-variable normalization once `mlp_joint` is
in effect for that variable's contribution to Φ).

### Optimisation budget

The joint L-BFGS-B over (W, log θ) runs `Optim::max_iteration` (20)
iterations per call, resumed from the point reached while the objective
still improves (at most `Optim::max_restart` times), instead of a budget
growing with the number of weights. With more weights than observations,
a long run mostly overfits the training points: on `Branin(Wx)` in 10D
(n = 120, `hidden_dims=[16, 8]`, `BFGS10`) a budget of 1000 iterations per
start gave the same Q² as 20, at 15–20 times the cost, with a more
overconfident predictive variance. `max_iter_bfgs` overrides it.

`MLPKriging` runs 4 such starts by default (`optim = "BFGS4"`, since 2.0;
the starts after the first draw random θ and network weights, and run in
parallel). A single joint start (`"BFGS"`, the default during the 2.0 cycle;
the 1.2.2 default was the bi-level `"BFGS+Adam"`) stops at a poor mean
on most problems: on the 15-function benchmark of
`docs/dev/rationalization/mlp-default-467.md` (600 cases) its test Q² is
below 0.5 on 69 % of the cases, against 29 % with `"BFGS4"` and 25 % with
`"BFGS10"`; on `Branin(Wx)` in 10D (#407) the median Q² is −6.0 (tanh) /
−2.5 (selu) against 0.983 / 0.993. `"BFGS4"` costs 1.6 times the CPU time
of the single start on one core (5 calibration folds both) and 1.04 times its
wall time on 4 cores.

**Known inconsistency of the defaults.** `WarpKriging` keeps `"BFGS"` as its
default optimizer for every warping, `mlp_joint` included, while `MLPKriging`
uses `"BFGS4"`: the same model gets a different default depending on the class
it is built with (maintainer decision 2026-11-27, #464: documented in 2.0, not
changed; the other warpings were not measured with `"BFGS4"`). Pass
`optim = "BFGS4"` explicitly with an `mlp_joint` warping, or use `MLPKriging`.
This holds in every binding: a single `mlp_joint` spec is passed unchanged for
any number of input columns (in Python and R since 2.0, #503; their 1.x
wrappers recycled it to one per column and failed when `X` had more than one
column). See [Migration-2.0.md](../Migration-2.0.md) §27.

### Calibration of the predictive variance

Maximising the likelihood over many weights also learns features in which
the training outputs are almost exactly a smooth function (e.g. one feature
≈ y): the GP on top then has a long θ and a tiny predictive variance,
while the features are off between the training points (95 % intervals
covering ~1 % of test points). Neither the likelihood nor a leave-one-out
at fixed features sees it, since the features were fitted to the left-out
point too.

After the fit, the predictive variance is therefore calibrated by K-fold
cross-validation (K = 5): the model is refitted on each K−1 folds from
the starting point (θ₀, W₀) of the optimiser start that gave the fit,
with the same single-start optimiser and budget, and predicts the held-out
fold. With eᵢ the held-out residuals and sᵢ² their predictive variances,

  c = mean(eᵢ² / sᵢ²)

(not clamped to c >= 1: an estimate below 1 is kept, though none was seen
in the T8 measurements)

and `predict` / `simulate` / `update_simulate` use the variance c · σ² · (…)
instead of σ² · (…). The mean, σ̂² (`sigma2()`) and `logLikelihood()` are
unchanged; c is reported by `var_scale()` and in `summary()`, kept by
`update(refit=false)`, recomputed by `update(refit=true)`, and saved with
the model. It costs K single-start fits, run concurrently in the
multistart thread pool (`Parallel::set_thread_pool_size`). The tuning parameter
`calibration_folds` sets K (`0` disables the calibration); it is not
applied with per-observation noise, nor when n < 2K. K = 5 by default
(#467). Fewer folds widen the intervals with a multistart: each fold is
refitted from the one winning start on (K−1)/K of the data, which
overstates the error of the best-of-n fit. For the default `"BFGS4"`,
K = 3 raises the test NLPD by 0.15 (median of 600 paired cases, 95 % CI
[0.10, 0.20]; coverage 0.971 against 0.961) for 0.75 times the CPU time;
for a single start (`"BFGS"`) K = 3 and K = 5 give the same coverage and
NLPD (T8), K = 3 at 0.57 times the CPU time.

## Simple example

```python
import numpy as np
import pylibkriging as lk

rng = np.random.default_rng(0)
n = 200
X = rng.uniform(size=(n, 2))
# response with a genuine cross-variable interaction
y = np.sin(3 * (X[:, 0] + X[:, 1])) + rng.normal(scale=0.03, size=n)

model = lk.MLPKriging(y, X, hidden_dims=[16, 8], d_out=2, activation="selu",
                       kernel="gauss", regmodel="constant")
mean, stdev, _, _, _ = model.predict(rng.uniform(size=(10, 2)), return_stdev=True)
```

## References

- Calandra, R., Peters, J., Rasmussen, C. E., & Deisenroth, M. P.
  (2016). *Manifold Gaussian Processes for Regression*. IEEE
  International Joint Conference on Neural Networks (IJCNN), 3338–3345.
- Wilson, A. G., Hu, Z., Salakhutdinov, R., & Xing, E. P. (2016). *Deep
  Kernel Learning*. Proceedings of the 19th International Conference
  on Artificial Intelligence and Statistics (AISTATS), PMLR 51,
  370–378.
